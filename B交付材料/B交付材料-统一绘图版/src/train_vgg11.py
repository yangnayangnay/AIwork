"""共享训练、计时和验证函数。训练入口为 plan/experiment_plan.py。"""


import argparse
import hashlib
import json
import math
import random
from pathlib import Path
import sys
from statistics import median
from time import perf_counter

import numpy as np
import paddle
from paddle import nn

from vgg11 import VGG11


PROJECT_DIR = Path(__file__).resolve().parent
A_PROJECT = PROJECT_DIR.parent / "member_a"


def save_paddle(value, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    paddle.save(value, str(temporary))
    temporary.replace(path)


def save_json(value, path):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def train_batch(model, optimizer, loss_fn, images, labels):
    scores = model(images)
    loss = loss_fn(scores, labels)
    loss.backward()
    optimizer.step()
    optimizer.clear_grad()
    return scores.detach(), loss.detach()


def synchronize():
    if paddle.device.get_device().startswith("gpu"):
        paddle.device.cuda.synchronize()


@paddle.no_grad()
def evaluate(model, val_loader):
    model.eval()
    confusion = np.zeros((2, 2), dtype=np.int64)
    for images, labels in val_loader:
        predictions = model(images).argmax(axis=1).numpy()
        np.add.at(confusion, (labels.numpy(), predictions), 1)
    return int(confusion.trace()), int(confusion.sum()), confusion.tolist()


@paddle.no_grad()
def forward_latency_ms(model, val_loader):
    from a_data import preprocess_single

    model.eval()
    dataset = val_loader.dataset
    inputs = []
    for label in (0, 1):
        index = int(np.flatnonzero(dataset.labels == label)[0])
        image = preprocess_single(dataset.images[index])
        inputs.append(paddle.to_tensor(image.numpy()).unsqueeze(0))
    for index in range(10):
        model(inputs[index % 2])
        synchronize()
    durations = []
    for index in range(30):
        start = perf_counter()
        model(inputs[index % 2])
        synchronize()
        durations.append((perf_counter() - start) * 1000)
    return median(durations)


def train_experiment(model, optimizer, loss_fn, train_loader, val_loader, args, output_dir, config):
    checkpoint_path = output_dir / "last.pdckpt"
    history = []
    best_correct = -1
    # In 2.2.2 GeneratorState cannot be pickled. Use a reproducible stream
    # per epoch for Paddle's dropout, with identical seeds on restart.
    epoch_seed = None if hasattr(paddle, "get_rng_state") else config["seed"]
    random.seed(config["seed"])
    if args.resume:
        checkpoint = paddle.load(str(checkpoint_path))
        # Existing group 0 checkpoints predate these configuration keys.
        recorded_config = {
            "group": 0, "batch_norm": False, "validation_batch_size": 64,
            **checkpoint["config"],
        }
        if config != recorded_config:
            raise ValueError("Resume requires the same dataset, training setup and device.")
        history = checkpoint["history"]
        if args.epochs < len(history):
            raise ValueError("The target epoch is earlier than the checkpoint.")
        model.set_state_dict(checkpoint["model"])
        optimizer.set_state_dict(checkpoint["optimizer"])
        best_correct = checkpoint["best_correct"]
        best_epoch = checkpoint["best_epoch"]
        best_model = checkpoint["best_model"]
        np.random.set_state(checkpoint["numpy_rng"])
        if "python_rng" in checkpoint:
            random.setstate(checkpoint["python_rng"])
        if epoch_seed is not None:
            epoch_seed = checkpoint["next_paddle_seed"]
        else:
            paddle.set_rng_state(checkpoint["paddle_cpu_rng"], "cpu")
            if args.device.startswith("gpu"):
                paddle.set_rng_state(checkpoint["paddle_gpu_rng"], "gpu")
        del checkpoint
    elif checkpoint_path.exists():
        raise FileExistsError(f"{checkpoint_path} exists. Use --resume or a new --output-dir.")

    for epoch in range(len(history) + 1, args.epochs + 1):
        if epoch_seed is not None:
            paddle.seed(epoch_seed)
            epoch_seed += 1
        model.train()
        loss_sum = paddle.zeros([1], dtype="float32")
        updates = 0
        samples = 0
        synchronize()
        start = perf_counter()
        for images, labels in train_loader:
            _, loss = train_batch(model, optimizer, loss_fn, images, labels)
            loss_sum += loss * labels.shape[0]
            samples += labels.shape[0]
            updates += 1
        synchronize()
        train_seconds = perf_counter() - start
        train_loss = loss_sum.numpy().item() / samples
        if not math.isfinite(train_loss):
            raise RuntimeError(f"Non-finite training loss in epoch {epoch}.")

        correct, total, _ = evaluate(model, val_loader)
        row = {
            "epoch": epoch, "train_loss": train_loss, "train_seconds": train_seconds,
            "updates": updates, "validation_correct": correct, "validation_total": total,
            "validation_accuracy": correct / total,
        }
        history.append(row)
        if correct > best_correct:
            best_correct = correct
            best_epoch = epoch
            best_model = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
        rng = {"next_paddle_seed": epoch_seed} if epoch_seed is not None else {
            "paddle_cpu_rng": paddle.get_rng_state("cpu"),
            "paddle_gpu_rng": paddle.get_rng_state("gpu") if args.device.startswith("gpu") else None,
        }
        save_paddle({
            "config": config, "history": history, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "best_model": best_model,
            "best_correct": best_correct, "best_epoch": best_epoch,
            "numpy_rng": np.random.get_state(), "python_rng": random.getstate(), **rng,
        }, checkpoint_path)
        save_json(history, output_dir / "epoch_log.json")
        print(
            f"epoch {epoch:02d}/{args.epochs} | loss {train_loss:.5f} | "
            f"val {correct}/{total} ({correct / total:.2%}) | train {train_seconds:.2f}s",
            flush=True,
        )

    save_json(history, output_dir / "epoch_log.json")
    model.set_state_dict(best_model)
    save_paddle(model.state_dict(), output_dir / "best.pdparams")
    model.set_state_dict(paddle.load(str(output_dir / "best.pdparams")))
    correct, total, confusion = evaluate(model, val_loader)
    if correct != best_correct:
        raise RuntimeError("Best-weight validation did not reproduce its logged accuracy.")
    return {
        "status": "completed", "completed_epochs": len(history), "best_epoch": best_epoch,
        "validation_correct": correct, "validation_total": total, "validation_accuracy": correct / total,
        "confusion_matrix_cat_dog": confusion,
        "last_validation_accuracy": history[-1]["validation_accuracy"],
        "last_validation_correct": history[-1]["validation_correct"],
        "train_seconds": sum(row["train_seconds"] for row in history),
        "optimizer_updates": sum(row["updates"] for row in history),
        "single_image_forward_median_ms": forward_latency_ms(model, val_loader),
        "log_path": "epoch_log.json", "best_weights": "best.pdparams", "checkpoint": "last.pdckpt",
    }
