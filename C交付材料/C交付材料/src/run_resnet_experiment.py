"""Run one of C's controlled ResNet experiments on the local CIFAR-10 split."""

import argparse
import json
import sys
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from time import perf_counter

import numpy as np
import paddle

from experiment_data import SPLIT_FILENAME, default_member_a, resolve_artifacts_dir, sha256_file
from resnet18 import build_resnet, load_resnet
from train_resnet18 import (
    CLASS_NAMES,
    evaluate_accuracy,
    load_validation_examples,
    measure_single_image_forward,
    synchronize_device,
    train_steps,
)


C_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MEMBER_A = default_member_a(C_ROOT)


def save_checkpoint(state, path):
    pending_path = path.with_suffix(path.suffix + ".tmp")
    paddle.save(state, str(pending_path))
    pending_path.replace(path)


def write_log(result, path):
    pending_path = path.with_suffix(".json.tmp")
    pending_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    pending_path.replace(path)


def write_training_figure(log_path):
    try:
        from plot_training_log import plot_training_log

        figure_path = plot_training_log(log_path)
    except (ImportError, OSError, KeyError, TypeError, ValueError) as error:
        print(f"Could not plot {log_path}: {error}", file=sys.stderr)
    else:
        print(f"Training figure: {figure_path}")


def main(
    argv=None, *, weight_initializer=None, pretrained_weights=None, patience_start_floor=0,
    cutout_size_override=None,
):
    config_path = C_ROOT / "configs" / "resnet_experiments.json"
    configs = json.loads(config_path.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=tuple(configs["experiments"]))
    parser.add_argument("--epochs", type=int, help="Maximum total epochs, including on resume")
    parser.add_argument("--seed", type=int, help="Override the configured training seed")
    parser.add_argument(
        "--patience", type=int,
        help="Stop after this many consecutive epochs without a new best accuracy (0 disables)",
    )
    parser.add_argument(
        "--min-epochs", type=int, help="Minimum total epochs before early stopping is allowed",
    )
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--member-a-dir", type=Path, default=DEFAULT_MEMBER_A)
    parser.add_argument("--artifacts-dir", type=Path, help="Directory containing A's fixed split file")
    parser.add_argument(
        "--output-dir", type=Path, help="Output root for a new run; with --resume, keep the source run intact",
    )
    parser.add_argument("--resume", type=Path, help="An existing run's last.pdstate checkpoint")
    args = parser.parse_args(argv)

    changes = configs["experiments"][args.experiment]
    if cutout_size_override is not None:
        changes = {**changes, "cutout_size": cutout_size_override}
    config = {**configs["baseline"], **changes}
    if args.seed is not None:
        config["seed"] = args.seed
    cutout_size = config.get("cutout_size", 0)
    target_epochs = args.epochs if args.epochs is not None else config["initial_epochs"]
    if target_epochs < 1:
        parser.error("--epochs must be positive")
    if not 0 <= config["seed"] <= 2**32 - target_epochs:
        parser.error("The training seed and epoch count must keep all epoch seeds in [0, 2**32 - 1].")
    if args.patience is not None and args.patience < 0:
        parser.error("--patience must be non-negative")
    if args.min_epochs is not None and args.min_epochs < 1:
        parser.error("--min-epochs must be positive")
    if args.device == "gpu" and not paddle.is_compiled_with_cuda():
        parser.error("The current PaddlePaddle build does not support CUDA.")

    member_a = args.member_a_dir.resolve()
    data_dir = resolve_artifacts_dir(member_a, args.artifacts_dir)
    split_file = data_dir / SPLIT_FILENAME
    if not split_file.is_file():
        parser.error(f"A's data split is missing: {split_file}")
    if not (member_a / "a_data" / "data_loader.py").is_file():
        parser.error(f"A's data loader is missing in {member_a}")

    sys.path.insert(0, str(member_a))
    data_loader = import_module("a_data.data_loader")

    paddle.set_device(args.device)
    seed = config["seed"]
    train_loader, val_loader, _, data = data_loader.build_dataloaders(
        artifacts_dir=data_dir, batch_size=config["batch_size"], seed=seed, num_workers=0
    )
    if data["split_sizes"] != {"train": 8000, "val": 2000, "test": 2000}:
        raise ValueError("A's data split has unexpected sizes.")
    if cutout_size:
        data = {
            **data,
            "preprocess_train": (
                f'{data["preprocess_train"]} -> Cutout {cutout_size}x{cutout_size}'
                " (one full zero-filled square per image)"
            ),
        }

    model = build_resnet(config["depth"], config["activation"])
    split_digest = sha256_file(split_file)
    settings = {
        **config,
        "experiment": args.experiment,
        "changes_from_baseline": changes,
        "model": "ResNet-{}".format(config["depth"]),
        "pretrained": False,
        "loss": "cross_entropy",
        "optimizer": "Adam",
        "precision": "float32",
        "device": paddle.get_device(),
        "gpu_name": paddle.device.cuda.get_device_name() if args.device == "gpu" else None,
        "paddle_version": paddle.__version__,
        "numpy_version": np.__version__,
        "python_version": sys.version.split()[0],
        "split_file": str(split_file),
        "split_sha256": split_digest,
        "data": data,
    }
    if pretrained_weights is not None:
        settings["pretrained"] = True
        settings["pretrained_weights"] = pretrained_weights

    source_checkpoint = args.resume.resolve() if args.resume else None
    previous_early_stopping = {}
    previous_stop_reason = None
    resumed_from = None
    previous = None
    if source_checkpoint:
        previous = paddle.load(str(source_checkpoint))
        if previous["settings"] != settings:
            parser.error("Checkpoint settings differ from the current experiment or environment.")
        history = previous["epochs"]
        if target_epochs <= len(history):
            parser.error("--epochs must exceed the checkpoint's completed epochs.")
        best_epoch = previous["best_epoch"]
        best_model = previous["best_model"]
        previous_early_stopping = previous.get("early_stopping", {})
        previous_stop_reason = previous.get("stop_reason")
        resumed_from = (
            str(source_checkpoint) if args.output_dir else previous.get("resumed_from")
        )
    else:
        if weight_initializer is not None:
            weight_initializer(model)
        history = []
        best_epoch = 0
        best_model = None

    optimizer = paddle.optimizer.Adam(
        learning_rate=config["learning_rate"], parameters=model.parameters()
    )
    if source_checkpoint:
        model.set_state_dict(previous["model"])
        optimizer.set_state_dict(previous["optimizer"])
        del previous

    patience = args.patience if args.patience is not None else previous_early_stopping.get("patience", 0)
    min_epochs = (
        args.min_epochs if args.min_epochs is not None else previous_early_stopping.get("min_epochs", 1)
    )
    if patience and min_epochs > target_epochs:
        parser.error("--min-epochs cannot exceed --epochs when early stopping is enabled.")

    patience_start_epoch = max(len(history), patience_start_floor)
    if (
        previous_stop_reason != "early_stopping"
        and previous_early_stopping.get("patience") == patience
        and previous_early_stopping.get("min_epochs") == min_epochs
    ):
        patience_start_epoch = previous_early_stopping["patience_start_epoch"]
    early_stopping = {
        "patience": patience,
        "min_epochs": min_epochs,
        "patience_start_epoch": patience_start_epoch,
    }

    if source_checkpoint and args.output_dir is None:
        run_dir = source_checkpoint.parent
        last_path = source_checkpoint
    else:
        now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        output_dir = (args.output_dir or C_ROOT / "artifacts").resolve()
        run_dir = output_dir / "checkpoints" / ("resnet_{}_{}".format(args.experiment, now))
        run_dir.mkdir(parents=True)
        last_path = run_dir / "last.pdstate"

    log_path = run_dir.parent.parent / "logs" / (run_dir.name + ".json")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    best_path = run_dir / "best.pdparams"
    if resumed_from and args.output_dir:
        save_checkpoint(best_model, best_path)
    result = {
        "settings": {**settings, "target_epochs": target_epochs},
        "epochs": history,
        "best_checkpoint": str(best_path),
        "resume_checkpoint": str(last_path),
        "confusion_matrix_labels": list(CLASS_NAMES),
        "early_stopping": early_stopping,
        "resumed_from": resumed_from,
    }
    print(
        "Experiment {}: {}, {}, LR={}, device={}, target_epochs={}".format(
            args.experiment, settings["model"], settings["activation"], settings["learning_rate"],
            settings["device"], target_epochs,
        ),
        flush=True,
    )
    print("Run directory: {}".format(run_dir), flush=True)
    steps = len(train_loader)
    for epoch in range(len(history) + 1, target_epochs + 1):
        # Keep batch order and augmentation repeatable across groups and resumes.
        epoch_seed = seed + epoch - 1
        np.random.seed(epoch_seed)
        paddle.seed(epoch_seed)
        synchronize_device()
        started = perf_counter()
        losses = train_steps(
            model, train_loader, optimizer, steps,
            cutout_size=cutout_size, cutout_seed=epoch_seed,
        )
        synchronize_device()
        training_seconds = perf_counter() - started

        validation = evaluate_accuracy(model, val_loader)
        if validation["total"] != data["split_sizes"]["val"]:
            raise RuntimeError("Validation did not cover the complete split.")
        history.append({
            "epoch": epoch,
            "mean_training_loss": sum(losses) / len(losses),
            "parameter_updates": len(losses),
            "training_seconds": training_seconds,
            "validation": validation,
        })
        if best_epoch == 0 or validation["correct"] > history[best_epoch - 1]["validation"]["correct"]:
            best_epoch = epoch
            best_model = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            save_checkpoint(best_model, best_path)

        stagnant_epochs = epoch - max(best_epoch, patience_start_epoch)
        stop_reason = None
        if epoch == target_epochs:
            stop_reason = "epoch_limit"
        elif patience and epoch >= min_epochs and stagnant_epochs >= patience:
            stop_reason = "early_stopping"

        save_checkpoint({
            "settings": settings,
            "epochs": history,
            "best_epoch": best_epoch,
            "best_model": best_model,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "early_stopping": early_stopping,
            "stop_reason": stop_reason,
            "resumed_from": resumed_from,
        }, last_path)
        result.update(
            completed_epochs=len(history),
            best_epoch=best_epoch,
            best_validation=history[best_epoch - 1]["validation"],
            parameter_updates=sum(record["parameter_updates"] for record in history),
            training_seconds=sum(record["training_seconds"] for record in history),
            stop_reason=stop_reason,
        )
        write_log(result, log_path)
        print(
            "Epoch {}/{}  validation={:.2%}  best_epoch={}  train={:.1f} s".format(
                epoch, target_epochs, validation["accuracy"], best_epoch, training_seconds
            ),
            flush=True,
        )
        if stop_reason == "early_stopping":
            print(
                f"Early stopping at epoch {epoch}: no new best validation accuracy "
                f"for {stagnant_epochs} consecutive epochs.",
                flush=True,
            )
            break

    # The latest checkpoint is the source of truth after an interrupted run.
    save_checkpoint(best_model, best_path)
    del optimizer, model
    best = load_resnet(best_path, config["depth"], config["activation"])
    examples = load_validation_examples(split_file, data_loader.preprocess_single)
    result["single_image_validation_indices"] = [index for index, _, _ in examples]
    result["single_image_forward_latency"] = measure_single_image_forward(
        best, [image for _, _, image in examples]
    )
    write_log(result, log_path)
    write_training_figure(log_path)
    print("Best validation accuracy: {:.2%}".format(result["best_validation"]["accuracy"]))
    print("Single-image forward: {:.2f} ms".format(result["single_image_forward_latency"]["median_ms"]))
    print("Resume checkpoint: {}".format(last_path))
    print("Log: {}".format(log_path))


if __name__ == "__main__":
    main()
