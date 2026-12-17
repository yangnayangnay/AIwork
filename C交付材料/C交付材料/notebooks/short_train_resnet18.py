"""Short-train ResNet-18 in AI Studio and verify prediction after reload."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import paddle


C_ROOT = Path(__file__).resolve().parents[1]
LEARNING_RATE = 0.001


@paddle.no_grad()
def check_single_image_predictions(trained, reloaded, examples, class_names):
    trained.eval()
    predictions = []
    for index, class_name, image in examples:
        trained_logits = trained(image).numpy()
        reloaded_logits = reloaded(image)
        np.testing.assert_allclose(
            reloaded_logits.numpy(), trained_logits, rtol=1e-5, atol=1e-6
        )
        prediction = int(paddle.argmax(reloaded_logits, axis=1).item())
        predictions.append(
            {
                "validation_index": index,
                "label": class_name,
                "prediction": class_names[prediction],
            }
        )
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--member-a-dir", type=Path, default=Path("/home/aistudio/work/member_a")
    )
    parser.add_argument("--artifacts-dir", type=Path, help="A's existing split directory")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    sys.path.insert(0, str(C_ROOT / "src"))
    from experiment_data import SPLIT_FILENAME, resolve_artifacts_dir

    member_a_dir = args.member_a_dir.resolve()
    a_artifacts = resolve_artifacts_dir(member_a_dir, args.artifacts_dir)
    split_file = a_artifacts / SPLIT_FILENAME
    if not split_file.is_file():
        parser.error("A's checked split file is missing: {}".format(split_file))

    paddle.set_device(args.device)
    sys.path.insert(0, str(member_a_dir))
    from a_data import data_loader
    from resnet18 import build_resnet18, load_resnet18
    from train_resnet18 import (
        CLASS_NAMES,
        evaluate_accuracy,
        load_validation_examples,
        measure_single_image_forward,
        synchronize_device,
        train_steps,
    )

    expected_loader = member_a_dir / "a_data" / "data_loader.py"
    if Path(data_loader.__file__).resolve() != expected_loader.resolve():
        raise RuntimeError("Another copy of a_data is loaded. Restart the kernel.")

    train_loader, val_loader, _, data_info = data_loader.build_dataloaders(
        artifacts_dir=a_artifacts,
        batch_size=args.batch_size,
        seed=args.seed,
        num_workers=0,
    )
    model = build_resnet18()
    optimizer = paddle.optimizer.Adam(
        learning_rate=LEARNING_RATE, parameters=model.parameters()
    )
    print("Training for {} steps.".format(args.train_steps), flush=True)
    synchronize_device()
    training_start = perf_counter()
    losses = train_steps(model, train_loader, optimizer, args.train_steps)
    synchronize_device()
    training_seconds = perf_counter() - training_start
    print("Training time: {:.2f} s".format(training_seconds))
    print("Training loss: first={:.4f}, last={:.4f}".format(losses[0], losses[-1]))

    run_id = datetime.now(timezone.utc).strftime("resnet18_short_%Y%m%dT%H%M%S_%fZ")
    checkpoint = C_ROOT / "artifacts" / "checkpoints" / (run_id + ".pdparams")
    log_file = C_ROOT / "artifacts" / "logs" / (run_id + ".json")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    paddle.save(model.state_dict(), str(checkpoint))

    reloaded = load_resnet18(checkpoint)
    examples = load_validation_examples(split_file, data_loader.preprocess_single)
    predictions = check_single_image_predictions(model, reloaded, examples, CLASS_NAMES)
    print("Saved and reloaded logits match on both single-image examples.")
    validation = evaluate_accuracy(reloaded, val_loader)
    if validation["total"] != data_info["split_sizes"]["val"]:
        raise RuntimeError("Validation did not cover the full split.")
    validation["confusion_matrix_labels"] = list(CLASS_NAMES)
    single_image_forward_latency = measure_single_image_forward(
        reloaded, [image for _, _, image in examples]
    )

    result = {
        "run_id": run_id,
        "model": "ResNet-18 with a 3x3 stride-1 input convolution and no initial pooling",
        "pretrained": False,
        "python": sys.version.split()[0],
        "paddle": paddle.__version__,
        "numpy": np.__version__,
        "device": paddle.get_device(),
        "split_file": str(split_file),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "train_steps": len(losses),
        "training_seconds": training_seconds,
        "training_losses": losses,
        "validation": validation,
        "single_image_predictions": predictions,
        "single_image_forward_latency": single_image_forward_latency,
        "checkpoint": str(checkpoint),
    }
    log_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Validation accuracy: {:.2%} ({}/{})".format(
        validation["accuracy"], validation["correct"], validation["total"]
    ))
    print("Confusion matrix (rows actual, columns predicted; order: cat, dog):")
    for row in validation["confusion_matrix"]:
        print(row)
    print("Single-image forward median: {:.2f} ms".format(
        single_image_forward_latency["median_ms"]
    ))
    for example in predictions:
        print("Single image: label={label}, prediction={prediction}".format(**example))
    print("Checkpoint:", checkpoint)
    print("Log:", log_file)


if __name__ == "__main__":
    main()
