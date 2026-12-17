"""Evaluate a saved ResNet checkpoint on A's fixed validation or test split."""

import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import paddle

from experiment_data import SPLIT_FILENAME, default_member_a, resolve_artifacts_dir, sha256_file
from resnet18 import load_resnet
from train_resnet18 import CLASS_NAMES, evaluate_accuracy


DEFAULT_MEMBER_A = default_member_a(Path(__file__).resolve().parents[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True, help="Training result JSON")
    parser.add_argument("--weights", type=Path, required=True, help="Selected best.pdparams file")
    parser.add_argument("--member-a-dir", type=Path, default=DEFAULT_MEMBER_A)
    parser.add_argument("--artifacts-dir", type=Path, help="Directory containing A's fixed split file")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()

    run = json.loads(args.log.read_text(encoding="utf-8"))
    config = run["settings"]
    member_a = args.member_a_dir.resolve()
    artifacts = resolve_artifacts_dir(member_a, args.artifacts_dir)
    split_file = artifacts / SPLIT_FILENAME
    if not split_file.is_file():
        parser.error(f"A's data split is missing: {split_file}")
    split_digest = sha256_file(split_file)
    if split_digest != config["split_sha256"]:
        parser.error("The local data split has a different SHA-256 hash from the training log.")

    sys.path.insert(0, str(member_a))
    data_loader = import_module("a_data.data_loader")
    paddle.set_device(args.device)
    _, val_loader, test_loader, data = data_loader.build_dataloaders(
        artifacts_dir=artifacts, batch_size=config["batch_size"], seed=config["seed"], num_workers=0
    )
    model = load_resnet(args.weights, depth=config["depth"], activation=config["activation"])
    loader = val_loader if args.split == "val" else test_loader
    result = evaluate_accuracy(model, loader)
    if result["total"] != data["split_sizes"][args.split]:
        raise RuntimeError("Evaluation did not cover the complete split.")

    report = {
        "experiment": config["experiment"],
        "epoch": run["best_epoch"],
        "split": args.split,
        "device": paddle.get_device(),
        "paddle_version": paddle.__version__,
        "split_sha256": split_digest,
        "confusion_matrix_labels": list(CLASS_NAMES),
        **result,
    }
    if args.split == "val":
        report["matches_training_log"] = result == run["best_validation"]
    print(json.dumps(report, indent=2))
    if args.split == "val" and not report["matches_training_log"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
