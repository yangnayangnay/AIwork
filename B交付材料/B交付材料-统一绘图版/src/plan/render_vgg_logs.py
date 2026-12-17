"""Convert B's logs and call plot_training_log.py for every figure."""
import argparse
import json
import math
from pathlib import Path

from plot_training_log import plot_training_log, plot_pretraining_comparison


ROOT = Path(__file__).resolve().parents[2]


def convert(folder, group):
    source = folder / f"b{group:02d}"
    summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    data = json.loads((source / "epoch_log.json").read_text(encoding="utf-8"))
    cfg = summary["config"]
    if (cfg["group"] != group or summary["status"] != "completed"
            or summary["completed_epochs"] != 100 or len(data) != 100):
        raise ValueError(f"Unexpected experiment or incomplete history: {source}")
    best = max(data, key=lambda row: row["validation_correct"])
    matrix = summary["confusion_matrix_cat_dog"]
    if (best["epoch"] != summary["best_epoch"] or
            best["validation_correct"] != summary["validation_correct"] or
            best["validation_accuracy"] != summary["validation_accuracy"] or
            [sum(row) for row in matrix] != [1000, 1000] or
            matrix[0][0] + matrix[1][1] != best["validation_correct"]):
        raise ValueError(f"Best epoch and validation matrix disagree: {source}")
    settings = dict(cfg)
    settings["pretrained"] = cfg["initialization"] == "ImageNet-1K"
    if cfg["batch_norm"]:
        settings["model"] += "-BN"
    epochs = []
    for index, row in enumerate(data, 1):
        correct, total = row["validation_correct"], row["validation_total"]
        if (index != row["epoch"] or total != 2000 or correct / total != row["validation_accuracy"]
                or not math.isfinite(row["train_loss"])):
            raise ValueError(f"Invalid epoch {index}: {source}")
        val = dict(correct=correct, total=total, accuracy=row["validation_accuracy"])
        # Only the best epoch has a recorded matrix. Never copy it to other epochs.
        if index == best["epoch"]:
            val["confusion_matrix"] = matrix
        epochs.append(dict(epoch=index, mean_training_loss=row["train_loss"],
                           validation=val, parameter_updates=row["updates"],
                           training_seconds=row["train_seconds"]))
    run = dict(settings=settings, epochs=epochs, best_epoch=best["epoch"],
               confusion_matrix_labels=["cat", "dog"])
    labels = ("baseline", "lr_0003", "lr_003", "rmsprop", "leaky_relu",
              "rmsprop_leaky_relu", "batch_norm", "batch_32", "head_256",
              "dropout_03", "l2_0001", "label_smoothing", "vgg13",
              "bn_lr_0003", "imagenet_full_lr_001", "imagenet_full_lr_0003",
              "imagenet_freeze_3", "imagenet_head_only")
    target = folder / f"b{group:02d}_{labels[group]}.json"
    target.write_text(json.dumps(run, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=ROOT / "logs",
                        help="Directory containing b00 through b17")
    folder = parser.parse_args().logs.resolve()
    logs = [convert(folder, group) for group in range(18)]
    for path in logs:
        print(plot_training_log(path), flush=True)
    output = folder.parent if folder.name == "logs" else folder
    for a, b in [(6, 14), (13, 15)]:
        target = output / "figures" / f"compare_b{a:02d}_b{b:02d}.png"
        print(plot_pretraining_comparison(logs[a], logs[b], target), flush=True)


if __name__ == "__main__":
    main()
