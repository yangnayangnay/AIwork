"""Render training figures from saved JSON logs."""

import argparse
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter


INK = "#18283b"
MUTED = "#516477"
GRID = "#dce5ee"
BLUE = "#255aa8"
TEAL = "#087d75"


def load_run(log_path):
    try:
        run = json.loads(log_path.read_text(encoding="utf-8"))
        rows = run["epochs"]
        best = next(row for row in rows if row["epoch"] == run["best_epoch"])
        return run, rows, best
    except (KeyError, StopIteration, TypeError, ValueError) as error:
        raise ValueError(f"{log_path}: missing or invalid training history or best epoch") from error


def format_curve(axis, xlabel, ylabel):
    axis.set_xlabel(xlabel, color=INK)
    axis.set_ylabel(ylabel, color=INK)
    axis.tick_params(colors=MUTED)
    axis.spines[["top", "right"]].set_visible(False)
    for side in ("bottom", "left"):
        axis.spines[side].set_color(GRID)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))


def draw_accuracy(axis, rows, best, label, color):
    axis.plot(
        [row["epoch"] for row in rows],
        [row["validation"]["accuracy"] * 100 for row in rows],
        color=color, linewidth=1.8, label=label,
    )
    axis.scatter(
        best["epoch"], best["validation"]["accuracy"] * 100,
        color=color, edgecolor="white", linewidth=1, s=60, zorder=4,
    )


def draw_matrix(axis, matrix, labels):
    axis.set_title("Validation confusion matrix", color=INK, loc="left", pad=12)
    if matrix is None:
        axis.text(0.5, 0.5, "Not recorded", ha="center", va="center", color=MUTED)
        axis.set_axis_off()
        return
    largest = max(value for row in matrix for value in row)
    axis.imshow(matrix, cmap="Blues", vmin=0, vmax=largest or 1)
    axis.set_xticks(range(len(labels)), labels)
    axis.set_yticks(range(len(labels)), labels)
    axis.set_xlabel("Predicted label", color=INK)
    axis.set_ylabel("Actual label", color=INK)
    axis.tick_params(length=0, colors=MUTED, pad=5)
    for spine in axis.spines.values():
        spine.set_visible(False)
    for row_index, row in enumerate(matrix):
        for column_index, value in enumerate(row):
            axis.text(
                column_index, row_index, f"{value:,}", ha="center", va="center",
                color="white" if value > largest * 0.55 else INK, weight="bold",
            )


def save_figure(figure, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pending_path = output_path.with_suffix(".tmp.png")
    FigureCanvasAgg(figure)
    figure.savefig(pending_path, dpi=160, facecolor="white")
    pending_path.replace(output_path)
    return output_path


def plot_training_log(log_path):
    log_path = Path(log_path)
    run, rows, best = load_run(log_path)
    settings = run.get("settings", {})
    model = settings.get("model", "ResNet")
    activation = settings.get("activation")
    if activation:
        activation = "ReLU" if activation == "relu" else activation
        model = f"{model} + {activation}"

    initialization = "ImageNet initialization" if settings.get("pretrained") else "Random initialization"
    details = [initialization]
    if "learning_rate" in settings:
        details.append(f"LR {settings['learning_rate']:g}")
    if "seed" in settings:
        details.append(f"Seed {settings['seed']}")
    if size := settings.get("cutout_size"):
        details.append(f"Cutout {size} × {size}")
    subtitle = "  |  ".join(details)

    figure = Figure(figsize=(12.6, 4.3), layout="constrained")
    loss_axis, accuracy_axis, matrix_axis = figure.subplots(
        1, 3, gridspec_kw={"width_ratios": [1.22, 1.22, 1.0]}
    )
    figure.suptitle(f"{model}\n{subtitle}", color=INK, fontsize=14, weight="bold")
    figure.supxlabel(log_path.stem, color=MUTED, fontsize=9)

    losses = [
        row["mean_training_loss"] if "mean_training_loss" in row else row["train_loss"]
        for row in rows
    ]
    loss_axis.plot(
        [row["epoch"] for row in rows], losses, color=BLUE, linewidth=1.8,
        marker="o" if len(rows) == 1 else None,
    )
    loss_axis.set_title("Training loss", color=INK, loc="left", pad=12)
    format_curve(loss_axis, "Epoch", "Mean cross-entropy")

    validation = best["validation"]
    best_label = f"Best {validation['accuracy']:.2%} · epoch {best['epoch']}"
    draw_accuracy(accuracy_axis, rows, best, best_label, TEAL)
    accuracy_axis.set_title("Validation accuracy", color=INK, loc="left", pad=12)
    format_curve(accuracy_axis, "Epoch", "Accuracy")
    accuracy_axis.yaxis.set_major_formatter(PercentFormatter(100))
    accuracy_axis.legend(loc="lower right", fontsize=9)

    labels = run.get("confusion_matrix_labels", ["cat", "dog"])
    draw_matrix(matrix_axis, validation.get("confusion_matrix"), [label.capitalize() for label in labels])

    output_root = log_path.parent.parent if log_path.parent.name == "logs" else log_path.parent
    return save_figure(figure, output_root / "figures" / f"{log_path.stem}.png")


def plot_pretraining_comparison(random_log, pretrained_log, output_path):
    figure = Figure(figsize=(9.0, 4.9), layout="constrained")
    axis = figure.subplots()
    random_run, random_rows, _ = load_run(random_log)
    pretrained_run, pretrained_rows, _ = load_run(pretrained_log)
    settings = random_run["settings"]
    other = pretrained_run["settings"]
    if settings.get("pretrained") or not other.get("pretrained"):
        raise ValueError("Provide the random run first and the pretrained run second.")
    for key in ("model", "activation", "learning_rate", "batch_size", "seed", "frozen_stages", "split_sha256"):
        if settings.get(key) != other.get(key):
            raise ValueError(f"Comparison mismatch: {key}")
    common = min(random_rows[-1]["epoch"], pretrained_rows[-1]["epoch"])
    model = settings["model"]
    lr = settings["learning_rate"]
    figure.suptitle(f"{model} validation accuracy by initialization (LR {lr:g})", color=INK, weight="bold")
    for log_path, name, color in (
        (random_log, "Random initialization", BLUE),
        (pretrained_log, "ImageNet initialization", TEAL),
    ):
        _, rows, best = load_run(log_path)
        label = f"{name} · {best['validation']['accuracy']:.2%} at epoch {best['epoch']}"
        draw_accuracy(axis, rows, best, label, color)
    axis.axvline(common, color=MUTED, linestyle="--", linewidth=1.1, label=f"Common budget · {common} epochs")
    format_curve(axis, "Epoch", "Validation accuracy")
    axis.yaxis.set_major_formatter(PercentFormatter(100))
    axis.legend(loc="lower right")
    return save_figure(figure, output_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+", help="Training log paths")
    parser.add_argument("--compare", action="store_true", help="Compare a random and a pretrained run")
    parser.add_argument("--output", type=Path, help="Comparison PNG path")
    args = parser.parse_args()
    if args.compare:
        if len(args.logs) != 2 or args.output is None or args.output.suffix.lower() != ".png":
            parser.error("--compare requires two logs and --output PATH.png")
        print(plot_pretraining_comparison(*args.logs, args.output))
    else:
        if args.output is not None:
            parser.error("--output is only available with --compare")
        for log_path in args.logs:
            try:
                print(plot_training_log(log_path))
            except (OSError, KeyError, TypeError, ValueError) as error:
                parser.exit(1, f"{log_path}: {error}\n")


if __name__ == "__main__":
    main()
