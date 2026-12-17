"""Run the group 4 ResNet-34 + ReLU CIFAR-10 cat/dog experiment with ImageNet initialization."""

import argparse
from pathlib import Path

from paddle.utils.download import get_weights_path_from_url

import run_resnet_experiment
from resnet18 import load_model_state, set_model_state


C_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = C_ROOT / "artifacts" / "pretrained_resnet34"
PRETRAINED_WEIGHTS_URL = "https://paddle-hapi.bj.bcebos.com/models/resnet34.pdparams"
PRETRAINED_WEIGHTS_MD5 = "8d2275cf8706028345f78ac0e1d31969"
PRETRAINED_WEIGHTS_METADATA = {
    "dataset": "ImageNet",
    "url": PRETRAINED_WEIGHTS_URL,
    "md5": PRETRAINED_WEIGHTS_MD5,
}
EXCLUDED_PRETRAINED_KEYS = frozenset({"conv1.weight", "fc.weight", "fc.bias"})


def apply_pretrained_state(model, source_state):
    """Copy matching ImageNet weights while keeping the adapted input and classifier layers."""
    target_state = model.state_dict()
    unexpected = sorted(set(source_state) - set(target_state))
    missing = []
    shape_mismatches = []
    for key, target_value in target_state.items():
        if key in EXCLUDED_PRETRAINED_KEYS:
            continue
        if key not in source_state:
            missing.append(key)
            continue
        source_shape = tuple(source_state[key].shape)
        target_shape = tuple(target_value.shape)
        if source_shape != target_shape:
            shape_mismatches.append(
                "{} (source {}, target {})".format(key, source_shape, target_shape)
            )

    problems = []
    if missing:
        problems.append("missing keys: {}".format(", ".join(missing)))
    if unexpected:
        problems.append("unexpected keys: {}".format(", ".join(unexpected)))
    if shape_mismatches:
        problems.append("shape mismatches: {}".format("; ".join(shape_mismatches)))
    if problems:
        raise ValueError("Pretrained state does not match model: " + " | ".join(problems))

    merged_state = dict(target_state)
    for key in target_state:
        if key not in EXCLUDED_PRETRAINED_KEYS:
            merged_state[key] = source_state[key]

    set_model_state(model, merged_state)


def initialize_pretrained_weights(model):
    weight_path = get_weights_path_from_url(PRETRAINED_WEIGHTS_URL, PRETRAINED_WEIGHTS_MD5)
    apply_pretrained_state(model, load_model_state(weight_path))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--member-a-dir",
        type=Path,
        help="Member A's delivery directory (defaults to the shared runner's default)",
    )
    parser.add_argument("--artifacts-dir", type=Path, help="Directory containing A's fixed split file")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--epochs", type=int, default=100, help="Maximum total training epochs (default: 100)")
    parser.add_argument(
        "--cutout-size", type=int, choices=(8, 16), help="Side length of the training-only Cutout mask",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Output root for a new run (defaults to <C>/artifacts/pretrained_resnet34 "
            "or its cutout_8 or cutout_16 subdirectory); "
            "when resuming without this option, resume in place"
        ),
    )
    parser.add_argument("--resume", type=Path, help="An existing run's last.pdstate checkpoint")
    args = parser.parse_args(argv)

    runner_args = [
        "--experiment", "4",
        "--epochs", str(args.epochs),
        "--min-epochs", str(min(70, args.epochs)),
        "--patience", "20",
        "--device", args.device,
    ]
    if args.member_a_dir is not None:
        runner_args.extend(["--member-a-dir", str(args.member_a_dir)])
    if args.artifacts_dir is not None:
        runner_args.extend(["--artifacts-dir", str(args.artifacts_dir)])
    if args.output_dir is not None:
        runner_args.extend(["--output-dir", str(args.output_dir)])
    elif args.resume is None:
        output_dir = DEFAULT_OUTPUT_DIR
        if args.cutout_size is not None:
            output_dir = output_dir / f"cutout_{args.cutout_size}"
        runner_args.extend(["--output-dir", str(output_dir)])
    if args.resume is not None:
        runner_args.extend(["--resume", str(args.resume)])

    return run_resnet_experiment.main(
        runner_args,
        weight_initializer=initialize_pretrained_weights,
        pretrained_weights=dict(PRETRAINED_WEIGHTS_METADATA),
        patience_start_floor=60,
        cutout_size_override=args.cutout_size,
    )


if __name__ == "__main__":
    main()
