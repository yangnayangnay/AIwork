"""Check the PaddlePaddle kernel and member A's data loader before training."""

import argparse
import math
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--member-a-dir", type=Path, default=Path("/home/aistudio/work/member_a"))
    parser.add_argument("--artifacts-dir", type=Path, help="Directory with the reproduced NPZ file")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args()

    print("Python", sys.version.split()[0], "at", sys.executable, flush=True)
    if sys.version_info < (3, 7):
        raise SystemExit("A's loader requires Python 3.7 or newer. Start a compatible PaddlePaddle kernel.")

    import paddle

    print("PaddlePaddle", paddle.__version__, "CUDA build", paddle.is_compiled_with_cuda())
    paddle.set_device(args.device)
    print("Active device", paddle.get_device())

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from experiment_data import SPLIT_FILENAME, resolve_artifacts_dir

    member_a_dir = args.member_a_dir.resolve()
    artifacts_dir = resolve_artifacts_dir(member_a_dir, args.artifacts_dir)
    loader_path = member_a_dir / "a_data" / "data_loader.py"
    split_path = artifacts_dir / SPLIT_FILENAME
    for path in (loader_path, split_path):
        if not path.is_file():
            raise SystemExit("Required file is missing: {}".format(path))

    sys.path.insert(0, str(member_a_dir))
    from a_data import data_loader

    if Path(data_loader.__file__).resolve() != loader_path.resolve():
        raise SystemExit("Another copy of a_data is loaded. Restart the kernel and rerun this check.")
    print("A loader", loader_path)
    print("Reproduced data", split_path)

    batch_size = 4
    train, val, test, info = data_loader.build_dataloaders(
        artifacts_dir=artifacts_dir, batch_size=batch_size, num_workers=0
    )
    assert info["split_sizes"] == {"train": 8000, "val": 2000, "test": 2000}, info["split_sizes"]
    loaders = {"train": train, "val": val, "test": test}
    batches = {name: next(iter(loader)) for name, loader in loaders.items()}
    for name, (images, labels) in batches.items():
        assert tuple(images.shape) == (batch_size, 3, 32, 32), name
        assert images.dtype == paddle.float32, name
        assert tuple(labels.shape) == (batch_size,), name
        assert labels.dtype in (paddle.int32, paddle.int64), name
        label_values = labels.numpy().tolist()
        assert set(label_values) <= {0, 1}, name
        print(name, "images", tuple(images.shape), images.dtype, "labels", label_values)

    images, labels = batches["train"]
    classifier = paddle.nn.Linear(3 * 32 * 32, 2)
    logits = classifier(paddle.flatten(images, start_axis=1))
    loss = paddle.nn.functional.cross_entropy(logits, labels.astype("int64"))
    loss_value = float(loss.item())
    assert math.isfinite(loss_value), loss_value
    loss.backward()
    assert classifier.weight.grad is not None
    print("PASS: A loader and Paddle forward/backward check, loss = {:.6f}".format(loss_value))


if __name__ == "__main__":
    main()
