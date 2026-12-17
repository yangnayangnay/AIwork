"""A-part: filter CIFAR-10 to cat/dog, fix the split, and export real data.

The split follows the course rule: keep the official CIFAR-10 test set as the
final hold-out test set, and carve the validation set out of the official
training set, stratified by class. Label mapping is fixed as cat=0, dog=1.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import tarfile
from pathlib import Path

import numpy as np

LABEL_MAP = {3: 0, 5: 1}  # CIFAR-10 original label -> project label
CLASS_NAMES = {0: "cat", 1: "dog"}
SEED = 42
VAL_PER_CLASS = 1000
MINI_BATCH_SIZE = 32
IMAGE_SIZE = (32, 32, 3)


def find_data_root(explicit: str | Path | None = None) -> Path:
    """Locate either a cifar-10-batches-py directory or the official tar.gz."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("CIFAR10_ROOT"):
        candidates.append(Path(os.environ["CIFAR10_ROOT"]))
    candidates.extend(
        [Path("data"), Path("/home/aistudio/data"), Path("~/data").expanduser()]
    )

    for base in candidates:
        if not base.exists():
            continue
        if base.is_file() and base.name.endswith((".tar.gz", ".tgz")):
            return base
        for p in (base / "cifar-10-batches-py", base / "cifar-10-python.tar.gz"):
            if p.exists():
                return p
        for p in base.glob("*/cifar-10-batches-py"):
            if p.is_dir():
                return p
        for p in base.glob("*/cifar-10-python.tar.gz"):
            if p.is_file():
                return p
    raise FileNotFoundError(
        "CIFAR-10 not found. Pass --data-root, set CIFAR10_ROOT, or place the "
        "course package under ./data or /home/aistudio/data."
    )


def _unpickle(stream) -> dict:
    return pickle.load(stream, encoding="latin1")


def load_raw_cifar10(root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return raw flat arrays for the official train and test splits."""
    train_names = [f"data_batch_{i}" for i in range(1, 6)]
    test_name = "test_batch"

    if root.is_file():
        with tarfile.open(root, "r:gz") as tf:
            members = set(tf.getnames())

            def read(name: str) -> dict:
                matches = [m for m in members if m.endswith("/" + name) or m == name]
                if not matches:
                    raise FileNotFoundError(f"{name} not found in {root}")
                f = tf.extractfile(matches[0])
                if f is None:
                    raise IOError(f"cannot read {name} from {root}")
                return _unpickle(f)

            train_parts = [read(n) for n in train_names]
            test_part = read(test_name)
    else:
        def read(name: str) -> dict:
            with (root / name).open("rb") as f:
                return _unpickle(f)

        train_parts = [read(n) for n in train_names]
        test_part = read(test_name)

    def get(part: dict, key: str):
        # Older CIFAR-10 pickles use bytes keys; the course package may use str.
        if key.encode("latin1") in part:
            return part[key.encode("latin1")]
        if key in part:
            return part[key]
        raise KeyError(key)

    def stack(parts: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        x = np.concatenate([get(p, "data") for p in parts], axis=0)
        y = np.concatenate([np.asarray(get(p, "labels")) for p in parts], axis=0)
        return x, y

    x_train, y_train = stack(train_parts)
    x_test, y_test = stack([test_part])
    return x_train, y_train, x_test, y_test


def filter_catdog(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep original classes 3/5 and map them to 0/1; output uint8 NHWC."""
    mask = np.isin(y, list(LABEL_MAP))
    images = x[mask].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).astype(np.uint8)
    labels = np.array([LABEL_MAP[int(v)] for v in y[mask]], dtype=np.int64)
    return images, labels


def stratified_split(
    images: np.ndarray, labels: np.ndarray, val_per_class: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    val_idx: list[int] = []
    for cls in (0, 1):
        idx = np.where(labels == cls)[0]
        if val_per_class >= len(idx):
            raise ValueError(f"val_per_class={val_per_class} >= class size {len(idx)}")
        shuffled = rng.permutation(idx)
        val_idx.extend(shuffled[:val_per_class].tolist())
        train_idx.extend(shuffled[val_per_class:].tolist())
    train_idx = rng.permutation(np.asarray(train_idx))
    val_idx = rng.permutation(np.asarray(val_idx))
    return images[train_idx], labels[train_idx], images[val_idx], labels[val_idx]


def class_count(labels: np.ndarray) -> dict[str, int]:
    return {
        "cat": int(np.count_nonzero(labels == 0)),
        "dog": int(np.count_nonzero(labels == 1)),
        "total": int(len(labels)),
    }


def save_sample_images(
    images: np.ndarray, labels: np.ndarray, out_dir: Path, per_class: int = 4
) -> list[str]:
    """Export a few real images so the team can eyeball image/label pairs."""
    try:
        from PIL import Image
    except ImportError:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for cls in (0, 1):
        idx = np.where(labels == cls)[0][:per_class]
        for n, i in enumerate(idx):
            path = out_dir / f"{CLASS_NAMES[cls]}_{n}.png"
            Image.fromarray(images[i]).save(path)
            saved.append(path.as_posix())
    return saved


def prepare(
    data_root: str | Path | None = None,
    artifacts_dir: str | Path = "artifacts",
    seed: int = SEED,
    val_per_class: int = VAL_PER_CLASS,
    mini_batch_size: int = MINI_BATCH_SIZE,
) -> dict:
    """Build the fixed split and write all hand-off artifacts. Returns stats."""
    artifacts = Path(artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)

    source = find_data_root(data_root)
    raw_train_x, raw_train_y, raw_test_x, raw_test_y = load_raw_cifar10(source)
    train_all_x, train_all_y = filter_catdog(raw_train_x, raw_train_y)
    test_x, test_y = filter_catdog(raw_test_x, raw_test_y)
    x_train, y_train, x_val, y_val = stratified_split(
        train_all_x, train_all_y, val_per_class, seed
    )

    # Real mini batch for B/C/D smoke tests: balanced, taken from the train split.
    mb_per_class = mini_batch_size // 2
    mb_idx: list[int] = []
    for cls in (0, 1):
        mb_idx.extend(np.where(y_train == cls)[0][:mb_per_class].tolist())
    mb_idx = np.asarray(mb_idx)
    np.savez_compressed(
        artifacts / "mini_batch.npz",
        images=x_train[mb_idx],
        labels=y_train[mb_idx],
        label_map=json.dumps(LABEL_MAP),
    )

    np.savez_compressed(
        artifacts / "cifar10_catdog_splits.npz",
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=test_x,
        y_test=test_y,
        seed=np.array(seed),
        label_map=json.dumps(LABEL_MAP),
    )

    stats = {
        "data_source": source.as_posix(),
        "seed": seed,
        "label_map": {"3_cifar_cat": 0, "5_cifar_dog": 1},
        "class_names": {0: "cat", 1: "dog"},
        "image_shape_hwc": list(IMAGE_SIZE),
        "split_rule": (
            "official CIFAR-10 test set kept as final test; validation carved "
            f"out of official train with {val_per_class} images per class"
        ),
        "raw_cifar10": {
            "train_total": int(len(raw_train_y)),
            "test_total": int(len(raw_test_y)),
        },
        "splits": {
            "train": class_count(y_train),
            "val": class_count(y_val),
            "test": class_count(test_y),
        },
        "mini_batch": class_count(y_train[mb_idx]),
        "artifacts": {
            "splits": (artifacts / "cifar10_catdog_splits.npz").as_posix(),
            "mini_batch": (artifacts / "mini_batch.npz").as_posix(),
            "stats": (artifacts / "split_stats.json").as_posix(),
        },
        "sample_images": save_sample_images(x_train, y_train, artifacts / "samples"),
    }
    (artifacts / "split_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=None, help="dataset dir or .tar.gz")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--val-per-class", type=int, default=VAL_PER_CLASS)
    parser.add_argument("--mini-batch-size", type=int, default=MINI_BATCH_SIZE)
    args = parser.parse_args()
    stats = prepare(
        args.data_root,
        args.artifacts_dir,
        args.seed,
        args.val_per_class,
        args.mini_batch_size,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
