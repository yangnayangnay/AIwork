"""A-part: unified PaddlePaddle Dataset/DataLoader for the cat/dog project.

B (VGG-11) and C (ResNet-18) must use exactly these loaders and transforms so
that the comparison is fair. D must reuse the same preprocessing for prediction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import paddle
from paddle.io import DataLoader, Dataset
from paddle.vision import transforms

from .prepare_data import LABEL_MAP, prepare

MEAN = [0.4914, 0.4822, 0.4465]
STD = [0.2023, 0.1994, 0.2010]
SPLITS_FILE = "cifar10_catdog_splits.npz"


def load_splits(npz_path: str | Path = "artifacts/cifar10_catdog_splits.npz") -> dict:
    with np.load(npz_path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


class CatDogDataset(Dataset):
    """uint8 NHWC images -> float32 CHW tensors; labels are 0=cat, 1=dog.

    Augmentation is implemented in numpy so the loader has no cv2/PIL
    dependency. It is equivalent to RandomCrop(32, padding=4, reflect) plus
    RandomHorizontalFlip(p=0.5) followed by ToTensor and Normalize.
    """

    PADDING = 4

    def __init__(self, images: np.ndarray, labels: np.ndarray, train: bool = False):
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError(f"expected NHWC 32x32x3 images, got {images.shape}")
        self.images = images
        self.labels = np.asarray(labels, dtype=np.int64)
        self.train = train
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),  # HWC uint8 -> CHW float32 in [0, 1]
                transforms.Normalize(mean=MEAN, std=STD, data_format="CHW"),
            ]
        )

    def __len__(self) -> int:
        return len(self.labels)

    def _augment(self, image: np.ndarray) -> np.ndarray:
        p = self.PADDING
        padded = np.pad(image, ((p, p), (p, p), (0, 0)), mode="reflect")
        top = np.random.randint(0, 2 * p + 1)
        left = np.random.randint(0, 2 * p + 1)
        image = padded[top : top + 32, left : left + 32, :]
        if np.random.random() < 0.5:
            image = image[:, ::-1, :]
        return np.ascontiguousarray(image)

    def __getitem__(self, index: int):
        image = self.images[index]
        if self.train:
            image = self._augment(image)
        return self.transform(image), int(self.labels[index])


def load_mini_batch(
    npz_path: str | Path = "artifacts/mini_batch.npz",
) -> tuple[np.ndarray, np.ndarray]:
    """Real, balanced 32-image smoke-test batch exported by A."""
    with np.load(npz_path, allow_pickle=False) as f:
        return f["images"], f["labels"]


def preprocess_single(image: np.ndarray):
    """Eval/prediction preprocessing for one HWC uint8 image -> CHW tensor.

    This is the same transform used by the val/test DataLoader, so D's single
    image prediction and the final evaluation never drift apart.
    """
    if image.ndim != 3 or image.shape != (32, 32, 3):
        raise ValueError(f"expected one HWC 32x32x3 image, got {image.shape}")
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD, data_format="CHW"),
        ]
    )(image)


def build_dataloaders(
    data_root: str | Path | None = None,
    artifacts_dir: str | Path = "artifacts",
    batch_size: int = 64,
    seed: int = 42,
    num_workers: int = 0,
    val_per_class: int = 1000,
) -> tuple[DataLoader, DataLoader, DataLoader, dict]:
    """Return (train, val, test) loaders and a short info dict.

    If the exported split file is missing, it is generated from the course
    CIFAR-10 package first, so this is the single entry point for B/C/D.
    """
    artifacts = Path(artifacts_dir)
    npz_path = artifacts / SPLITS_FILE
    if not npz_path.exists():
        prepare(data_root, artifacts, seed=seed, val_per_class=val_per_class)

    np.random.seed(seed)
    paddle.seed(seed)
    d = load_splits(npz_path)
    exported_map = {int(k): int(v) for k, v in json.loads(str(d["label_map"])).items()}
    if exported_map != LABEL_MAP:
        raise ValueError("label map in exported data differs from the agreed map")

    datasets = {
        "train": CatDogDataset(d["x_train"], d["y_train"], train=True),
        "val": CatDogDataset(d["x_val"], d["y_val"], train=False),
        "test": CatDogDataset(d["x_test"], d["y_test"], train=False),
    }
    loaders = {
        name: DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(name == "train"),
            num_workers=num_workers,
            drop_last=False,
        )
        for name, ds in datasets.items()
    }
    info = {
        "label_map": "cat=0, dog=1",
        "preprocess_train": "numpy reflect pad=4 + random crop 32 + horizontal flip p=0.5 -> ToTensor -> Normalize(CIFAR-10 mean/std)",
        "preprocess_eval": "ToTensor -> Normalize(CIFAR-10 mean/std)",
        "mean": MEAN,
        "std": STD,
        "split_sizes": {k: len(v) for k, v in datasets.items()},
        "output": "float32 CHW in [0,1] after normalization; int64 labels",
    }
    return loaders["train"], loaders["val"], loaders["test"], info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    train, val, test, info = build_dataloaders(
        args.data_root, args.artifacts_dir, batch_size=args.batch_size
    )
    print(json.dumps(info, ensure_ascii=False, indent=2))
    for name, loader in (("train", train), ("val", val), ("test", test)):
        # Exhaust one batch so the older Paddle reader can finish its prefetch thread.
        dataset = loader.dataset
        sample = paddle.io.Subset(dataset, range(min(args.batch_size, len(dataset))))
        sample_loader = DataLoader(sample, batch_size=args.batch_size, num_workers=0)
        for images, labels in sample_loader:
            print(
                f"{name}: batch images={tuple(images.shape)} dtype={images.dtype} "
                f"labels={tuple(labels.shape)} label_range="
                f"[{int(labels.min())},{int(labels.max())}]"
            )


if __name__ == "__main__":
    main()
