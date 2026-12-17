"""Evaluate or predict with the delivered 96x96 single-forward VGG11-BN."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import paddle

from a_data import build_dataloaders, preprocess_single
from vgg11 import VGG11

ROOT = Path(__file__).resolve().parent
CLASSES = ("cat", "dog")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_model(device):
    paddle.set_device(device)
    paddle.set_default_dtype("float32")
    verification = json.loads((ROOT / "logs/single_view_verification.json").read_text(encoding="utf-8"))
    weights = ROOT / "weights/best.pdparams"
    if sha256(weights) != verification["best_weights_sha256"]:
        raise ValueError("Weight checksum does not match the selected checkpoint.")
    model = VGG11(batch_norm=True, feature_size=96)
    current = model.state_dict()
    saved = paddle.load(str(weights))
    if set(current) != set(saved) or any(tuple(current[k].shape) != tuple(saved[k].shape) for k in current):
        raise ValueError("Weight names or shapes do not match VGG11-BN.")
    model.set_state_dict(saved)
    model.eval()
    return model, verification


@paddle.no_grad()
def evaluate(model, split):
    artifacts = ROOT / "artifacts"
    config = json.loads((ROOT / "logs/config.json").read_text(encoding="utf-8"))
    if sha256(artifacts / "cifar10_catdog_splits.npz") != config["split_sha256"]:
        raise ValueError("Dataset checksum does not match the experiment.")
    _, val, test, _ = build_dataloaders(artifacts_dir=artifacts, batch_size=64, seed=42)
    loader = val if split == "val" else test
    counts = np.zeros((2, 2), dtype=np.int64)
    for inputs, labels in loader:
        predictions = model(inputs).argmax(axis=1).numpy().reshape(-1)
        np.add.at(counts, (labels.numpy().reshape(-1), predictions), 1)
    correct, total = int(counts.trace()), int(counts.sum())
    return dict(split=split, correct=correct, total=total, accuracy=correct / total,
                confusion_matrix_cat_dog=counts.tolist())


@paddle.no_grad()
def predict(model, path):
    from PIL import Image

    resampling = getattr(Image, "Resampling", Image)
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB").resize((32, 32), resampling.BILINEAR))
    inputs = preprocess_single(rgb).unsqueeze(0)
    probs = paddle.nn.functional.softmax(model(inputs), axis=1).numpy()[0]
    return dict(predicted=CLASSES[int(probs.argmax())],
                probabilities={name: float(prob) for name, prob in zip(CLASSES, probs)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--split", choices=("val", "test"))
    mode.add_argument("--image", type=Path)
    args = parser.parse_args()
    model, recorded = load_model(args.device)
    if args.image:
        result = predict(model, args.image)
    else:
        result = evaluate(model, args.split or "val")
        if result["split"] == "val":
            result["matches_training_log"] = all(result[key] == recorded[key] for key in (
                "correct", "total", "confusion_matrix_cat_dog",
            ))
    result.update(views=1, device=paddle.device.get_device(), paddle_version=paddle.__version__)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
