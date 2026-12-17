"""Extract TorchVision's ImageNet VGG11-BN feature weights as NumPy arrays."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch


SOURCE_URL = "https://download.pytorch.org/models/vgg11_bn-6002323d.pth"
SOURCE_SHA256 = "6002323d9413ae02f657473d3ecbbd7f86ee496b8a0dc8dc6140a639a0fcf13d"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError("Expected the official TorchVision VGG11-BN IMAGENET1K_V1 checkpoint.")
    source = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    arrays = {}
    for name, tensor in source.items():
        if not name.startswith("features.") or name.endswith(".num_batches_tracked"):
            continue
        name = name.replace(".running_mean", "._mean").replace(".running_var", "._variance")
        arrays[name] = tensor.numpy()
    if len(arrays) != 48:
        raise ValueError(f"Expected 48 convolution and BN tensors, got {len(arrays)}.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez(stream, **arrays)
    print(f"Saved {args.output} from {SOURCE_URL} (SHA-256 {digest})")


if __name__ == "__main__":
    main()
