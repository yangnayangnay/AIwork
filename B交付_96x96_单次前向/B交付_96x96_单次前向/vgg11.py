"""VGG-11 adapted to 32 × 32 CIFAR-10 images."""

import numpy as np
import paddle
from paddle import nn


def load_imagenet_features(model, path):
    state = model.state_dict()
    expected = {name for name in state if name.startswith("features.")}
    with np.load(path, allow_pickle=False) as arrays:
        if set(arrays.files) != expected:
            raise ValueError("ImageNet feature keys do not match the VGG11-BN model.")
        for name in expected:
            value = arrays[name]
            if value.shape != tuple(state[name].shape) or value.dtype != np.float32:
                raise ValueError(f"Invalid shape or dtype for ImageNet feature {name}.")
            state[name] = paddle.to_tensor(value)
    return state


class VGG11(nn.Layer):
    """Return two logits per image, with class order cat, dog."""

    def __init__(self, batch_norm=False, feature_size=32):
        super().__init__()
        self.feature_size = feature_size
        stages = ((64,), (128,), (256, 256), (512, 512), (512, 512))
        features = []
        in_channels = 3
        for index, stage in enumerate(stages):
            for out_channels in stage:
                features.append(nn.Conv2D(in_channels, out_channels, 3, padding=1))
                if batch_norm:
                    features.append(nn.BatchNorm2D(out_channels))
                features.append(nn.ReLU())
                in_channels = out_channels
            if index == len(stages) - 1 and feature_size != 32:
                features.append(nn.AdaptiveMaxPool2D(1))
            else:
                features.append(nn.MaxPool2D(kernel_size=2, stride=2))
        self.features = nn.Sequential(*features)
        # Five pools reduce 32 × 32 to 1 × 1, so the first linear layer takes 512 features.
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 2),
        )

    def forward(self, images):
        if self.feature_size != 32:
            images = nn.functional.interpolate(
                images, size=[self.feature_size, self.feature_size],
                mode="bilinear", align_corners=False,
            )
        return self.classifier(self.features(images))
