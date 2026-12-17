import pickle
from pathlib import Path

import paddle
from paddle import nn
from paddle.vision.models import resnet18, resnet34


class MetaAcon(nn.Layer):
    """Channel-wise meta-ACON from Ma et al. (CVPR 2021), section 3."""

    def __init__(self, channels):
        super().__init__()
        shape = [1, channels, 1, 1]
        self.p1 = self.create_parameter(shape, default_initializer=nn.initializer.Constant(1))
        self.p2 = self.create_parameter(shape, default_initializer=nn.initializer.Constant(0))
        hidden_channels = channels // 16
        self.reduce = nn.Conv2D(channels, hidden_channels, 1, bias_attr=False)
        self.expand = nn.Conv2D(hidden_channels, channels, 1, bias_attr=False)

    def forward(self, x):
        pooled = x.mean(axis=[2, 3], keepdim=True)
        beta = nn.functional.sigmoid(self.expand(self.reduce(pooled)))
        difference = (self.p1 - self.p2) * x
        return difference * nn.functional.sigmoid(beta * difference) + self.p2 * x


class MetaAconBlock(nn.Layer):
    """Keep the Paddle residual block's convolutions and replace its two ReLUs."""

    def __init__(self, block, channels):
        super().__init__()
        self.conv1 = block.conv1
        self.bn1 = block.bn1
        self.activation1 = MetaAcon(channels)
        self.conv2 = block.conv2
        self.bn2 = block.bn2
        self.activation2 = MetaAcon(channels)
        self.downsample = block.downsample

    def forward(self, x):
        residual = x if self.downsample is None else self.downsample(x)
        out = self.activation1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.activation2(out + residual)


def build_resnet(depth=18, activation="relu"):
    """Build a binary-classification ResNet with the same small-image input."""
    model = {18: resnet18, 34: resnet34}[depth](pretrained=False, num_classes=2)
    # Keep the input at 32×32 until the residual stages begin downsampling.
    model.conv1 = nn.Conv2D(
        in_channels=3,
        out_channels=64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias_attr=False,
    )
    model.maxpool = nn.Identity()
    if activation == "meta-acon":
        model.relu = MetaAcon(64)
        for stage, channels in zip(
            (model.layer1, model.layer2, model.layer3, model.layer4), (64, 128, 256, 512)
        ):
            for index, block in enumerate(stage):
                stage[index] = MetaAconBlock(block, channels)
    elif activation != "relu":
        raise ValueError("Unsupported activation: {}".format(activation))
    return model


class NumpyCheckpointUnpickler(pickle.Unpickler):
    """Resolve NumPy 2 module names when loading a model with NumPy 1."""

    def find_class(self, module, name):
        if module == "numpy._core" or module.startswith("numpy._core."):
            module = module.replace("numpy._core", "numpy.core", 1)
        return super().find_class(module, name)


def load_model_state(checkpoint_path):
    """Load a trusted Paddle model checkpoint, including NumPy 2 exports."""
    try:
        state = paddle.load(str(checkpoint_path))
    except ModuleNotFoundError as error:
        missing_module = error.name or ""
        if missing_module != "numpy._core" and not missing_module.startswith("numpy._core."):
            raise
        with Path(checkpoint_path).open("rb") as stream:
            state = NumpyCheckpointUnpickler(stream, encoding="latin1").load()
        state.pop("StructuredToParameterName@@", None)
    return state


def set_model_state(model, state):
    """Check all weights before assignment, including on Paddle 2.2.2."""
    expected = model.state_dict()
    missing = sorted(expected.keys() - state.keys())
    unexpected = sorted(state.keys() - expected.keys())
    mismatched_shapes = sorted(
        name for name in expected.keys() & state.keys()
        if tuple(expected[name].shape) != tuple(state[name].shape)
    )
    if missing or unexpected or mismatched_shapes:
        raise ValueError(
            f"Checkpoint does not match the selected ResNet configuration. "
            f"Missing: {missing}. Unexpected: {unexpected}. Wrong shapes: {mismatched_shapes}."
        )
    # Paddle 2.2.2 returns None. Newer versions report missing and unexpected keys.
    result = model.set_state_dict(state)
    if result is not None and any(result):
        raise ValueError(f"Paddle rejected checkpoint keys: {result}")


def load_resnet(checkpoint_path, depth=18, activation="relu"):
    """Load the saved parameters and prepare the model for inference."""
    model = build_resnet(depth, activation)
    set_model_state(model, load_model_state(checkpoint_path))
    model.eval()
    return model


def build_resnet18():
    return build_resnet()


def load_resnet18(checkpoint_path):
    return load_resnet(checkpoint_path)
