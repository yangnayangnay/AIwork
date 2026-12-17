import math
from itertools import cycle
from statistics import median
from time import perf_counter

import numpy as np
import paddle
from paddle.nn import functional as F


CLASS_NAMES = ("cat", "dog")


def load_validation_examples(split_file, preprocess_single):
    """Prepare the first validation image of each class on the active device."""
    with np.load(split_file, allow_pickle=False) as splits:
        images = splits["x_val"]
        labels = splits["y_val"]

    examples = []
    device = paddle.get_device()
    for label, class_name in enumerate(CLASS_NAMES):
        index = int(np.flatnonzero(labels == label)[0])
        image = paddle.to_tensor(preprocess_single(images[index]), place=device).unsqueeze(0)
        examples.append((index, class_name, image))
    return examples


def synchronize_device():
    """Wait for queued GPU operations before reading a wall-clock timer."""
    if paddle.get_device().startswith("gpu"):
        paddle.device.cuda.synchronize()


def apply_cutout(images, size, rng):
    """Mask one full square per image after normalization."""
    batch_size, _, height, width = images.shape
    if not 1 <= size <= min(height, width):
        raise ValueError("Cutout size must fit within the image.")

    top = rng.integers(0, height - size + 1, size=(batch_size, 1))
    left = rng.integers(0, width - size + 1, size=(batch_size, 1))
    rows = np.arange(height)
    columns = np.arange(width)
    masked_rows = (rows >= top) & (rows < top + size)
    masked_columns = (columns >= left) & (columns < left + size)
    mask = ~(masked_rows[:, :, None] & masked_columns[:, None, :])
    mask = paddle.to_tensor(mask[:, None, :, :], place=images.place)
    return images * mask.astype(images.dtype)


def train_steps(model, loader, optimizer, steps, *, cutout_size=0, cutout_seed=None):
    """Run a limited number of training updates and return their losses."""
    if not 1 <= steps <= len(loader):
        raise ValueError("Training steps must be between 1 and {}.".format(len(loader)))

    model.train()
    initial_weight = model.fc.weight.numpy().copy()
    cutout_rng = np.random.default_rng(cutout_seed) if cutout_size else None
    losses = []
    for step, (images, labels) in zip(range(1, steps + 1), loader):
        if cutout_rng is not None:
            images = apply_cutout(images, cutout_size, cutout_rng)
        logits = model(images)
        if tuple(logits.shape) != (labels.shape[0], 2):
            raise RuntimeError("Expected two logits per image, got {}.".format(logits.shape))
        if labels.dtype != paddle.int64:
            labels = labels.astype("int64")
        loss = F.cross_entropy(logits, labels)
        loss_value = float(loss.item())
        if not math.isfinite(loss_value):
            raise RuntimeError("Non-finite training loss at step {}.".format(step))

        loss.backward()
        optimizer.step()
        optimizer.clear_grad()
        if step == 1 and np.array_equal(initial_weight, model.fc.weight.numpy()):
            raise RuntimeError("The classifier weights did not update on the first step.")
        losses.append(loss_value)
    return losses


@paddle.no_grad()
def evaluate_accuracy(model, loader):
    """Compute accuracy and class counts over the complete validation loader."""
    model.eval()
    confusion_matrix = np.zeros((2, 2), dtype=np.int64)
    for images, labels in loader:
        logits = model(images)
        if not bool(paddle.isfinite(logits).all().item()):
            raise RuntimeError("The model produced non-finite validation logits.")
        predictions = paddle.argmax(logits, axis=1).numpy()
        # Encode (actual, predicted) as 0, 1, 2, or 3.
        cells = 2 * labels.numpy() + predictions
        confusion_matrix += np.bincount(cells, minlength=4).reshape(2, 2)

    total = int(confusion_matrix.sum())
    if total == 0:
        raise RuntimeError("The validation loader returned no images.")
    correct = int(confusion_matrix.trace())
    return {
        "accuracy": correct / total,
        "correct": correct,
        "total": total,
        "confusion_matrix": confusion_matrix.tolist(),
    }


@paddle.no_grad()
def measure_single_image_forward(model, images):
    """Time the forward pass on preprocessed, device-resident images."""
    model.eval()
    warmup_calls = 10
    timed_calls = 30
    input_images = cycle(images)
    elapsed_ms = []
    is_gpu = paddle.get_device().startswith("gpu")

    for _ in range(warmup_calls):
        model(next(input_images))
    synchronize_device()

    for _ in range(timed_calls):
        image = next(input_images)
        start = perf_counter()
        model(image)
        if is_gpu:
            paddle.device.cuda.synchronize()
        elapsed_ms.append((perf_counter() - start) * 1000)

    return {
        "median_ms": median(elapsed_ms),
        "warmup_calls": warmup_calls,
        "timed_calls": timed_calls,
    }
