"""在真实训练批次上检查全部配置，不写入正式实验目录。"""

import platform
import sys

import numpy as np
import paddle

from experiment_plan import (FEATURE_SHA, GROUPS, PROJECT, SPLIT_SHA, components,
                             settings, sha256, train)


def check():
    print("Python", platform.python_version(), "PaddlePaddle", paddle.__version__,
          "NumPy", np.__version__, flush=True)
    if not paddle.is_compiled_with_cuda() or paddle.device.cuda.device_count() < 1:
        raise RuntimeError("请在 AI Studio 选择 GPU 环境，并检查当前 Python 内核。")
    paddle.set_device("gpu:0")
    paddle.set_default_dtype("float32")
    print("GPU", paddle.device.cuda.get_device_name(), flush=True)
    artifacts = train.A_PROJECT / "artifacts"
    features = PROJECT.parent / "weights" / "vgg11_bn_features.npz"
    if sha256(artifacts / "cifar10_catdog_splits.npz") != SPLIT_SHA or sha256(features) != FEATURE_SHA:
        raise ValueError("固定数据或特征文件校验失败，请重新解压训练包。")
    sys.path.insert(0, str(train.A_PROJECT))
    from a_data import build_dataloaders, preprocess_single

    loader, val, _, _ = build_dataloaders(artifacts_dir=artifacts, batch_size=64, seed=42)
    sample, _ = val.dataset[0]
    np.testing.assert_allclose(sample.numpy(), preprocess_single(val.dataset.images[0]).numpy())
    images, labels = next(iter(loader))
    for group in GROUPS:
        paddle.seed(42)
        cfg = settings(group)
        model, opt, criterion = components(group, features if group >= 14 else None)
        model.train()
        frozen = {k: v.numpy().copy() for k, v in model.state_dict().items()
                  if k.startswith("features.") and int(k.split(".")[1]) < getattr(model, "frozen_end", 0)}
        if len(frozen) != {16: 24, 17: 48}.get(group, 0):
            raise ValueError(f"第 {group} 组冻结范围错误")
        before = model.classifier[-1].weight.numpy().copy()
        size = cfg["batch_size"]
        scores, loss = train.train_batch(model, opt, criterion, images[:size], labels[:size])
        if list(scores.shape) != [size, 2] or not np.isfinite(loss.numpy()).all():
            raise ValueError(f"第 {group} 组输出或损失错误")
        if np.array_equal(before, model.classifier[-1].weight.numpy()):
            raise ValueError(f"第 {group} 组未更新分类头")
        for key, value in frozen.items():
            np.testing.assert_array_equal(value, model.state_dict()[key].numpy())
        print(f"b{group:02d} 通过，批量 {size}，损失 {loss.numpy().item():.6f}", flush=True)
        del model, opt, criterion
    print("18 组 GPU 检查通过。短训不计入实验成绩。")


if __name__ == "__main__":
    check()
