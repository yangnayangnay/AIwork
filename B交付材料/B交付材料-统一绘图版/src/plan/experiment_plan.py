"""独立的 VGG 调参方案。默认仅预览，--run 才训练，--report 只读本方案的记录。"""

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path
import sys

import numpy as np
import paddle
from paddle import nn

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import train_vgg11 as train


EPOCHS = 100
SPLIT_SHA = "1f9f9ee95aeaac8f9d7f35f4a3eea04579ea05f2e55e341732360e58b57d42bf"
FEATURE_SHA = "fdbeb6b2b8aef7a77be570ff53979d1c9fc17f59ca0a96423701f84a665edc82"
# 编号 -> (名称，直接参照组，相对参照组唯一的改动)。0 组之外都可直接追溯。
GROUPS = {
    0: ("基线", None, {}),
    1: ("降低学习率", 0, {"learning_rate": 0.0003}),
    2: ("提高学习率", 0, {"learning_rate": 0.003}),
    3: ("优化器", 0, {"optimizer": "RMSProp"}),
    4: ("激活函数", 0, {"activation": "LeakyReLU(0.1)"}),
    5: ("优化器与激活", 3, {"activation": "LeakyReLU(0.1)"}),
    6: ("卷积批归一化", 0, {"batch_norm": True}),
    7: ("训练批量", 0, {"batch_size": 32}),
    8: ("分类头宽度", 0, {"head_width": 256}),
    9: ("随机丢弃概率", 0, {"dropout": 0.3}),
    10: ("L2 正则化", 0, {"weight_decay": 0.0001}),
    11: ("标签平滑", 0, {"label_smoothing": 0.1}),
    12: ("网络深度", 0, {"model": "VGG-13"}),
    13: ("低学习率随机对照", 6, {"learning_rate": 0.0003}),
    14: ("预训练全网 A", 6, {"initialization": "ImageNet-1K"}),
    15: ("预训练全网 B", 13, {"initialization": "ImageNet-1K"}),
    16: ("预训练冻结前三级", 15, {"frozen_stages": 3}),
    17: ("预训练冻结全部特征", 15, {"frozen_stages": 5}),
}
BASE = dict(model="VGG-11", learning_rate=0.001, optimizer="Adam", activation="ReLU",
            batch_norm=False, batch_size=64, head_width=512, dropout=0.5, weight_decay=0.0,
            label_smoothing=0.0, initialization="random", frozen_stages=0, seed=42,
            validation_batch_size=64, loss="CrossEntropyLoss", dtype="float32", feature_size=32)
SIZES = {"train": 8000, "val": 2000, "test": 2000}
SECTIONS = {0: "正式比较", 6: "单项扩展", 13: "配对随机对照", 14: "ImageNet 迁移学习"}


def settings(group):
    _, ref, change = GROUPS[group]
    return BASE.copy() if ref is None else {**settings(ref), **change}


def changes(group):
    return "，".join(f"{k}={v}" for k, v in settings(group).items() if v != BASE[k]) or "基线"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class TransferVGG(train.VGG11):
    """每轮调用 train() 后保持冻结段的 BN 统计量不变。"""

    def __init__(self, frozen_stages):
        super().__init__(batch_norm=True)
        self.frozen_end = 0
        pools = 0
        for i, layer in enumerate(self.features):
            if pools >= frozen_stages:
                break
            for parameter in layer.parameters():
                parameter.stop_gradient = True
            self.frozen_end = i + 1
            if isinstance(layer, nn.MaxPool2D):
                pools += 1
        self.train()

    def train(self, mode=True):
        if not mode:
            super().eval()
            return self
        super().train()
        for i in range(self.frozen_end):
            self.features[i].training = False
        return self


def build_model(group):
    """只重建结构。交给 D 时直接加载该组的完整 best.pdparams。"""
    cfg = settings(group)
    if cfg["frozen_stages"]:
        return TransferVGG(cfg["frozen_stages"])
    model = train.VGG11(batch_norm=cfg["batch_norm"])
    if cfg["model"] == "VGG-13":
        # 第 1、2 阶段的池化前各增加一个同宽卷积和 ReLU。
        layers = []
        stage = 0
        for layer in model.features:
            if isinstance(layer, nn.MaxPool2D):
                if stage < 2:
                    c = (64, 128)[stage]
                    layers.extend([nn.Conv2D(c, c, 3, padding=1), nn.ReLU()])
                stage += 1
            layers.append(layer)
        model.features = nn.Sequential(*layers)
    if cfg["activation"] != "ReLU":
        for block in (model.features, model.classifier):
            for i, layer in enumerate(block):
                if isinstance(layer, nn.ReLU):
                    block[i] = nn.LeakyReLU(0.1)
    if cfg["head_width"] != 512:
        width = cfg["head_width"]
        model.classifier[1] = nn.Linear(512, width)
        model.classifier[4] = nn.Linear(width, width)
        model.classifier[7] = nn.Linear(width, 2)
    if cfg["dropout"] != 0.5:
        for i in (3, 6):
            model.classifier[i] = nn.Dropout(cfg["dropout"])
    return model


class SmoothedCE(nn.Layer):
    """Paddle 2.2.2 的交叉熵不支持 label_smoothing 关键字。"""

    def __init__(self, epsilon):
        super().__init__()
        self.epsilon = epsilon
        self.loss = nn.CrossEntropyLoss(soft_label=True)

    def forward(self, scores, labels):
        targets = nn.functional.one_hot(labels.reshape([-1]), 2).astype("float32")
        return self.loss(scores, (1 - self.epsilon) * targets + self.epsilon / 2)


def components(group, features=None):
    cfg = settings(group)
    model = build_model(group)
    if cfg["initialization"] == "ImageNet-1K":
        from vgg11 import load_imagenet_features
        # 2.2.2 的 set_state_dict 可以返回 None，键、维度和类型在加载时检查。
        model.set_state_dict(load_imagenet_features(model, features))
    opt = paddle.optimizer.RMSProp if cfg["optimizer"] == "RMSProp" else paddle.optimizer.Adam
    params = [p for p in model.parameters() if not p.stop_gradient]
    options = dict(rho=0.95, epsilon=1e-6, momentum=0.0, centered=False) if opt is paddle.optimizer.RMSProp else {}
    optimizer = opt(learning_rate=cfg["learning_rate"], parameters=params,
                    weight_decay=cfg["weight_decay"] or None, **options)
    loss = SmoothedCE(cfg["label_smoothing"]) if cfg["label_smoothing"] else nn.CrossEntropyLoss()
    return model, optimizer, loss


def run(args, target):
    if args.epochs != EPOCHS:
        raise ValueError(f"本方案每组固定训练 {EPOCHS} 轮")
    cfg = settings(args.run)
    artifacts = args.a_project.resolve() / "artifacts"
    digest = sha256(artifacts / "cifar10_catdog_splits.npz")
    if digest != SPLIT_SHA:
        raise ValueError("数据 SHA-256 与 A 的固定划分不符")
    sys.path.insert(0, str(artifacts.parent))
    from a_data import build_dataloaders

    args.device = "gpu:0"
    paddle.set_device(args.device)
    paddle.set_default_dtype("float32")
    train_loader, val_loader, _, info = build_dataloaders(
        artifacts_dir=artifacts, batch_size=cfg["batch_size"], seed=cfg["seed"], num_workers=0)
    if info["split_sizes"] != SIZES or info["label_map"] != "cat=0, dog=1":
        raise ValueError("请核对 A 的数据划分与标签")
    if cfg["batch_size"] != cfg["validation_batch_size"]:
        val_loader = paddle.io.DataLoader(val_loader.dataset, batch_size=64, shuffle=False,
                                          num_workers=0, drop_last=False)
    if args.imagenet_features:
        cfg.update(feature_sha256=sha256(args.imagenet_features),
                   feature_source="TorchVision VGG11_BN_Weights.IMAGENET1K_V1")
        if cfg["feature_sha256"] != FEATURE_SHA:
            raise ValueError("请使用随训练包提供的同一份 VGG11-BN 特征文件")
    model, optimizer, loss = components(args.run, args.imagenet_features)
    cfg.update(group=args.run, python_version=platform.python_version(), numpy_version=np.__version__,
               paddle_version=paddle.__version__, device=paddle.device.get_device(),
               gpu_name=paddle.device.cuda.get_device_name(), split_sha256=digest,
               split_sizes=info["split_sizes"], label_map=info["label_map"],
               trainable_params=sum(int(np.prod(p.shape)) for p in model.parameters() if not p.stop_gradient))
    target.mkdir(parents=True, exist_ok=True)
    print(f"第 {args.run} 组 | 共 {EPOCHS} 轮 | {changes(args.run)} | {target}", flush=True)
    try:
        result = train.train_experiment(model, optimizer, loss, train_loader, val_loader,
                                        args, target, cfg)
    except (Exception, KeyboardInterrupt) as exc:
        with (target / "interruptions.log").open("a", encoding="utf-8") as log:
            print(f"{type(exc).__name__}: {exc}", file=log)
        raise
    train.save_json({"config": cfg, **result}, target / "summary.json")


def validated_rows(root, epochs=EPOCHS):
    if epochs != EPOCHS:
        raise ValueError(f"本方案仅汇总训练满 {EPOCHS} 轮的结果")
    if not root.is_dir():
        raise ValueError(f"未找到结果目录 {root}")
    rows = {}
    reference = None
    for group in GROUPS:
        folder = root / f"b{group:02d}"
        path = folder / "summary.json"
        if not path.is_file():
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        cfg = r["config"]
        setup = tuple(cfg[k] for k in ("python_version", "paddle_version", "gpu_name", "split_sha256"))
        if reference is None:
            reference = setup
        if (setup != reference or cfg["group"] != group or not cfg["gpu_name"] or cfg["split_sha256"] != SPLIT_SHA
                or any(cfg.get(k) != v for k, v in settings(group).items())
                or cfg["split_sizes"] != SIZES or cfg["label_map"] != "cat=0, dog=1"
                or r["status"] != "completed" or r["completed_epochs"] != epochs):
            raise ValueError(f"第 {group} 组配置、环境或轮数不符，请检查 {path}")
        if group >= 14 and cfg["feature_sha256"] != FEATURE_SHA:
            raise ValueError("不同预训练组的特征权重不一致")
        history = json.loads((folder / r["log_path"]).read_text(encoding="utf-8"))
        matrix = r["confusion_matrix_cat_dog"]
        correct = r["validation_correct"]
        steps = 8000 // cfg["batch_size"]
        if (len(history) != epochs or [h["epoch"] for h in history] != list(range(1, epochs + 1))
                or any(h["validation_total"] != 2000 or h["updates"] != steps for h in history)
                or any(not math.isfinite(h["train_loss"]) or h["train_seconds"] <= 0 for h in history)
                or history[-1]["validation_correct"] != r["last_validation_correct"]
                or history[-1]["validation_accuracy"] != r["last_validation_accuracy"]
                or max((h["validation_correct"], -h["epoch"]) for h in history) != (correct, -r["best_epoch"])
                or r["validation_total"] != 2000 or r["validation_accuracy"] != correct / 2000
                or [sum(row) for row in matrix] != [1000, 1000] or matrix[0][0] + matrix[1][1] != correct
                or r["optimizer_updates"] != epochs * steps
                or not math.isclose(sum(h["train_seconds"] for h in history), r["train_seconds"])
                or (root.resolve() != (PROJECT.parent / "logs").resolve() and
                    (not (folder / r["best_weights"]).is_file() or not (folder / r["checkpoint"]).is_file()))):
            raise ValueError(f"第 {group} 组日志、权重或统计值不一致，请检查 {folder}")
        rows[group] = r
    if root.resolve() == (PROJECT.parent / "logs").resolve():
        records = json.loads((root / "verification.json").read_text(encoding="utf-8"))
        for entry in records["verified"]:
            g = entry["group"]
            if entry["validation_correct"] != rows[g]["validation_correct"] or entry["confusion_matrix_cat_dog"] != rows[g]["confusion_matrix_cat_dog"]:
                raise ValueError(f"第 {g} 组与核验记录不符")
            if g in (0, 5, 6, 14) and sha256(PROJECT.parent / "weights" / f"b{g:02d}.pdparams") != entry["weights_sha256"]:
                raise ValueError(f"第 {g} 组交接权重不匹配")
    return rows


def report(root, epochs=EPOCHS):
    rows = validated_rows(root, epochs)
    print(f"### 成员 B 验证记录（每组 {epochs} 轮）")
    if rows:
        env = next(iter(rows.values()))["config"]
        print(f"\n已完成 {len(rows)}/18 组，Python {env['python_version']}，"
              f"PaddlePaddle {env['paddle_version']}，{env['gpu_name']}。仅统计完整验证集，未评估测试集。")
    for g, (name, ref, _) in GROUPS.items():
        if g in SECTIONS:
            print(f"\n#### {SECTIONS[g]}\n")
            print("|组|设置|参照|较参照（百分点）|最佳轮|正确数 / 2000|最佳准确率|末轮准确率|训练秒|更新数|可训练参数|矩阵（猫、狗）|单图 ms|权重（相对结果目录）|")
            print("|" + "---|" * 14)
        prefix = f"|{g}|{name} · {changes(g)}|{ref if ref is not None else '—'}|"
        if g not in rows:
            print(prefix + "—|待完成|" + "—|" * 9)
            continue
        r = rows[g]
        delta = f"{(r['validation_correct'] - rows[ref]['validation_correct']) / 20:+.2f}" if ref in rows else "—"
        print(prefix + f"{delta}|{r['best_epoch']}|{r['validation_correct']}|{r['validation_accuracy']:.2%}|"
              f"{r['last_validation_accuracy']:.2%}|{r['train_seconds']:.2f}|{r['optimizer_updates']}|{r['config']['trainable_params']}|"
              f"{r['confusion_matrix_cat_dog']}|{r['single_image_forward_median_ms']:.3f}|"
              f"`b{g:02d}/{r['best_weights']}`|")
    print("\n#### 配对差值\n")
    print("|组别对照|最佳准确率差（百分点）|训练秒数差|猫判为狗增减|狗判为猫增减|")
    print("|---|---:|---:|---:|---:|")
    pairs = [(i, 0) for i in range(1, 14)] + [(5, 3), (5, 4), (13, 1), (13, 6),
            (14, 6), (15, 13), (15, 14), (16, 15), (17, 15), (17, 16)]
    for a, b in pairs:
        if a not in rows or b not in rows:
            continue
        r, s = rows[a], rows[b]
        m, n = r["confusion_matrix_cat_dog"], s["confusion_matrix_cat_dog"]
        print(f"|{a} − {b}|{(r['validation_correct'] - s['validation_correct']) / 20:+.2f}|"
              f"{r['train_seconds'] - s['train_seconds']:+.2f}|{m[0][1] - n[0][1]:+d}|{m[1][0] - n[1][0]:+d}|")
    for name, groups in (("激活函数与优化器", (5, 3, 4, 0)), ("预训练与学习率", (15, 13, 14, 6))):
        if all(i in rows for i in groups):
            a, b, c, d = groups
            x, y, z, w = (rows[i]["validation_correct"] for i in groups)
            print(f"\n{name}的交互差值（A{a} − A{b}）−（A{c} − A{d}）为 {(x-y-z+w)/20:+.2f} 个百分点。")
    for name, groups in (("正式比较", range(6)), ("随机初始化", range(14)), ("迁移学习", range(14, 18))):
        if all(i in rows for i in groups):
            best = max(rows[i]["validation_correct"] for i in groups)
            winners = "、".join(str(i) for i in groups if rows[i]["validation_correct"] == best)
            print(f"\n{name}中第 {winners} 组验证正确数最高，达到 {best}/2000（{best/2000:.2%}）。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", type=int, choices=GROUPS, help="训练指定组")
    mode.add_argument("--report", action="store_true", help="只读检查并打印 Markdown 表格")
    parser.add_argument("--epochs", type=int, default=EPOCHS, choices=(EPOCHS,),
                        help=f"每组固定 {EPOCHS} 轮，含续训前已完成的轮次")
    parser.add_argument("--root", type=Path, help="本轮实验专用的结果根目录")
    parser.add_argument("--a-project", type=Path, default=train.A_PROJECT)
    parser.add_argument("--imagenet-features", type=Path, help="公开 ImageNet VGG11-BN 特征 NPZ")
    parser.add_argument("--resume", action="store_true", help="从同组最后一轮继续")
    args = parser.parse_args()
    if args.run is None and (args.resume or args.imagenet_features):
        parser.error("--resume 和 --imagenet-features 仅用于 --run")
    if args.run is None and not args.report:
        print(f"共 {len(GROUPS)} 组，每组 {EPOCHS} 轮，合计 {len(GROUPS) * EPOCHS} 轮")
        for group, (name, ref, _) in GROUPS.items():
            print(f"{group:2}  {name}  参照 {ref if ref is not None else '—'}  {changes(group)}")
        return
    if args.root is None:
        parser.error("请指定结果根目录 --root")
    if args.report:
        report(args.root, args.epochs)
        return
    if args.run >= 14:
        if not args.imagenet_features or not args.imagenet_features.is_file():
            parser.error("第 14–17 组需要 --imagenet-features 指向转换后的官方特征 NPZ")
    elif args.imagenet_features:
        parser.error("第 0–13 组仅允许随机初始化")
    if args.run == 5:
        if not args.root.is_dir() or not {3, 4}.issubset(validated_rows(args.root)):
            parser.error("第 5 组需要先完成本目录的第 3、4 组")
    if args.root.resolve() == (PROJECT.parent / "logs").resolve():
        parser.error("交付日志目录为只读记录，请用新的 --root")
    target = args.root / f"b{args.run:02d}"
    # A first-epoch interruption has no completed checkpoint to restore.
    if not args.resume and target.exists() and any(
            p.name not in ("interruptions.log", "last.pdckpt.tmp") for p in target.iterdir()):
        parser.error(f"{target} 非空，请使用新目录或同组续训")
    if args.resume and not (target / "last.pdckpt").is_file():
        parser.error(f"{target} 缺少同组 last.pdckpt")
    run(args, target)


if __name__ == "__main__":
    main()
