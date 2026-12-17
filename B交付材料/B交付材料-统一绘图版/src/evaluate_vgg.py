"""复核验证集或评估已锁定模型。默认只评估第 6 组验证集。"""
import argparse
import json
from pathlib import Path
import sys

import paddle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "member_a"))
from a_data import build_dataloaders, preprocess_single
from plan.experiment_plan import build_model, sha256
from train_vgg11 import evaluate


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_model(group=6, device="cpu"):
    paddle.set_device(device)
    paddle.set_default_dtype("float32")
    file = ROOT / "weights" / f"b{group:02d}.pdparams"
    records = read(ROOT / "logs/verification.json")["verified"]
    expected = next(x for x in records if x["group"] == group)
    if sha256(file) != expected["weights_sha256"]:
        raise ValueError("权重 SHA-256 与原记录不符")
    model = build_model(group)
    params = paddle.load(str(file))
    current = model.state_dict()
    if set(current) != set(params) or any(tuple(current[k].shape) != tuple(params[k].shape) for k in current):
        raise ValueError("模型与权重结构不一致")
    model.set_state_dict(params)
    model.eval()
    return model


@paddle.no_grad()
def predict(model, image):
    """image 为 uint8、32×32×3 的 RGB 数组。按猫、狗顺序返回概率。"""
    logits = model(preprocess_single(image).unsqueeze(0))
    return paddle.nn.functional.softmax(logits, axis=1).numpy()[0].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", type=int, choices=[0, 5, 6, 14], default=6)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    group = args.group
    summary = read(ROOT / "logs" / f"b{group:02d}" / "summary.json")
    artifacts = ROOT / "member_a/artifacts"
    if sha256(artifacts / "cifar10_catdog_splits.npz") != summary["config"]["split_sha256"]:
        raise ValueError("数据划分摘要不符")
    model = load_model(group, args.device)
    _, val, test, _ = build_dataloaders(artifacts_dir=artifacts, batch_size=64, seed=42, num_workers=0)
    loader = val if args.split == "val" else test
    correct, total, matrix = evaluate(model, loader)
    result = dict(group=group, split=args.split, device=paddle.device.get_device(),
                  paddle=paddle.__version__, best_epoch=summary["best_epoch"], correct=correct,
                  total=total, accuracy=correct / total, confusion_matrix_cat_dog=matrix)
    if args.split == "val":
        result["matches_training_log"] = (total == summary["validation_total"] and
                correct == summary["validation_correct"] and matrix == summary["confusion_matrix_cat_dog"])
        result["first_val_image_label"] = int(val.dataset.labels[0])
        result["first_val_image_probabilities_cat_dog"] = predict(model, val.dataset.images[0])
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
    if result.get("matches_training_log") is False:
        raise SystemExit("验证结果有差异，请核对版本、设备和数据。")


if __name__ == "__main__":
    main()
