# 成员 B 交付 · VGG11-BN 96×96 单次前向

本包仅包含 96×96 单次前向复跑的入选模型。原数据输入为 32×32 RGB，模型内部双线性插值到 96×96。模型从第 44 轮的 64×64 ImageNet 微调权重出发，使用相同数据划分继续训练 24 轮。按完整验证集准确率选中第 8 轮。

| 指标 | 复跑结果 |
| --- | --- |
| 最佳单次前向验证准确率 | **93.95%（1,879 / 2,000，第 8 轮）** |
| 第 24 轮验证准确率 | 93.65%（1,873 / 2,000） |
| 验证混淆矩阵（行是真实，列是预测） | 猫→猫 941，猫→狗 59，狗→猫 62，狗→狗 938 |

## 运行方法

解压后，进入本说明所在的目录，用安装了 PaddlePaddle、NumPy 和 Pillow 的 Python 环境执行。验证和预测均使用一次前向，默认 CPU。同型号 GPU 配置可用 `--device gpu:0`。交付包已在本地 PaddlePaddle 3.3.1 验证，AI Studio 课程镜像上的运行状态待确认。

```bash
python run.py --split val
python run.py --image samples/dog_0.png
```

类别顺序为猫 0、狗 1。验证集来自成员 A 的固定 CIFAR-10 猫狗划分。指定 `--split test` 可供 D 在锁定候选后评估保留测试集。包中的 93.95% 来自验证集。

## 包内文件

- `weights/best.pdparams` 是第 8 轮权重。`vgg11.py` 是原模型源码，`run.py` 是单次前向评估及预测入口。
- `a_data/`、`artifacts/` 和 `samples/` 提供原数据预处理、固定划分与单图示例。
- `logs/` 保留原训练配置、24 轮日志、训练汇总和权重复核记录。`figures/vgg11_bn_96_single_view.png` 是训练损失、验证准确率及入选轮次混淆矩阵。
- 附带用户提供的原版 `plot_training_log.py`。`logs/vgg11_bn_96_single_view.json` 将原日志的字段整理成该脚本所需格式，原始数据保存在 `logs/epoch_log.json`。

安装 Matplotlib 后可重新生成图。

```bash
python plot_training_log.py logs/vgg11_bn_96_single_view.json
```
