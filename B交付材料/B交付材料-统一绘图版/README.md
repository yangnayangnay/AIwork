# 成员 B 交付说明

## 组长先看

[可编辑 Word 报告](report/成员B-VGG猫狗识别实验报告.docx)共四页，包含成员贡献、13 组正文表、实验分析、训练曲线、混淆矩阵及 B 与 C 的可比区间。原始组号保持不变。第 0–5 组用于双方正式比较，第 6、8、12、13、14、15、17 组补充结构和预训练分析。全套 18 组均在本地完成 100 轮，另 5 组保留在汇总和日志内。

- [正文 13 组](report/正文13组.csv)、[全部 18 组](report/全部18组.csv)、[1,800 条逐轮记录](report/逐轮数据.csv)和[双方正式组对照](report/BC正式组对照.csv)均为 UTF-8 CSV，Excel 可打开。准确率列按百分数数值记录，85.55 表示 85.55%，差值列单位为百分点。第 5 组主参照为第 0 组，另见[配对分析](logs/report.md)的 5 对 3、5 对 4。
- [浏览 20 张图](图表索引.html)或打开 [figures 文件夹](figures/)。单组图从左到右为训练损失、验证准确率和最佳轮的混淆矩阵。Word 报告图 1、图 2 分别使用[第 0 组](figures/b00_baseline.png)和[第 14 组](figures/b14_imagenet_full_lr_001.png)。表 1 的差值统一以第 0 组为参照。
- [配置清单](configs/vgg_experiments.json)列出各组的模型、变更、环境、原始记录及包内权重路径。每组 `logs/bNN/` 下有 `summary.json` 和 `epoch_log.json`。完整的 18 组权重摘要见[核验记录](logs/verification.json)。汇总日志内的文件名沿用训练时的相对路径，包内只提供下面 4 份最佳权重，不含优化器检查点。完整性列表见 `SHA256SUMS.txt`。
- 对比 C 时注意早停。B 的每组均为 100 轮，C 的正式组为 70–93 轮，C 正式第 5 组对应原始编号 7。双方的共同区间为前 70 轮，训练环境和版本不同。用于重算峰值的正确数序列及 C 的源日志文件名见[共同区间数据](configs/bc_common_window.json)。C 的第 4 组为 ResNet-34，第 3 组换用 meta-ACON，第 5 组组合两项。不要把不同设备的耗时直接作为架构快慢的证据。

## D 的权重与核验标准

| 用途 | 原组号与入选轮 | 验证正确数 | 准确率 | 验证矩阵 | 权重 |
|---|---|---:|---:|---|---|
| 共同基线 | 0，第 83 轮 | 1711 | 85.55% | [[887,113],[176,824]] | [b00](weights/b00.pdparams) |
| 正式六组最佳 | 5，第 98 轮 | 1741 | 87.05% | [[880,120],[139,861]] | [b05](weights/b05.pdparams) |
| 随机初始化最佳，默认交接 | 6，第 99 轮 | 1768 | 88.40% | [[937,63],[169,831]] | [b06](weights/b06.pdparams) |
| 允许外部预训练时的候选 | 14，第 83 轮 | 1794 | 89.70% | [[945,55],[151,849]] | [b14](weights/b14.pdparams) |

验证集共 2,000 张，矩阵行是真实类别，列为预测类别，两轴顺序均为猫、狗。第 5 组需使用 LeakyReLU，第 6、14 组需启用 BN，脚本会根据编号自动重建。第 14 组的推理直接使用完整权重，不再加载 ImageNet 初始特征。选定第 6 组可与从头训练的候选比较。若允许使用外部数据，应明确标注第 14 组为迁移学习。

### 验证与预测

完整解压，进入含本说明的目录。使用已安装 PaddlePaddle、NumPy 的 Python 环境。可直接打开[验证与单图预测 Notebook](验证与单图预测.ipynb)，建议先在 CPU 上核对第 6 组。Notebook 还需 Pillow 和 IPython，默认使用验证集首张图。输入是 32×32 RGB 的 uint8 数组，预测调用 A 的 `preprocess_single`，输出按猫 0、狗 1 排列。

```bash
python src/evaluate_vgg.py --group 6 --split val --device cpu
python src/evaluate_vgg.py --group 14 --split val --device cpu
python src/plan/experiment_plan.py --report --root logs
```

结果中的 `matches_training_log` 为 true 表示正确数和矩阵均已复现。GPU 环境可用 `--device gpu:0`。交付前四份权重均已在本地 GPU 上重载并复现相应的验证正确数与矩阵，结果在 `validation/bNN.json`。另在 CPU 上执行了第 6 组验证和单图预测。复核环境为 Python 3.12.3、PaddlePaddle 3.3.1、NumPy 2.5.5。GPU 环境警告为 Paddle 编译时 cuDNN 9.9、运行时 9.5。换设备时建议使用匹配版本。

**测试集留给 D。** 组长和 D 先锁定送测配置，再运行下列测试命令。示例采用第 6 组。将测试结果和验证结果分开保存，避免用测试集重新选择配置。输出文件已存在时脚本会拒绝覆盖。交付包没有测试集成绩。

```bash
python src/evaluate_vgg.py --group 6 --split test --device cpu --output results/b06_test.json
```

## 复现实验

正式训练来自本地 RTX 4070 Laptop GPU，Python 3.7.4、PaddlePaddle 2.2.2、NumPy 1.21.6、FP32、种子 42。为便于组内运行，交付副本将 A 的数据路径指向 `member_a`，训练入口统一为 `src/plan/experiment_plan.py`。数据沿用 A 的 CIFAR-10 猫狗固定划分，训练 8,000 张，验证和保留测试各 2,000 张，均猫狗各半。训练增强为反射填充 4 像素、随机裁剪和概率 0.5 的水平翻转，验证和预测仅缩放与标准化。见[数据统计](member_a/artifacts/split_stats.json)和[数据接口](member_a/a_data/data_loader.py)。

下列命令从上至下分别用于预览配置、逐组进行一个真实批次的 GPU 检查、独立训练第 6 组和第 14 组。仅复核已训练权重时无需执行这些训练命令。训练和短训均需 GPU 版 Paddle，训练默认 100 轮。

```bash
python src/plan/experiment_plan.py
python src/plan/check_gpu.py
python src/plan/experiment_plan.py --run 6 --epochs 100 --root rerun
python src/plan/experiment_plan.py --run 14 --epochs 100 --root rerun --imagenet-features weights/vgg11_bn_features.npz
```

其他组替换编号即可。第 5 组需要同一新目录先完成第 3、4 组。只有第 14–17 组需要 `--imagenet-features`。该文件取自 [TorchVision VGG11-BN 的 ImageNet-1K 权重](https://download.pytorch.org/models/vgg11_bn-6002323d.pth)，保留特征层 48 个张量，[转换脚本](src/convert_vgg11_bn.py)仅在重新转换时需要 PyTorch 和 Python 3.11 以上。无需再次下载。新实验中断后，加 `--resume` 从本组最后一轮恢复至累计 100 轮。完整复跑目录可用 `python src/plan/experiment_plan.py --report --root rerun` 查看，绘图环境见下文。不同版本和设备上的重新训练可能有数值波动。

图表和说明只使用本轮 B 的 18 组实验及 C 交付的正式实验日志。包内材料供组长汇总及 D 评估，尚未发布至 AI Studio 或对外提交。

## 用统一脚本生成图表

[plot_training_log.py](src/plan/plot_training_log.py) 负责全部 20 张图。单组图保留提供脚本的排版、颜色、英文标签和原始曲线，图底部的文件名标识实验组。配对图沿用脚本的双曲线样式，模型名、学习率和共同轮数从两组日志读取，并检查两组的主要设置是否配对。B 组两张对比图都使用 100 轮。报告第 4 页的前 70 轮仅用于与 C 的早停实验比较。

- 图中标记为最高验证准确率及最早达到该值的轮次。各组独立缩放坐标轴。损失和准确率直接取自全部 100 轮日志，没有平滑或截断。
- [第 6、14 组](figures/compare_b06_b14.png)固定学习率 0.001，[第 13、15 组](figures/compare_b13_b15.png)固定学习率 0.0003。两组对照均为 VGG-11-BN，比较随机初始化与 ImageNet 全网微调。
- 原日志在 `logs/bNN/` 中。`logs/bNN_*.json` 为适配绘图接口生成的合并文件。转换时只为有记录的最佳轮写入矩阵。原始日志、模型权重与数据表保持不变。
- 本次绘图使用 Python 3.12、Matplotlib 3.9.2 和 NumPy 1.26.4。建议在独立绘图环境运行，不需要 PaddlePaddle。已打包所有 PNG，查看时无需安装依赖。

在交付根目录运行下列命令可重新合并日志并绘制全部 20 张图。脚本将覆盖同名的绘图输入和 PNG，不修改原始训练记录或 Word 内嵌图片。

```bash
python src/plan/render_vgg_logs.py
```

只重画一张单组图或一张配对图时，可直接运行以下命令。

```bash
python src/plan/plot_training_log.py logs/b00_baseline.json
python src/plan/plot_training_log.py logs/b06_batch_norm.json logs/b14_imagenet_full_lr_001.json --compare --output figures/compare_b06_b14.png
```
