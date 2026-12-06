# 垃圾短信识别

《深度学习实践》基础题 2。识别英文短信中的正常消息（ham）和垃圾消息（spam），比较 TF-IDF + 逻辑回归、普通 TextCNN 和类别加权 TextCNN。

## 复现训练

使用 Python 3.9。实测容器为单卡 NVIDIA A100-SXM4-80GB，PyTorch 2.5.1+cu121。已有相符环境可以直接运行训练。如果使用独立环境，先安装依赖。

```sh
python -m pip install -r requirements.txt
python train.py --device auto --data data/sms.zip --out run
```

`--device auto` 自动选择 CUDA 或 CPU，可用 `--device cuda` 显式要求 GPU。脚本会下载并校验 UCI 原始数据包，也接受通过 `--data` 指定的同一数据包。

```sh
python predict.py --checkpoint run/textcnn.pt "Are we still meeting at the library at 6?"
python predict.py --checkpoint run/textcnn.pt "Claim your free cash prize now! Reply WIN to collect your reward."
```

输出 `spam_score` 为模型的 softmax 分数，默认分类阈值为 0.5。`run/` 中生成 TextCNN 权重、逻辑回归模型、逐轮指标和误判样本。`results/metrics.json` 记录报告使用的实际实验结果。

## 实验设计

- 按 Unicode 规范化、小写化与合并空白后的文本去重。分层切分为训练集 4,127 条，验证集 516 条，测试集 516 条。
- 只用训练集拟合 TF-IDF 和构建 TextCNN 词表。验证集决定逻辑回归配置、TextCNN 的早停轮次和类别加权方案。所有选择固定后再评估测试集。
- TextCNN 使用 2、3、4 窗口的一维卷积和全局最大池化。类别加权对照使用训练集类别频率的倒数作为相对权重，并重复三个训练种子。
- 在相同测试集上，逻辑回归的垃圾类 F1 为 95.16%，普通 TextCNN（种子 42）为 92.68%，加权 TextCNN（种子 42）为 92.19%。

## 数据和模型参考

- Almeida, T. & Hidalgo, J. (2011). [SMS Spam Collection](https://doi.org/10.24432/C5CC84). UCI Machine Learning Repository，CC BY 4.0。
- Kim, Y. (2014). [Convolutional Neural Networks for Sentence Classification](https://aclanthology.org/D14-1181/). TextCNN 结构参考。预处理、模型、训练和评估由本项目使用 PyTorch 与 scikit-learn API 实现。
