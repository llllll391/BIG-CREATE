# 空中集群网络复杂干扰智能识别

北京林业大学 大学生创新创业训练项目（指导教师：范新）
成员：刘鹏晖（队长）、廖勇哲、张家腾

七类干扰的**分类 + 参数回归**多任务模型：输入 IQ 基带复信号，输出干扰类型与三个关键参数。

---

## 1. 快速开始

```bash
# 0) 环境：conda 环境 drone-detect，Python 3.9.23
#    torch 2.3.1+cu121 / torchaudio 2.3.1+cu121 / torchmetrics 1.2.0
pip install -r requirements.txt

# 1) 生成数据集（10500 条，约 379 MB，不入库）
python -m data_generation.dataset_builder --output_dir data/interference_dataset

# 2) 先看一眼数据长什么样（可选，产出 demo_output/ 下的示例频谱图）
python generate_demo.py

# 3) 训练（结果落在 results/interference_experiment/<实验名>/）
python train.py --data_dir data/interference_dataset \
                --model small --epochs 60 --batch_size 64 \
                --spec_mode log_std --num_workers 2

# 4) 在独立测试集（2100 条，划分索引存在 checkpoint 里）上评估
#    <实验名> 由 model/epochs/bs 等拼成，训练开始时终端会打印
python eval.py --data_dir data/interference_dataset \
               --model_path results/interference_experiment/<实验名>/models/best_model.pt
```

所有命令都在**仓库根目录**下执行。

## 2. 目录结构

```
.
├── data_generation/
│   ├── interference_generator.py   7 类干扰信号的 IQ 生成（多音/窄带/宽带/线性扫频/梳状谱/直接转发/调制转发）
│   └── dataset_builder.py          批量生成 10500 条并落盘
├── models/
│   └── se_cnn.py                   SE 注意力 CNN 主干 + 分类头 + 回归头
├── dataset.py                      IQ → STFT 时频图（raw / log_std 两种表示）
├── train.py                        多任务训练（CE + 0.5×MSE），70/10/20 划分
├── eval.py                         独立测试集评估：混淆矩阵、分类报告、回归 MAE
├── utils.py                        可视化与指标（已配中文字体）
├── generate_demo.py                生成示例频谱图
└── 协作规范.md / 代码说明.md / 下一步作战计划_20260920.md   给人和 AI 共同看的上下文
```

> 每个文件具体做什么、显存实测表、已知坑，见 `代码说明.md`。

## 3. 任务定义

| 输出 | 维度 | 说明 |
|---|---|---|
| `cls` | `(B, 7)` | 未归一化 logits。类别顺序：`0 多音 / 1 窄带 / 2 宽带 / 3 线性扫频 / 4 梳状谱 / 5 直接转发 / 6 调制转发` |
| `reg` | `(B, 3)` | `[带宽 Hz, 中心频率 Hz, 扫频速率 Hz/s]`，**z-score 归一化值**，使用前须 denormalize |

信号参数：采样率 100 MHz，每条 4096 点（40.96 µs），STFT `n_fft=256 / hop=64` → 时频图 `(2, 256, 61)`。
信噪比 SNR −10~30 dB，干信比 JSR −10~20 dB。

## 4. 当前基线（Tiny 1.38M，20 epochs，独立测试集 2100 条）

| 指标 | 值 |
|---|---|
| Accuracy | 0.7319 |
| Balanced Accuracy | 0.7370 |
| 带宽 MAE | 5.15 MHz（MAE/σ = 0.30，已学到） |
| 中心频率 MAE | 14.68 MHz（MAE/σ = 0.81，**未学到**） |

**两个待解决的设计缺陷**（详见 `下一步作战计划_20260920.md`）：

1. 类型 5「直接转发」识别率仅 0.0556，与类型 6 严重混淆 —— 生成器中 type6 的调制实现没改变频谱形状。
2. 中心频率回归退化成猜均值 —— 主干末尾 `AdaptiveAvgPool2d(1)` 抹掉了频率轴位置信息。

## 5. 协作

三人分工、文件所有权、接口契约、commit 规范见 **`协作规范.md`**。开工前请先读它。
