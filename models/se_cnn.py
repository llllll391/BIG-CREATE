"""
SE-CNN: Squeeze-and-Excitation CNN 多任务模型

架构:
  - 共享 Backbone: VGG 风格 CNN + SE 注意力机制
  - 分类头: 7 类干扰类型识别 (CrossEntropyLoss)
  - 回归头: 3 维关键参数估计 (MSELoss)
    · 干扰带宽 (bandwidth)
    · 中心频率 (center_freq)
    · 扫频速率 (sweep_rate)

参考: PDF 中描述的 SE-CNN + 双头 MTL 架构
"""

import numpy as np
import torch
import torch.nn as nn


class SELayer(nn.Module):
    """
    Squeeze-and-Excitation 注意力层

    通过全局平均池化 (Squeeze) 压缩空间信息,
    然后用两个全连接层 (Excitation) 学习通道间权重
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        # Squeeze
        y = self.squeeze(x).view(b, c)
        # Excitation
        y = self.excitation(y).view(b, c, 1, 1)
        # Scale
        return x * y


class SEConvBlock(nn.Module):
    """
    基础卷积块: Conv2d → BN → ReLU → SE
    可选: 连续两个卷积层
    """

    def __init__(self, in_ch: int, out_ch: int, se_reduction: int = 16,
                 double_conv: bool = False):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if double_conv:
            layers += [
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
        self.conv = nn.Sequential(*layers)
        self.se = SELayer(out_ch, se_reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.se(x)
        return x


class SECNN(nn.Module):
    """
    SE-CNN 多任务模型

    Parameters
    ----------
    num_classes : int
        干扰类型数量 (默认 7)
    num_regression : int
        回归参数数量 (默认 3: 带宽, 中心频率, 扫频速率)
    input_channels : int
        输入通道数 (默认 2: 频谱实部+虚部)
    base_channels : int
        基础通道数 (默认 32, 轻量化设计)
    dropout_rate : float
        Dropout 比率
    se_reduction : int
        SE 注意力压缩比
    """

    def __init__(
        self,
        num_classes: int = 7,
        num_regression: int = 3,
        input_channels: int = 2,
        base_channels: int = 32,
        dropout_rate: float = 0.5,
        se_reduction: int = 16,
        n_fft: int = 256,
        sample_rate: float = 100e6,
    ):
        super().__init__()

        # === Shared Backbone ===
        # Channel progression: 2 → 32 → 64 → 128 → 256 → 512
        ch = base_channels
        self.block1 = SEConvBlock(input_channels, ch, se_reduction)
        self.pool1 = nn.MaxPool2d(2)

        ch2 = ch * 2
        self.block2 = SEConvBlock(ch, ch2, se_reduction)
        self.pool2 = nn.MaxPool2d(2)

        ch3 = ch2 * 2
        self.block3 = SEConvBlock(ch2, ch3, se_reduction, double_conv=True)
        self.pool3 = nn.MaxPool2d(2)

        ch4 = ch3 * 2
        self.block4 = SEConvBlock(ch3, ch4, se_reduction, double_conv=True)
        self.pool4 = nn.MaxPool2d(2)

        ch5 = ch4 * 2
        self.block5 = SEConvBlock(ch4, ch5, se_reduction, double_conv=True)

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.feature_dim = ch5

        # === 分类头 (干扰类型) ===
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes),
        )

        # === 回归头 (参数估计) ===
        # 带宽 / 扫频速率: 走全局池化特征 (展布/斜率信息在池化后仍部分保留)
        self.regressor_bw_sr = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 2),
        )

        # 中心频率: 走频率轴注意力 (soft-argmax)。
        # 全局平均池化会把频率轴位置信息抹平, 导致中心频率(位置量)学不到;
        # 这里改为对频率轴做注意力加权, 直接估计"能量中心所在的频率"。
        self.freq_conv = nn.Conv2d(ch5, 1, kernel_size=1)
        self.center_affine = nn.Linear(1, 1)   # 归一化位置 -> z-score 空间的缩放平移
        self.register_buffer('freq_coords', self._build_freq_coords(n_fft, sample_rate))

        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> dict:
        """
        Forward pass

        Parameters
        ----------
        x : Tensor, shape (B, 2, F, T)
            输入频谱图

        Returns
        -------
        dict with keys:
            'class_logits': (B, num_classes)  分类 logits
            'reg_params':  (B, num_regression) 回归参数值
            'features':    (B, feature_dim)    共享特征 (可选)
        """
        # Backbone
        x = self.block1(x)
        x = self.pool1(x)

        x = self.block2(x)
        x = self.pool2(x)

        x = self.block3(x)
        x = self.pool3(x)

        x = self.block4(x)
        x = self.pool4(x)

        feat_map = self.block5(x)   # (B, C, F', T')

        # 分类头: 全局池化 (分类需要平移不变性)
        cls_feat = self.global_pool(feat_map).flatten(1)   # (B, C)
        class_logits = self.classifier(cls_feat)

        # 回归头: 中心频率走频率轴注意力, 带宽/扫频速率走全局池化特征
        # (a) 中心频率 = 频率轴注意力 soft-argmax (直接估计能量中心所在频率)
        attn = self.freq_conv(feat_map)                    # (B, 1, F', T')
        attn = attn.mean(dim=3)                            # (B, 1, F') 时间轴平均
        attn = attn.softmax(dim=2)                         # (B, 1, F')
        center_norm = (attn * self.freq_coords.view(1, 1, -1)).sum(dim=2)  # (B, 1)
        center_z = self.center_affine(center_norm)         # (B, 1) -> z-score 空间

        # (b) 带宽 + 扫频速率
        bw_sr = self.regressor_bw_sr(cls_feat)             # (B, 2)

        # 拼接顺序保持 [带宽, 中心频率, 扫频速率], 与训练代码一致
        reg_params = torch.cat([bw_sr[:, 0:1], center_z, bw_sr[:, 1:2]], dim=1)  # (B, 3)

        return {
            'class_logits': class_logits,
            'reg_params': reg_params,
            'features': cls_feat,
        }

    @staticmethod
    def _build_freq_coords(n_fft: int, sample_rate: float, n_pools: int = 4) -> torch.Tensor:
        """
        构建频率轴的物理坐标 (归一化到 [-1, 1]), 供中心频率的 soft-argmax 使用。

        STFT 输出 (onesided=False) 的频率轴按 fftfreq 顺序排列:
            [0, +fs/N, ..., +fs/2 - fs/N, -fs/2, ..., -fs/N]
        即前半段是正频率、后半段是负频率(绕回)。经过 n_pools 次 MaxPool2d(2)
        后, 每个输出频点对应原始 group=2^n_pools 个频点的平均。
        """
        fs = sample_rate
        freqs = np.empty(n_fft, dtype=np.float64)
        freqs[:n_fft // 2] = np.arange(n_fft // 2) * fs / n_fft
        freqs[n_fft // 2:] = (np.arange(n_fft // 2, n_fft) - n_fft) * fs / n_fft

        group = 2 ** n_pools
        usable = n_fft // group * group
        pooled = freqs[:usable].reshape(-1, group).mean(axis=1)
        return torch.tensor(pooled / (fs / 2), dtype=torch.float32)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def get_num_params(self) -> int:
        """返回模型参数总数"""
        return sum(p.numel() for p in self.parameters())

    def get_model_size_mb(self) -> float:
        """返回模型大小 (MB, FP32)"""
        return self.get_num_params() * 4 / (1024 * 1024)


def create_se_cnn(
    variant: str = 'small',
    num_classes: int = 7,
    num_regression: int = 3,
    input_channels: int = 2,
) -> SECNN:
    """
    创建不同规模的 SE-CNN 模型

    Variants:
        'tiny'   — base_channels=16,  约 0.8M 参数
        'small'  — base_channels=32,  约 3.0M 参数 (推荐)
        'medium' — base_channels=64,  约 12M 参数
        'large'  — base_channels=128, 约 48M 参数
    """
    configs = {
        'tiny': {'base_channels': 16},
        'small': {'base_channels': 32},
        'medium': {'base_channels': 64},
        'large': {'base_channels': 128},
    }

    if variant not in configs:
        raise ValueError(f"Unknown variant '{variant}'. "
                         f"Choose from {list(configs.keys())}")

    cfg = configs[variant]
    return SECNN(
        num_classes=num_classes,
        num_regression=num_regression,
        input_channels=input_channels,
        base_channels=cfg['base_channels'],
    )
