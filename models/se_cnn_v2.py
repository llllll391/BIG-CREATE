"""
SE-CNN v2 — 中心频率"频点分类"改进版

为什么改 (对应目标②闭环发现的瓶颈):
  目标① v1 模型回归中心频率时用 soft-argmax + MSE, 存在两个问题:
    1. MSE 回归天然"向均值收缩": 离通信中心越远的干扰, 预测越往 0 偏,
       20/25/30MHz 的干扰被预测成 10/10.5/12.9MHz, 导致陷波位置偏、抑制量打折。
    2. 频率轴经过 4 次 MaxPool 只剩 16 点, 定位分辨率粗 (每格 6.25MHz)。

本版改法:
  - 中心频率从"连续回归"改为"频点分类": 把频谱频率轴分成 32 个频段,
    用交叉熵让模型"指出干扰落在哪个格子"。分类目标没有"均值收缩"问题,
    且格子越细定位越准。
  - 中心频率分支改从 pool3 之后取特征 (频率轴 32 点), 而不是全局池化后,
    保留更细的频率位置信息。
  - 推理时用 softmax 加权求和 (soft-argmax) 在 32 个格子间插值, 得到连续 Hz。

与 v1 的差异 (state_dict 不兼容, 需重训; 但 backbone/分类头/带宽扫频头同构,
可用 v1 权重初始化做迁移学习, 只新学中心频率分类头):
  - 去掉 freq_conv(ch5->1) + center_affine(Linear(1,1))
  - 新增 cf_conv(ch3->1, 作用于 pool3 后) 输出 32 个频点 logits
  - 回归头 reg_params 从 3 维 [带宽,中心频率,扫频速率] 变为 2 维 [带宽,扫频速率]
  - 新增 reg_mean/reg_std buffer, 把回归归一化参数直接存进 checkpoint,
    推理时无需再手动记录 mean/std
"""
import numpy as np
import torch
import torch.nn as nn

from models.se_cnn import SELayer, SEConvBlock


class SECNN(nn.Module):
    """SE-CNN v2 多任务模型 (中心频率频点分类版)"""

    def __init__(
        self,
        num_classes: int = 7,
        input_channels: int = 2,
        base_channels: int = 32,
        dropout_rate: float = 0.5,
        se_reduction: int = 16,
        n_fft: int = 256,
        sample_rate: float = 100e6,
        n_cf_bins: int = 32,
        cf_n_pools: int = 3,
    ):
        super().__init__()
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

        # === 分类头 (干扰类型) — 与 v1 相同 ===
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 256), nn.ReLU(inplace=True), nn.Dropout(dropout_rate),
            nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes),
        )

        # === 回归头 (带宽 + 扫频速率) — 与 v1 相同, 但只输出 2 维 ===
        self.regressor_bw_sr = nn.Sequential(
            nn.Linear(self.feature_dim, 256), nn.ReLU(inplace=True), nn.Dropout(dropout_rate),
            nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Dropout(dropout_rate),
            nn.Linear(128, 2),
        )

        # === 中心频率分类头 (新): 从 pool3 后的 32 点频率轴分支 ===
        self.cf_conv = nn.Conv2d(ch3, 1, kernel_size=1)
        self.n_cf_bins = n_cf_bins
        self.register_buffer(
            'freq_coords_cf', self._build_freq_coords(n_fft, sample_rate, cf_n_pools)
        )

        # 回归归一化参数 (带宽/扫频速率), 训练时写入, 随 checkpoint 一起保存
        self.register_buffer('reg_mean', torch.zeros(2))
        self.register_buffer('reg_std', torch.ones(2))

        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> dict:
        x = self.block1(x)
        x = self.pool1(x)

        x = self.block2(x)
        x = self.pool2(x)

        x = self.block3(x)
        x = self.pool3(x)
        cf_feat = x                                   # (B, ch3, 32, T') 中心频率分支

        x = self.block4(x)
        x = self.pool4(x)

        feat_map = self.block5(x)                     # (B, ch5, 16, T')

        # 分类头
        cls_feat = self.global_pool(feat_map).flatten(1)
        class_logits = self.classifier(cls_feat)

        # 中心频率分类头: 1x1 conv -> 时间平均 -> 32 个频点 logits
        cf_logits = self.cf_conv(cf_feat)             # (B, 1, 32, T')
        cf_logits = cf_logits.mean(dim=3).squeeze(1)  # (B, 32)
        cf_prob = cf_logits.softmax(dim=1)            # (B, 32)
        # soft-argmax: 在 32 个格子间加权求和, 得到连续物理频率 (Hz)
        center_freq = (cf_prob * self.freq_coords_cf.view(1, -1)).sum(dim=1)  # (B,)

        # 带宽 + 扫频速率回归头
        bw_sr = self.regressor_bw_sr(cls_feat)        # (B, 2)
        reg_params = torch.cat([bw_sr[:, 0:1], bw_sr[:, 1:2]], dim=1)  # (B, 2) [带宽, 扫频速率]

        return {
            'class_logits': class_logits,   # (B, 7)
            'reg_params': reg_params,       # (B, 2) 归一化空间的 [带宽, 扫频速率]
            'cf_logits': cf_logits,         # (B, 32) 中心频率频点分类 logits
            'center_freq': center_freq,     # (B,) 物理 Hz (soft-argmax)
            'features': cls_feat,
        }

    def denormalize_reg(self, reg_params: torch.Tensor) -> torch.Tensor:
        """把归一化的 [带宽, 扫频速率] 还原到物理单位 (Hz, Hz/s)"""
        return reg_params * self.reg_std + self.reg_mean

    @staticmethod
    def _build_freq_coords(n_fft: int, sample_rate: float, n_pools: int = 3) -> torch.Tensor:
        """构建中心频率分支的频率轴物理坐标 (Hz)。

        STFT 频率轴 (onesided=False) 按 fftfreq 顺序排列:
          [0, +fs/N, ..., +fs/2-fs/N, -fs/2, ..., -fs/N]
        经 n_pools 次 MaxPool2d(2) 后, 每个输出频点对应 group=2^n_pools 个原始频点的平均。
        返回 (n_fft // group,) 个物理频率值 (Hz)。
        """
        fs = sample_rate
        freqs = np.empty(n_fft, dtype=np.float64)
        freqs[:n_fft // 2] = np.arange(n_fft // 2) * fs / n_fft
        freqs[n_fft // 2:] = (np.arange(n_fft // 2, n_fft) - n_fft) * fs / n_fft

        group = 2 ** n_pools
        usable = n_fft // group * group
        pooled = freqs[:usable].reshape(-1, group).mean(axis=1)
        return torch.tensor(pooled, dtype=torch.float32)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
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
        return sum(p.numel() for p in self.parameters())


def create_se_cnn(
    variant: str = 'small',
    num_classes: int = 7,
    input_channels: int = 2,
    n_fft: int = 256,
) -> SECNN:
    configs = {
        'tiny': {'base_channels': 16},
        'small': {'base_channels': 32},
        'medium': {'base_channels': 64},
        'large': {'base_channels': 128},
    }
    if variant not in configs:
        raise ValueError(f"Unknown variant '{variant}'. Choose from {list(configs.keys())}")
    cfg = configs[variant]
    return SECNN(
        num_classes=num_classes,
        input_channels=input_channels,
        base_channels=cfg['base_channels'],
        n_fft=n_fft,
    )
