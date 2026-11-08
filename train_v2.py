# -*- coding: utf-8 -*-
"""
自包含训练脚本 v2 (AutoDL 版) —— 中心频率"频点分类"改进版

相对 v1 的改动 (对应目标②闭环发现的"中心频率回归向均值收缩"问题):
  - 中心频率从 soft-argmax+MSE 回归 改为 频点分类(32格)+交叉熵, 消除均值收缩;
  - 中心频率分支从 pool3 后取特征 (频率轴 32 点), 定位更细;
  - 回归头只输出 [带宽, 扫频速率] 2 维, 中心频率单独走分类头;
  - 回归归一化参数 (mean/std) 直接写入模型 checkpoint, 推理不用再手动记录;
  - 支持 --resume 用 v1 权重 (best_model_small.pt) 初始化共享层, 加速收敛。

依赖: 只需要 torch + numpy (AutoDL 的 PyTorch 镜像自带)。

用法:
    python train_autodl.py                                  # 默认 small, 30 epoch
    python train_autodl.py --resume best_model_small.pt      # 用 v1 权重迁移初始化
    python train_autodl.py --model medium --epochs 50
    python train_autodl.py --specs /root/autodl-tmp/specs.pt
"""
import os
import sys
import time
import copy
import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import (DataLoader, TensorDataset, random_split,
                              WeightedRandomSampler)
from torch.optim import lr_scheduler


# ==================== 模型定义 (与 models/se_cnn_v2.py 完全一致) ====================

class SELayer(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1, 1)
        return x * y


class SpatialAttention(nn.Module):
    """空间注意力 (CBAM 里的 SAM 部分)

    与 SELayer 的区别:
      - SELayer 输出 C 维向量 -> 整条通道统一缩放 (回答"哪些通道重要")
      - 本模块输出 HxW 权重图 -> 逐像素缩放 (回答"时频图上哪块区域重要")

    接法按 CBAM 原文的顺序: 先通道注意力, 再空间注意力。
    """

    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(1)

    def forward(self, x):
        avg_out = x.mean(dim=1, keepdim=True)
        max_out, _ = x.max(dim=1, keepdim=True)
        y = torch.cat([avg_out, max_out], dim=1)
        y = self.bn(self.conv(y))
        return x * torch.sigmoid(y)


class SEConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, se_reduction=16, double_conv=False, use_sam=False):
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
        self.sam = SpatialAttention() if use_sam else None

    def forward(self, x):
        x = self.conv(x)
        x = self.se(x)
        if self.sam is not None:
            x = self.sam(x)
        return x


class SECNN(nn.Module):
    def __init__(self, num_classes=7, input_channels=2, base_channels=32,
                 dropout_rate=0.5, se_reduction=16, n_fft=256,
                 sample_rate=100e6, n_cf_bins=32, cf_n_pools=3, use_sam=False):
        super().__init__()
        ch = base_channels
        self.block1 = SEConvBlock(input_channels, ch, se_reduction, use_sam=use_sam)
        self.pool1 = nn.MaxPool2d(2)

        ch2 = ch * 2
        self.block2 = SEConvBlock(ch, ch2, se_reduction, use_sam=use_sam)
        self.pool2 = nn.MaxPool2d(2)

        ch3 = ch2 * 2
        self.block3 = SEConvBlock(ch2, ch3, se_reduction, double_conv=True, use_sam=use_sam)
        self.pool3 = nn.MaxPool2d(2)

        ch4 = ch3 * 2
        self.block4 = SEConvBlock(ch3, ch4, se_reduction, double_conv=True, use_sam=use_sam)
        self.pool4 = nn.MaxPool2d(2)

        ch5 = ch4 * 2
        self.block5 = SEConvBlock(ch4, ch5, se_reduction, double_conv=True, use_sam=use_sam)
        self.use_sam = use_sam

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.feature_dim = ch5

        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 256), nn.ReLU(inplace=True), nn.Dropout(dropout_rate),
            nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes),
        )

        self.regressor_bw_sr = nn.Sequential(
            nn.Linear(self.feature_dim, 256), nn.ReLU(inplace=True), nn.Dropout(dropout_rate),
            nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Dropout(dropout_rate),
            nn.Linear(128, 2),
        )

        # 中心频率分类头: 从 pool3 后的 32 点频率轴分支
        self.cf_conv = nn.Conv2d(ch3, 1, kernel_size=1)
        self.n_cf_bins = n_cf_bins
        self.register_buffer('freq_coords_cf',
                             self._build_freq_coords(n_fft, sample_rate, cf_n_pools))

        # 回归归一化参数, 训练时写入, 随 checkpoint 保存
        self.register_buffer('reg_mean', torch.zeros(2))
        self.register_buffer('reg_std', torch.ones(2))

        self._initialize_weights()

    def forward(self, x):
        x = self.block1(x)
        x = self.pool1(x)
        x = self.block2(x)
        x = self.pool2(x)
        x = self.block3(x)
        x = self.pool3(x)
        cf_feat = x
        x = self.block4(x)
        x = self.pool4(x)
        feat_map = self.block5(x)

        cls_feat = self.global_pool(feat_map).flatten(1)
        class_logits = self.classifier(cls_feat)

        cf_logits = self.cf_conv(cf_feat)
        cf_logits = cf_logits.mean(dim=3).squeeze(1)
        cf_prob = cf_logits.softmax(dim=1)
        center_freq = (cf_prob * self.freq_coords_cf.view(1, -1)).sum(dim=1)

        bw_sr = self.regressor_bw_sr(cls_feat)
        reg_params = torch.cat([bw_sr[:, 0:1], bw_sr[:, 1:2]], dim=1)

        return {
            'class_logits': class_logits,
            'reg_params': reg_params,
            'cf_logits': cf_logits,
            'center_freq': center_freq,
            'features': cls_feat,
        }

    def denormalize_reg(self, reg_params):
        return reg_params * self.reg_std + self.reg_mean

    @staticmethod
    def _build_freq_coords(n_fft, sample_rate, n_pools=3):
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

    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())


def create_se_cnn(variant='small', num_classes=7, input_channels=2, use_sam=False,
                  n_fft=256):
    configs = {'tiny': 16, 'small': 32, 'medium': 64, 'large': 128}
    if variant not in configs:
        raise ValueError('Unknown variant: ' + variant)
    return SECNN(num_classes=num_classes, input_channels=input_channels,
                 base_channels=configs[variant], use_sam=use_sam, n_fft=n_fft)


def count_flops(model, input_shape=(1, 2, 256, 61), device=None):
    """粗略统计一次前向的乘加次数 (MACs), 只算 Conv2d 与 Linear。

    用途: 申请书里"轻量化/端侧部署"的论述目前只有参数量, 没有计算量,
    补上这个数字 (配合 get_num_params) 才能支撑端侧可行性论证。
    注意: 未计入 BN / 池化 / 逐元素运算, 属于量级估计。
    """
    counter = {'macs': 0}
    handles = []

    def conv_hook(m, inp, out):
        oh, ow = out.shape[-2], out.shape[-1]
        k = m.kernel_size[0] * m.kernel_size[1]
        counter['macs'] += oh * ow * m.in_channels * k * m.out_channels // m.groups

    def linear_hook(m, inp, out):
        counter['macs'] += m.in_features * m.out_features

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))

    was_training = model.training
    model.eval()
    with torch.no_grad():
        dummy = torch.zeros(*input_shape, device=device)
        model(dummy)
    for h in handles:
        h.remove()
    if was_training:
        model.train()
    return counter['macs']


# ==================== 损失 + 回归归一化 ====================

class RegressionNormalizer:
    def __init__(self, mean=None, std=None):
        self.mean = mean
        self.std = std

    def fit(self, targets):
        self.mean = targets.mean(dim=0)
        self.std = targets.std(dim=0).clamp(min=1e-8)
        return self

    def normalize(self, targets):
        if self.mean is None:
            return targets
        return (targets - self.mean.to(targets.device)) / self.std.to(targets.device)

    def denormalize(self, normalized):
        if self.mean is None:
            return normalized
        return normalized * self.std.to(normalized.device) + self.mean.to(normalized.device)


class MultiTaskLoss(nn.Module):
    """多任务损失。

    multi_label=True 时分类头走 BCEWithLogits（7 个独立 sigmoid，一样本可多类为正），
    否则走原来的 CrossEntropy（单标签）。回归头可选 MSE / SmoothL1。
    """
    def __init__(self, cls_weight=1.0, reg_weight=0.5, cf_weight=1.0,
                 multi_label=False, reg_loss='mse'):
        super().__init__()
        self.cls_weight = cls_weight
        self.reg_weight = reg_weight
        self.cf_weight = cf_weight
        self.multi_label = multi_label
        self.cls_criterion = (nn.BCEWithLogitsLoss() if multi_label
                              else nn.CrossEntropyLoss())
        self.reg_criterion = (nn.SmoothL1Loss() if reg_loss == 'smoothl1'
                              else nn.MSELoss())
        self.cf_criterion = nn.CrossEntropyLoss()

    def forward(self, outputs, targets):
        if self.multi_label:
            cls_loss = self.cls_criterion(
                outputs['class_logits'], targets['multi_label'])
        else:
            cls_loss = self.cls_criterion(
                outputs['class_logits'], targets['type_label'])
        reg_loss = self.reg_criterion(outputs['reg_params'], targets['reg_targets'])
        cf_loss = self.cf_criterion(outputs['cf_logits'], targets['cf_bin'])
        total = self.cls_weight * cls_loss + self.reg_weight * reg_loss + self.cf_weight * cf_loss
        return {'total': total, 'cls': cls_loss, 'reg': reg_loss, 'cf': cf_loss}


# ==================== 多标签评估 ====================

def search_thresholds(logits, ml_true, n_classes=7, n_grid=99):
    """在验证集上为每一类扫阈值, 使该类 F1 最大 (袁雪刚 2026 的做法)。

    logits / ml_true : (N, 7) 的 logits 与 0/1 标签 (numpy)
    Returns
    -------
    thr : np.ndarray (7,)  每类的判决阈值 (作用在 sigmoid 概率上)
    """
    prob = 1.0 / (1.0 + np.exp(-logits))
    thr = np.full(n_classes, 0.5, dtype=np.float32)
    grid = np.linspace(0.01, 0.99, n_grid)
    for k in range(n_classes):
        y = ml_true[:, k]
        if y.sum() == 0 or y.sum() == len(y):
            continue                       # 全正/全负, 阈值无意义
        best_f1, best_t = -1.0, 0.5
        for t in grid:
            pred = (prob[:, k] >= t).astype(np.float32)
            tp = float(((pred == 1) & (y == 1)).sum())
            fp = float(((pred == 1) & (y == 0)).sum())
            fn = float(((pred == 0) & (y == 1)).sum())
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            if f1 > best_f1:
                best_f1, best_t = f1, t
        thr[k] = best_t
    return thr


def multilabel_f1(logits, ml_true, thr):
    """按给定每类阈值计算 macro-F1 与子集准确率。"""
    prob = 1.0 / (1.0 + np.exp(-logits))
    pred = (prob >= thr[None, :]).astype(np.float32)
    f1s = []
    for k in range(ml_true.shape[1]):
        y = ml_true[:, k]
        if y.sum() == 0:
            continue
        tp = float(((pred[:, k] == 1) & (y == 1)).sum())
        fp = float(((pred[:, k] == 1) & (y == 0)).sum())
        fn = float(((pred[:, k] == 0) & (y == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0)
    subset = float(np.mean(np.all(pred == ml_true, axis=1)))
    return (float(np.mean(f1s)) if f1s else 0.0), subset


def collect_logits(model, loader, device):
    """跑一遍 loader, 收集 (logits, multi_label, n_sources)。"""
    model.eval()
    outs, mls, nss = [], [], []
    with torch.no_grad():
        for batch in loader:
            s = batch[0].to(device)
            out = model(s)
            outs.append(out['class_logits'].cpu().numpy())
            mls.append(batch[5].numpy())
            nss.append(batch[6].numpy() if len(batch) > 6
                       else np.zeros(len(s), dtype=np.int64))
    return (np.concatenate(outs), np.concatenate(mls), np.concatenate(nss))


def cf_bin_labels(model, cf_true):
    """真实中心频率 (Hz) -> 32 个频点里最近的格子索引"""
    coords = model.freq_coords_cf  # (32,)
    diff = (coords.unsqueeze(0) - cf_true.unsqueeze(1)).abs()  # (B, 32)
    return diff.argmin(dim=1)


# ==================== 评估指标 (纯 numpy) ====================

def build_confusion_matrix(true, pred, n_classes=7):
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(true.tolist(), pred.tolist()):
        cm[t, p] += 1
    return cm


def balanced_accuracy(true, pred, n_classes=7):
    recalls = []
    for i in range(n_classes):
        m = true == i
        if m.sum() > 0:
            recalls.append((pred[m] == i).sum() / m.sum())
    return float(np.mean(recalls)) if recalls else 0.0


# ==================== 主流程 ====================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--specs', type=str, default='specs.pt', help='specs.pt 的路径')
    ap.add_argument('--model', type=str, default='small',
                    choices=['tiny', 'small', 'medium', 'large'])
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--resume', type=str, default='',
                    help='迁移初始化权重路径 (为空则从头训练)。'
                         '注意: 旧默认值 best_model_small.pt 是 v1 权重, 已归档, 不再使用。')
    ap.add_argument('--out', type=str, default='',
                    help='输出权重文件名。默认会写死成 best_model_{model}_v2.pt, '
                         '导致多次运行互相覆盖 (cascade 污染), 建议每次显式指定。')
    ap.add_argument('--eval_only', action='store_true',
                    help='只加载 --resume 权重评估测试集并打印混淆矩阵, 不训练、不保存。')
    ap.add_argument('--sam', action='store_true',
                    help='启用空间注意力 (CBAM-SAM), 与通道注意力 SE 串联, 用于消融对照。')
    ap.add_argument('--freeze_backbone', action='store_true',
                    help='冻结骨干 (block1~5 + pool1~4), 只训练分类头 / 回归头 / 中心频率头。'
                         '迁移学习的标准抗过拟合手段: 可训练参数从 5.04M 降到约 0.33M (6.5%%)。')
    ap.add_argument('--stratify', action='store_true',
                    help='额外输出按 SNR / JSR 分档的准确率。对应定级检查报告承诺: '
                         '"多种 SNR/JSR 条件下分类准确率 >= 90%%" 与 '
                         '"分析极端 SNR (<= -5 dB) 条件下的模型鲁棒性"。')
    # === 多源 / 多标签（目标③）===
    ap.add_argument('--multi_label', action='store_true',
                    help='分类头走 BCEWithLogits (7 个独立 sigmoid), 用于多源叠加样本。'
                         '此时 data["type"] 必须是"最强源"类别, 故打印的准确率即"最强源识别率"。')
    ap.add_argument('--reg_loss', choices=['mse', 'smoothl1'], default='mse',
                    help='回归头损失。默认 mse 以复现单源基线; 多源建议 smoothl1 '
                         '(扫频速率数值达 1e11, 平方误差易被异常值主导)。')
    ap.add_argument('--cls_weight', type=float, default=1.0)
    ap.add_argument('--boost_low', type=float, default=0.0,
                    help='对 SNR<-5 或 JSR<-5 的训练样本加权倍数减 1。'
                         '0=关闭(默认, 与原结果一致); 2.0=这些样本被采到的概率x3。'
                         '只影响训练采样, 测试集不动 (2026-11-08 针对极端两档 <90 个百分点)')
    ap.add_argument('--reg_weight', type=float, default=0.5)
    ap.add_argument('--cf_weight', type=float, default=1.0,
                    help='多任务损失权重。CE→BCE / MSE→SmoothL1 之后旧权重不再适用, '
                         '用这三个参数重扫。')
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print('Device:', device)
    if device.type != 'cuda':
        print('!!! 警告: 没有检测到 GPU, 会非常慢。请确认实例选了 GPU 并已开机。')

    if not os.path.exists(args.specs):
        print(f'找不到文件 {args.specs}，请确认 specs.pt 已经上传到实例。')
        sys.exit(1)

    data = torch.load(args.specs, map_location='cpu', weights_only=False)
    spec = data['spec'].float()
    y_type = data['type'].long()
    bw = data['bandwidth'].float()
    cf = data['center_freq'].float()
    sr = data['sweep_rate'].float()
    N = spec.shape[0]
    print(f'已加载 {N} 个样本, 频谱形状 {tuple(spec.shape)}')

    # 多标签: 文件里有就用; 没有就由单标签 one-hot 出来, 保证老 specs.pt 也能跑
    if 'multi_label' in data:
        ml = data['multi_label'].float()
        print(f'多标签数据: 平均 {ml.sum(1).mean():.2f} 个干扰源/样本')
    else:
        ml = nn.functional.one_hot(y_type, num_classes=7).float()
        print('单标签数据: multi_label 由类别 one-hot 得到')
    n_src = (data['n_sources'].long() if 'n_sources' in data
             else torch.ones(N, dtype=torch.long))

    n_test = int(N * 0.2)
    n_val = int(N * 0.1)
    n_train = N - n_val - n_test
    ds = TensorDataset(spec, y_type, bw, cf, sr, ml, n_src)
    train_ds, val_ds, test_ds = random_split(
        ds, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(args.seed))
    print(f'训练 {n_train} / 验证 {n_val} / 测试 {n_test}')

    # 低信噪比/低干信比样本加权 (2026-11-08): 极端两档长期卡在 90% 以下。
    # 注意这两档样本并不稀缺 (SNR 在 [-10,30] 上均匀, 最低档占 1/8),
    # 所以逆频率加权无效 —— 问题在"难度"不在"数量"。
    # 这里直接给 SNR<-5 或 JSR<-5 的样本加权, 属代价敏感训练。
    # 只改训练采样, 测试集与划分完全不动, 因此指标仍与历史结果可比。
    if args.boost_low > 0:
        tr_idx = torch.tensor(train_ds.indices)
        snr_tr = data['snr'].float()[tr_idx]
        jsr_tr = data['jsr'].float()[tr_idx]
        low = (snr_tr < -5) | (jsr_tr < -5)
        w = torch.ones(len(tr_idx))
        w[low] = 1.0 + args.boost_low
        sampler = WeightedRandomSampler(w, num_samples=len(tr_idx), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler)
        got = low.float().mean().item()
        want = (w / w.sum()).mul(low.float()).sum().item()
        print(f'低档加权: 权重={1.0 + args.boost_low:.1f}x, '
              f'低档样本占训练集 {got:.1%} -> 采样后 {want:.1%}')
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    # n_fft 从数据频率轴长度推断 (2026-11-08: 支持 256/512 两种 STFT 窗长)
    n_fft_in = int(spec.shape[2])
    model = create_se_cnn(variant=args.model, use_sam=args.sam, n_fft=n_fft_in).to(device)
    n_params = model.get_num_params()
    n_macs = count_flops(model, device=device,
                         input_shape=(1, spec.shape[1], spec.shape[2], spec.shape[3]))
    print(f'模型 {args.model}: {n_params:,} 个参数, '
          f'{n_macs / 1e6:.1f} MMACs ({n_macs / 1e9:.2f} GMACs)'
          f'{" [+ 空间注意力 SAM]" if args.sam else ""}'
          f' | STFT n_fft={n_fft_in}')

    # 冻结骨干 (抗过拟合): 只保留三个任务头可训练
    if args.freeze_backbone:
        head_prefixes = ('classifier', 'regressor_bw_sr', 'cf_conv')
        for name, p in model.named_parameters():
            if not name.startswith(head_prefixes):
                p.requires_grad = False
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f'已冻结骨干: 可训练参数 {n_trainable:,} / {n_params:,} '
              f'({n_trainable / n_params:.1%})')

    # 迁移初始化: 用 --resume 权重加载共享层 (backbone/分类头/带宽扫频头)
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location='cpu', weights_only=True)
        # 形状不匹配的层先剔除 (例如换 n_fft 后 freq_coords_cf 长度变化),
        # 否则 strict=False 也会因为 size mismatch 直接抛错。
        own = model.state_dict()
        dropped = [k for k, v in ckpt.items()
                   if k in own and own[k].shape != v.shape]
        if dropped:
            ckpt = {k: v for k, v in ckpt.items() if k not in dropped}
        missing, unexpected = model.load_state_dict(ckpt, strict=False)
        n_loaded = len(ckpt) - len(unexpected)
        print(f'迁移初始化: 从 {args.resume} 加载 {n_loaded} 个共享层, '
              f'新增随机初始化 {len(missing)} 个 (中心频率分类头)')
        if dropped:
            print(f'  跳过形状不匹配的层 {len(dropped)} 个 (STFT 窗长变更): {dropped}')
    else:
        print('未找到 resume 权重, 从头训练')

    # 回归归一化只针对 [带宽, 扫频速率] 2 维 (中心频率走分类, 不需要归一化)
    normalizer = RegressionNormalizer()
    train_idx = train_ds.indices
    raw = torch.stack([bw[train_idx], sr[train_idx]], dim=1)
    normalizer.fit(raw)
    model.reg_mean.copy_(normalizer.mean)
    model.reg_std.copy_(normalizer.std)
    print('回归归一化 mean=', normalizer.mean.tolist(), ' std=', normalizer.std.tolist())

    criterion = MultiTaskLoss(cls_weight=args.cls_weight, reg_weight=args.reg_weight,
                              cf_weight=args.cf_weight, multi_label=args.multi_label,
                              reg_loss=args.reg_loss)
    print(f'损失: cls={args.cls_weight} reg={args.reg_weight} cf={args.cf_weight} '
          f'| 分类={"BCE(多标签)" if args.multi_label else "CE(单标签)"} '
          f'| 回归={"SmoothL1" if args.reg_loss == "smoothl1" else "MSE"}')
    # 只把 requires_grad=True 的参数交给优化器 (配合 --freeze_backbone)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5,
                                               patience=10, threshold=1e-4)

    def run_epoch(loader, train=False):
        if train:
            model.train()
        else:
            model.eval()
        total = cls_correct = 0
        losses = []
        for s, y, b, c, r, m, ns in loader:
            s = s.to(device)
            y = y.to(device)
            c = c.to(device)
            m = m.to(device)
            reg_t = normalizer.normalize(torch.stack([b, r], dim=1).to(device))
            cf_bin = cf_bin_labels(model, c)
            if train:
                optimizer.zero_grad()
            out = model(s)
            loss = criterion(out, {'type_label': y, 'reg_targets': reg_t,
                                   'cf_bin': cf_bin, 'multi_label': m})
            if train:
                loss['total'].backward()
                optimizer.step()
            total += y.size(0)
            # 多标签模式下 y = 最强源类别, 所以这个准确率就是"最强源识别率"
            cls_correct += (out['class_logits'].argmax(1) == y).sum().item()
            losses.append(loss['total'].item() * y.size(0))
        return sum(losses) / total, cls_correct / total

    if args.eval_only:
        # 不训练, 直接用 --resume 加载进来的权重评估测试集
        print('=== eval_only 模式: 跳过训练, 直接用当前权重评估 ===')
        if not args.resume:
            print('!!! 警告: eval_only 但未指定 --resume, 现在评估的是随机初始化权重')
    else:
        best_val = float('inf')
        best_state = None
        t0 = time.time()
        for epoch in range(1, args.epochs + 1):
            tr_loss, tr_acc = run_epoch(train_loader, train=True)
            va_loss, va_acc = run_epoch(val_loader, train=False)
            scheduler.step(va_loss)
            if va_loss < best_val:
                best_val = va_loss
                best_state = copy.deepcopy(model.state_dict())
            if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
                print(f'Epoch {epoch:3d}/{args.epochs} | train_loss {tr_loss:.4f} '
                      f'acc {tr_acc:.4f} | val_loss {va_loss:.4f} acc {va_acc:.4f} '
                      f'| {time.time()-t0:.0f}s')
        print(f'训练完成, 总耗时 {time.time()-t0:.0f}s, 最佳验证 loss {best_val:.4f}')
        model.load_state_dict(best_state)

    # === 测试集评估 ===
    model.eval()
    all_pred, all_true = [], []
    all_cf_pred, all_cf_true = [], []
    all_rp, all_rt = [], []
    all_ml, all_ns, all_logits = [], [], []
    with torch.no_grad():
        for s, y, b, c, r, m, ns in test_loader:
            s = s.to(device)
            y = y.to(device)
            c = c.to(device)
            reg_t = normalizer.normalize(torch.stack([b, r], dim=1).to(device))
            out = model(s)
            all_pred.append(out['class_logits'].argmax(1).cpu())
            all_true.append(y.cpu())
            all_cf_pred.append(out['center_freq'].cpu())
            all_cf_true.append(c.cpu())
            all_rp.append(normalizer.denormalize(out['reg_params'].cpu()))
            all_rt.append(normalizer.denormalize(reg_t.cpu()))
            all_ml.append(m.cpu())
            all_ns.append(ns.cpu())
            all_logits.append(out['class_logits'].cpu())
    pred = torch.cat(all_pred).numpy()
    true = torch.cat(all_true).numpy()
    ml_true = torch.cat(all_ml).numpy()
    ns_true = torch.cat(all_ns).numpy()
    logits_te = torch.cat(all_logits).numpy()
    cf_pred = torch.cat(all_cf_pred).numpy()
    cf_true = torch.cat(all_cf_true).numpy()
    rp = torch.cat(all_rp).numpy()
    rt = torch.cat(all_rt).numpy()

    acc = float((pred == true).mean())
    bal = balanced_accuracy(true, pred, 7)
    cm = build_confusion_matrix(true, pred, 7)

    # === 主指标: 最强源识别率, 按源数分档 (方案 §1.3 硬规矩 1: 不许只报单源) ===
    print('=== 最强源识别率 按源数分档 (主指标) ===')
    for k in sorted(set(ns_true.tolist())):
        sel = ns_true == k
        if sel.sum() == 0:
            continue
        a = float((pred[sel] == true[sel]).mean())
        print(f'  {k} 源: {a:.4f}   (n={int(sel.sum())})')

    # === 辅助指标: 多标签 macro-F1 (阈值在验证集上按每类 F1 最大搜索) ===
    if args.multi_label:
        v_logits, v_ml, _ = collect_logits(model, val_loader, device)
        thr = search_thresholds(v_logits, v_ml)
        f1_te, sub_te = multilabel_f1(logits_te, ml_true, thr)
        f1_va, _ = multilabel_f1(v_logits, v_ml, thr)
        print('=== 多标签辅助指标 ===')
        print(f'  每类阈值      {np.round(thr, 2).tolist()}')
        print(f'  测试 macro-F1 {f1_te:.4f} | 子集准确率 {sub_te:.4f}'
              f'   (验证 macro-F1 {f1_va:.4f})')

    names = ['多音', '窄带', '宽带', '扫频', '梳状', '直接转发', '调制转发']
    print(f'=== 测试集分类: 总体准确率 {acc:.4f}, 平衡准确率 {bal:.4f} ===')
    print('混淆矩阵 (行=真实, 列=预测):')
    print('        ' + ''.join(f'{n:>7}' for n in names))
    for i in range(7):
        print(f'{names[i]:>4}: ' + ''.join(f'{v:>7}' for v in cm[i]))
    print('各类别准确率:')
    for i in range(7):
        m = true == i
        print(f'  {names[i]}: {(pred[m]==i).sum()/m.sum():.4f}')
    print('=== 测试集回归 (物理单位) ===')
    print(f'  中心频率 MAE = {np.abs(cf_pred - cf_true).mean()/1e6:.3f} MHz')
    pnames = ['带宽 (Hz)', '扫频速率 (Hz/s)']
    for i, pn in enumerate(pnames):
        print(f'  {pn}: MAE = {np.abs(rp[:, i] - rt[:, i]).mean():.3e}')

    if args.stratify:
        # 按 SNR / JSR 分档 —— 对应定级报告"多种 SNR/JSR 条件下准确率 >= 90%"
        # 及"极端 SNR (<= -5 dB) 鲁棒性"两项承诺
        snr_t = data['snr'].float()[torch.tensor(test_ds.indices)].numpy()
        jsr_t = data['jsr'].float()[torch.tensor(test_ds.indices)].numpy()
        hit = (pred == true)

        def strat_report(title, values, edges, threshold=0.90):
            print(f'=== 按 {title} 分档 (阈值 {threshold:.0%}) ===')
            print(f'{"档位(dB)":<16}{"样本数":>8}{"准确率":>10}{"达标":>8}')
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = (values >= lo) & (values < hi)
                n = int(m.sum())
                if n == 0:
                    continue
                a = float(hit[m].mean())
                print(f'{f"[{lo:g}, {hi:g})":<16}{n:>8}{a:>10.4f}'
                      f'{("是" if a >= threshold else "否"):>8}')

        strat_report('SNR', snr_t, [-10, -5, 0, 5, 10, 15, 20, 25, 31])
        strat_report('JSR', jsr_t, [-10, -5, 0, 5, 10, 15, 21])

        low = snr_t <= -5
        if low.sum() > 0:
            print(f'=== 极端低 SNR (<= -5 dB) ===')
            print(f'{"样本数":<16}{int(low.sum()):>8}'
                  f'{float(hit[low].mean()):>10.4f}')
            for i in range(7):
                m = low & (true == i)
                if m.sum() > 0:
                    print(f'  {names[i]}: {float(hit[m].mean()):.4f} '
                          f'(n={int(m.sum())})')

    if not args.eval_only:
        out_model = args.out if args.out else f'best_model_{args.model}_v2.pt'
        torch.save(model.state_dict(), out_model)
        print(f'模型已保存为 {out_model} (含回归归一化参数, 可在 JupyterLab 右侧下载)')
        if not args.out:
            print('!!! 警告: 未指定 --out, 写到了默认文件名, 下次运行会被覆盖 '
                  '(这正是之前三 seed 互相污染的原因)。')


if __name__ == '__main__':
    main()
