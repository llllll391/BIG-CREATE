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
from torch.utils.data import DataLoader, TensorDataset, random_split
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


class SEConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, se_reduction=16, double_conv=False):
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

    def forward(self, x):
        x = self.conv(x)
        x = self.se(x)
        return x


class SECNN(nn.Module):
    def __init__(self, num_classes=7, input_channels=2, base_channels=32,
                 dropout_rate=0.5, se_reduction=16, n_fft=256,
                 sample_rate=100e6, n_cf_bins=32, cf_n_pools=3):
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


def create_se_cnn(variant='small', num_classes=7, input_channels=2):
    configs = {'tiny': 16, 'small': 32, 'medium': 64, 'large': 128}
    if variant not in configs:
        raise ValueError('Unknown variant: ' + variant)
    return SECNN(num_classes=num_classes, input_channels=input_channels,
                 base_channels=configs[variant])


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
    def __init__(self, cls_weight=1.0, reg_weight=0.5, cf_weight=1.0):
        super().__init__()
        self.cls_weight = cls_weight
        self.reg_weight = reg_weight
        self.cf_weight = cf_weight
        self.cls_criterion = nn.CrossEntropyLoss()
        self.reg_criterion = nn.MSELoss()
        self.cf_criterion = nn.CrossEntropyLoss()

    def forward(self, outputs, targets):
        cls_loss = self.cls_criterion(outputs['class_logits'], targets['type_label'])
        reg_loss = self.reg_criterion(outputs['reg_params'], targets['reg_targets'])
        cf_loss = self.cf_criterion(outputs['cf_logits'], targets['cf_bin'])
        total = self.cls_weight * cls_loss + self.reg_weight * reg_loss + self.cf_weight * cf_loss
        return {'total': total, 'cls': cls_loss, 'reg': reg_loss, 'cf': cf_loss}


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
    ap.add_argument('--resume', type=str, default='best_model_small.pt',
                    help='v1 权重路径, 用于迁移初始化共享层 (不存在则跳过)')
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

    n_test = int(N * 0.2)
    n_val = int(N * 0.1)
    n_train = N - n_val - n_test
    ds = TensorDataset(spec, y_type, bw, cf, sr)
    train_ds, val_ds, test_ds = random_split(
        ds, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(args.seed))
    print(f'训练 {n_train} / 验证 {n_val} / 测试 {n_test}')

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model = create_se_cnn(variant=args.model).to(device)
    print(f'模型 {args.model}: {model.get_num_params():,} 个参数')

    # 迁移初始化: 用 v1 权重加载共享层 (backbone/分类头/带宽扫频头)
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location='cpu', weights_only=True)
        missing, unexpected = model.load_state_dict(ckpt, strict=False)
        n_loaded = len(ckpt) - len(unexpected)
        print(f'迁移初始化: 从 {args.resume} 加载 {n_loaded} 个共享层, '
              f'新增随机初始化 {len(missing)} 个 (中心频率分类头)')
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

    criterion = MultiTaskLoss(cls_weight=1.0, reg_weight=0.5, cf_weight=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5,
                                               patience=10, threshold=1e-4)

    def run_epoch(loader, train=False):
        if train:
            model.train()
        else:
            model.eval()
        total = cls_correct = 0
        losses = []
        for s, y, b, c, r in loader:
            s = s.to(device)
            y = y.to(device)
            c = c.to(device)
            reg_t = normalizer.normalize(torch.stack([b, r], dim=1).to(device))
            cf_bin = cf_bin_labels(model, c)
            if train:
                optimizer.zero_grad()
            out = model(s)
            loss = criterion(out, {'type_label': y, 'reg_targets': reg_t, 'cf_bin': cf_bin})
            if train:
                loss['total'].backward()
                optimizer.step()
            total += y.size(0)
            cls_correct += (out['class_logits'].argmax(1) == y).sum().item()
            losses.append(loss['total'].item() * y.size(0))
        return sum(losses) / total, cls_correct / total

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

    # === 测试集评估 ===
    model.load_state_dict(best_state)
    model.eval()
    all_pred, all_true = [], []
    all_cf_pred, all_cf_true = [], []
    all_rp, all_rt = [], []
    with torch.no_grad():
        for s, y, b, c, r in test_loader:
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
    pred = torch.cat(all_pred).numpy()
    true = torch.cat(all_true).numpy()
    cf_pred = torch.cat(all_cf_pred).numpy()
    cf_true = torch.cat(all_cf_true).numpy()
    rp = torch.cat(all_rp).numpy()
    rt = torch.cat(all_rt).numpy()

    acc = float((pred == true).mean())
    bal = balanced_accuracy(true, pred, 7)
    cm = build_confusion_matrix(true, pred, 7)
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

    out_model = f'best_model_{args.model}_v2.pt'
    torch.save(model.state_dict(), out_model)
    print(f'模型已保存为 {out_model} (含回归归一化参数, 可在 JupyterLab 右侧下载)')


if __name__ == '__main__':
    main()
