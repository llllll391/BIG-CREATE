# -*- coding: utf-8 -*-
"""
自包含训练脚本 (AutoDL 版) —— 读 specs.pt 直接在 GPU 上训练 + 打印最终结果。

特点:
  - 不依赖 torchmetrics / 不依赖克隆仓库 / 不需要 torchaudio
  - 只需要: torch + numpy (AutoDL 的 PyTorch 镜像自带)
  - 与项目 train_cached.py 训练流程、随机划分(seed=42)、超参完全一致

用法:
    python train_autodl.py                              # 默认: specs.pt 在同目录, small 模型 60 epoch
    python train_autodl.py --model medium --epochs 100  # 换更大模型 / 更多轮数
    python train_autodl.py --specs /root/autodl-tmp/specs.pt   # 自定义数据路径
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


# ==================== 模型定义 (与 models/se_cnn.py 完全一致) ====================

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
    def __init__(self, num_classes=7, num_regression=3, input_channels=2,
                 base_channels=32, dropout_rate=0.5, se_reduction=16,
                 n_fft=256, sample_rate=100e6):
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

        self.freq_conv = nn.Conv2d(ch5, 1, kernel_size=1)
        self.center_affine = nn.Linear(1, 1)
        self.register_buffer('freq_coords', self._build_freq_coords(n_fft, sample_rate))

        self._initialize_weights()

    def forward(self, x):
        x = self.block1(x)
        x = self.pool1(x)
        x = self.block2(x)
        x = self.pool2(x)
        x = self.block3(x)
        x = self.pool3(x)
        x = self.block4(x)
        x = self.pool4(x)
        feat_map = self.block5(x)

        cls_feat = self.global_pool(feat_map).flatten(1)
        class_logits = self.classifier(cls_feat)

        attn = self.freq_conv(feat_map)
        attn = attn.mean(dim=3)
        attn = attn.softmax(dim=2)
        center_norm = (attn * self.freq_coords.view(1, 1, -1)).sum(dim=2)
        center_z = self.center_affine(center_norm)

        bw_sr = self.regressor_bw_sr(cls_feat)
        reg_params = torch.cat([bw_sr[:, 0:1], center_z, bw_sr[:, 1:2]], dim=1)

        return {'class_logits': class_logits, 'reg_params': reg_params, 'features': cls_feat}

    @staticmethod
    def _build_freq_coords(n_fft, sample_rate, n_pools=4):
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


def create_se_cnn(variant='small', num_classes=7, num_regression=3, input_channels=2):
    configs = {'tiny': 16, 'small': 32, 'medium': 64, 'large': 128}
    if variant not in configs:
        raise ValueError('Unknown variant: ' + variant)
    return SECNN(num_classes=num_classes, num_regression=num_regression,
                 input_channels=input_channels, base_channels=configs[variant])


# ==================== 损失 + 回归归一化 (与 train.py 一致) ====================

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
    def __init__(self, cls_weight=1.0, reg_weight=0.5):
        super().__init__()
        self.cls_weight = cls_weight
        self.reg_weight = reg_weight
        self.cls_criterion = nn.CrossEntropyLoss()
        self.reg_criterion = nn.MSELoss()

    def forward(self, outputs, targets):
        cls_loss = self.cls_criterion(outputs['class_logits'], targets['type_label'])
        reg_loss = self.reg_criterion(outputs['reg_params'], targets['reg_targets'])
        total = self.cls_weight * cls_loss + self.reg_weight * reg_loss
        return {'total': total, 'cls': cls_loss, 'reg': reg_loss}


# ==================== 评估指标 (纯 numpy, 不依赖 sklearn) ====================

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
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print('Device:', device)
    if device.type != 'cuda':
        print('!!! 警告: 没有检测到 GPU, 会非常慢。请确认实例选了 GPU 并已开机。')

    # === 加载数据 ===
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

    # === 划分 (与项目一致: val 10%, test 20%, seed 42) ===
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

    # === 模型 ===
    model = create_se_cnn(variant=args.model).to(device)
    print(f'模型 {args.model}: {model.get_num_params():,} 个参数')

    normalizer = RegressionNormalizer()
    train_idx = train_ds.indices
    raw = torch.stack([bw[train_idx], cf[train_idx], sr[train_idx]], dim=1)
    normalizer.fit(raw)
    print('回归目标标准化 mean=', normalizer.mean.tolist(),
          ' std=', normalizer.std.tolist())

    criterion = MultiTaskLoss(cls_weight=1.0, reg_weight=0.5)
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
            reg_t = normalizer.normalize(torch.stack([b, c, r], dim=1).to(device))
            if train:
                optimizer.zero_grad()
            out = model(s)
            loss = criterion(out, {'type_label': y, 'reg_targets': reg_t})
            if train:
                loss['total'].backward()
                optimizer.step()
            total += y.size(0)
            cls_correct += (out['class_logits'].argmax(1) == y).sum().item()
            losses.append(loss['total'].item() * y.size(0))
        return sum(losses) / total, cls_correct / total

    # === 训练 ===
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
    all_pred, all_true, all_rp, all_rt = [], [], [], []
    with torch.no_grad():
        for s, y, b, c, r in test_loader:
            s = s.to(device)
            y = y.to(device)
            reg_t = normalizer.normalize(torch.stack([b, c, r], dim=1).to(device))
            out = model(s)
            all_pred.append(out['class_logits'].argmax(1).cpu())
            all_true.append(y.cpu())
            all_rp.append(normalizer.denormalize(out['reg_params'].cpu()))
            all_rt.append(normalizer.denormalize(reg_t.cpu()))
    pred = torch.cat(all_pred).numpy()
    true = torch.cat(all_true).numpy()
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
    pnames = ['带宽 (Hz)', '中心频率 (Hz)', '扫频速率 (Hz/s)']
    for i, pn in enumerate(pnames):
        print(f'  {pn}: MAE = {np.abs(rp[:, i] - rt[:, i]).mean():.3e}')

    out_model = f'best_model_{args.model}.pt'
    torch.save(model.state_dict(), out_model)
    print(f'模型已保存为 {out_model} (可在 JupyterLab 左侧文件栏右键下载)')


if __name__ == '__main__':
    main()
