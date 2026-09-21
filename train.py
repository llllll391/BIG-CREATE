"""
多任务学习训练脚本

联合训练:
  - 分类任务: 识别 7 种干扰类型 (CrossEntropyLoss)
  - 回归任务: 估计干扰参数 {带宽, 中心频率, 扫频速率} (MSELoss)

Usage:
    python train.py --data_dir ../data/interference_dataset --epochs 60
"""

import os
import sys
import time
import copy
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import torchmetrics
import pickle as pkl

# TensorBoard (可选)
try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except (ImportError, ModuleNotFoundError):
    HAS_TENSORBOARD = False
    SummaryWriter = None

from dataset import InterferenceDataset, TransformSpectrogram
from models.se_cnn import SECNN, create_se_cnn


# ==================== 归一化 ====================

class RegressionNormalizer:
    """
    回归目标归一化器 — z-score 标准化 (基于训练集统计)

    为什么不用简单的 "除以 1e6":
        带宽(0~80 MHz)、中心频率(-40~40 MHz)、扫频速率(0~100 MHz/s) 量纲差异大,
        MSE 平方后回归损失高达数百, 而分类交叉熵只有 ~1.9,
        两者相差 200 倍以上 → 梯度被回归头完全霸占, 分类学不动。
        z-score 后每个目标 ~N(0,1), 初始 MSE ≈ 1, 与分类损失同量级。
    """

    def __init__(self, mean=None, std=None):
        self.mean = mean
        self.std = std

    def fit(self, targets: torch.Tensor):
        """targets: (N, 3) 物理量, 在训练集上统计"""
        self.mean = targets.mean(dim=0)
        self.std = targets.std(dim=0).clamp(min=1e-8)
        return self

    def normalize(self, targets: torch.Tensor) -> torch.Tensor:
        if self.mean is None:
            return targets
        return (targets - self.mean.to(targets.device)) / self.std.to(targets.device)

    def denormalize(self, normalized: torch.Tensor) -> torch.Tensor:
        if self.mean is None:
            return normalized
        return normalized * self.std.to(normalized.device) + self.mean.to(normalized.device)

    def state(self):
        return None if self.mean is None else (self.mean.clone(), self.std.clone())


# ==================== 多任务损失 ====================

class MultiTaskLoss(nn.Module):
    """
    多任务联合损失

    L_total = L_cls + λ_reg * L_reg

    使用动态权重平衡两个任务的梯度
    """

    def __init__(self, cls_weight: float = 1.0, reg_weight: float = 0.5,
                 cls_loss: str = 'ce', reg_loss: str = 'mse'):
        super().__init__()
        self.cls_weight = cls_weight
        self.reg_weight = reg_weight

        if cls_loss == 'ce':
            self.cls_criterion = nn.CrossEntropyLoss()
        else:
            self.cls_criterion = nn.CrossEntropyLoss()

        if reg_loss == 'mse':
            self.reg_criterion = nn.MSELoss()
        elif reg_loss == 'smooth_l1':
            self.reg_criterion = nn.SmoothL1Loss()
        else:
            self.reg_criterion = nn.MSELoss()

    def forward(self, outputs: dict, targets: dict) -> dict:
        """
        outputs: {'class_logits': (B, C), 'reg_params': (B, 3)}
        targets: {'type_label': (B,), 'reg_targets': (B, 3)}
        """
        cls_loss = self.cls_criterion(outputs['class_logits'], targets['type_label'])
        reg_loss = self.reg_criterion(outputs['reg_params'], targets['reg_targets'])
        total_loss = self.cls_weight * cls_loss + self.reg_weight * reg_loss

        return {
            'total': total_loss,
            'cls': cls_loss,
            'reg': reg_loss,
        }


# ==================== 训练一个 Epoch ====================

def train_one_epoch(
    model, dataloader, criterion, optimizer, device,
    normalizer, epoch: int, writer=None, verbose: bool = True
):
    """训练一个 epoch"""
    model.train()
    running_loss = {'total': 0.0, 'cls': 0.0, 'reg': 0.0}

    # 分类指标
    cls_acc = torchmetrics.Accuracy(task='multiclass', num_classes=7).to(device)
    cls_balanced_acc = torchmetrics.Accuracy(
        task='multiclass', num_classes=7, average='macro'
    ).to(device)

    # 回归指标 (在归一化空间计算)
    reg_mae = torchmetrics.MeanAbsoluteError().to(device)

    n_samples = 0

    loop = tqdm(dataloader, desc=f'Train Epoch {epoch}') if verbose else dataloader

    for batch in loop:
        # 解包 batch
        spec = batch['spec'].to(device)       # (B, 2, F, T)
        type_label = batch['type_label'].to(device)  # (B,)

        # 回归目标: 拼接 + 归一化
        reg_raw = torch.stack([
            batch['bandwidth'],
            batch['center_freq'],
            batch['sweep_rate']
        ], dim=1).to(device)
        reg_targets = normalizer.normalize(reg_raw)

        # Forward
        optimizer.zero_grad()
        outputs = model(spec)

        # Loss
        loss_dict = criterion(
            outputs,
            {'type_label': type_label, 'reg_targets': reg_targets}
        )

        # Backward
        loss_dict['total'].backward()
        optimizer.step()

        # 统计
        bs = spec.size(0)
        n_samples += bs
        for k in loss_dict:
            running_loss[k] += loss_dict[k].item() * bs

        _, preds = torch.max(outputs['class_logits'], 1)
        cls_acc.update(preds, type_label)
        cls_balanced_acc.update(preds, type_label)
        reg_mae.update(outputs['reg_params'], reg_targets)

        if verbose:
            loop.set_postfix(
                loss=f"{loss_dict['total'].item():.4f}",
                cls=f"{loss_dict['cls'].item():.4f}",
                reg=f"{loss_dict['reg'].item():.4f}",
            )

    # 计算 epoch 指标
    epoch_metrics = {
        'loss': running_loss['total'] / n_samples,
        'cls_loss': running_loss['cls'] / n_samples,
        'reg_loss': running_loss['reg'] / n_samples,
        'cls_acc': cls_acc.compute().item(),
        'cls_balanced_acc': cls_balanced_acc.compute().item(),
        'reg_mae': reg_mae.compute().item(),
    }
    return epoch_metrics


@torch.no_grad()
def validate_one_epoch(
    model, dataloader, criterion, device, normalizer,
    epoch: int, writer=None, verbose: bool = True
):
    """验证一个 epoch"""
    model.eval()
    running_loss = {'total': 0.0, 'cls': 0.0, 'reg': 0.0}

    cls_acc = torchmetrics.Accuracy(task='multiclass', num_classes=7).to(device)
    cls_balanced_acc = torchmetrics.Accuracy(
        task='multiclass', num_classes=7, average='macro'
    ).to(device)
    reg_mae = torchmetrics.MeanAbsoluteError().to(device)

    n_samples = 0

    loop = tqdm(dataloader, desc=f'Val   Epoch {epoch}') if verbose else dataloader

    for batch in loop:
        spec = batch['spec'].to(device)
        type_label = batch['type_label'].to(device)

        reg_raw = torch.stack([
            batch['bandwidth'], batch['center_freq'], batch['sweep_rate']
        ], dim=1).to(device)
        reg_targets = normalizer.normalize(reg_raw)

        outputs = model(spec)
        loss_dict = criterion(
            outputs,
            {'type_label': type_label, 'reg_targets': reg_targets}
        )

        bs = spec.size(0)
        n_samples += bs
        for k in loss_dict:
            running_loss[k] += loss_dict[k].item() * bs

        _, preds = torch.max(outputs['class_logits'], 1)
        cls_acc.update(preds, type_label)
        cls_balanced_acc.update(preds, type_label)
        reg_mae.update(outputs['reg_params'], reg_targets)

    epoch_metrics = {
        'loss': running_loss['total'] / n_samples,
        'cls_loss': running_loss['cls'] / n_samples,
        'reg_loss': running_loss['reg'] / n_samples,
        'cls_acc': cls_acc.compute().item(),
        'cls_balanced_acc': cls_balanced_acc.compute().item(),
        'reg_mae': reg_mae.compute().item(),
    }
    return epoch_metrics


# ==================== 主训练函数 ====================

def train(
    data_dir: str,
    result_dir: str = '../results/interference_experiment',
    model_variant: str = 'small',
    num_epochs: int = 60,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    cls_weight: float = 1.0,
    reg_weight: float = 0.5,
    num_workers: int = 0,
    val_split: float = 0.1,
    test_split: float = 0.2,
    spec_mode: str = 'log_std',
    seed: int = 42,
    verbose: bool = True,
):
    """
    主训练流程
    """
    # === 设置 ===
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # 创建结果目录
    experiment_name = (
        f'se_cnn_{model_variant}'
        f'_epochs{num_epochs}'
        f'_lr{learning_rate}'
        f'_bs{batch_size}'
    )
    act_result_path = os.path.join(result_dir, experiment_name)
    os.makedirs(act_result_path, exist_ok=True)
    os.makedirs(os.path.join(act_result_path, 'plots'), exist_ok=True)
    os.makedirs(os.path.join(act_result_path, 'models'), exist_ok=True)

    print(f'Experiment: {experiment_name}')
    print(f'Results: {act_result_path}')

    # TensorBoard
    writer = SummaryWriter(os.path.join(act_result_path, 'runs')) if HAS_TENSORBOARD else None

    # === 数据加载 ===
    print(f'\nLoading data from {data_dir}...')

    # STFT 在 CPU 上做：DataLoader 用了 pin_memory=True，只支持 CPU 张量；
    # 且放在 CPU 才能安全开启 num_workers>0（Windows 下 worker 进程不能用 CUDA）。
    transform = TransformSpectrogram(
        device=torch.device('cpu'), n_fft=256, win_length=256, hop_length=64,
        spec_mode=spec_mode,
    )

    # device 传 cpu：让 __getitem__ 返回 CPU 张量，DataLoader 的 pin_memory 才能工作。
    # 模型前向时再 .to(device) 搬到 GPU。
    full_dataset = InterferenceDataset(
        path=data_dir, transform=transform, device=torch.device('cpu')
    )

    # 划分 训练/验证/测试 集
    # 测试集全程不参与训练与调参, 只在最后评估一次 —— 否则报出的准确率含训练样本, 属于自测分
    n_total = len(full_dataset)
    n_test = int(n_total * test_split)
    n_val = int(n_total * val_split)
    n_train = n_total - n_val - n_test

    from torch.utils.data import random_split
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(seed)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    print(f'Train samples: {n_train}, Val samples: {n_val}, Test samples: {n_test}')
    print(f'Number of classes: {full_dataset.num_classes}')

    # === 模型 ===
    model = create_se_cnn(
        variant=model_variant,
        num_classes=full_dataset.num_classes,
        num_regression=3,
    )
    model = model.to(device)

    n_params = model.get_num_params()
    model_size = model.get_model_size_mb()
    print(f'\nModel: SE-CNN ({model_variant})')
    print(f'  Parameters: {n_params:,}')
    print(f'  Size (FP32): {model_size:.1f} MB')

    # 回归目标归一化: 只用训练集统计量 (z-score)，避免验证集信息泄漏
    normalizer = RegressionNormalizer()
    raw_train_targets = torch.tensor(
        [[full_dataset.bandwidths[i], full_dataset.center_freqs[i],
          full_dataset.sweep_rates[i]] for i in train_dataset.indices],
        dtype=torch.float32,
    )
    normalizer.fit(raw_train_targets)
    print('\n回归目标标准化 (训练集统计):')
    for _nm, _mu, _sd in zip(['带宽 (Hz)', '中心频率 (Hz)', '扫频速率 (Hz/s)'],
                             normalizer.mean.tolist(), normalizer.std.tolist()):
        print(f'  {_nm:<18} mean={_mu:>13.1f}   std={_sd:>13.1f}')

    # 损失函数
    criterion = MultiTaskLoss(cls_weight=cls_weight, reg_weight=reg_weight)

    # 优化器
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    # 学习率调度
    # 注意：torch>=2.2 起 verbose 参数已废弃，传了只会报 DeprecationWarning
    scheduler = lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, threshold=1e-4
    )

    # === 训练循环 ===
    print(f'\n{"="*60}')
    print(f'Starting training ({num_epochs} epochs)')
    print(f'{"="*60}')

    history = {
        'train_loss': [], 'val_loss': [],
        'train_cls_loss': [], 'val_cls_loss': [],
        'train_reg_loss': [], 'val_reg_loss': [],
        'train_cls_acc': [], 'val_cls_acc': [],
        'train_cls_balanced_acc': [], 'val_cls_balanced_acc': [],
        'train_reg_mae': [], 'val_reg_mae': [],
        'lr': [],
    }

    best_val_loss = float('inf')
    best_model_wts = copy.deepcopy(model.state_dict())
    best_epoch = 0

    since = time.time()

    for epoch in range(1, num_epochs + 1):
        # Train
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            normalizer, epoch, writer, verbose
        )

        # Validate
        val_metrics = validate_one_epoch(
            model, val_loader, criterion, device,
            normalizer, epoch, writer, verbose
        )

        # LR scheduler
        scheduler.step(val_metrics['loss'])

        # 记录
        history['train_loss'].append(train_metrics['loss'])
        history['train_cls_loss'].append(train_metrics['cls_loss'])
        history['train_reg_loss'].append(train_metrics['reg_loss'])
        history['train_cls_acc'].append(train_metrics['cls_acc'])
        history['train_cls_balanced_acc'].append(train_metrics['cls_balanced_acc'])
        history['train_reg_mae'].append(train_metrics['reg_mae'])

        history['val_loss'].append(val_metrics['loss'])
        history['val_cls_loss'].append(val_metrics['cls_loss'])
        history['val_reg_loss'].append(val_metrics['reg_loss'])
        history['val_cls_acc'].append(val_metrics['cls_acc'])
        history['val_cls_balanced_acc'].append(val_metrics['cls_balanced_acc'])
        history['val_reg_mae'].append(val_metrics['reg_mae'])
        history['lr'].append(optimizer.param_groups[0]['lr'])

        # TensorBoard
        if writer is not None:
            for k, v in train_metrics.items():
                writer.add_scalar(f'{k}/train', v, epoch)
            for k, v in val_metrics.items():
                writer.add_scalar(f'{k}/val', v, epoch)
            writer.add_scalar('lr', optimizer.param_groups[0]['lr'], epoch)

        # Print
        print(
            f'Epoch {epoch:3d}/{num_epochs} | '
            f'Train Loss: {train_metrics["loss"]:.4f} | '
            f'Val Loss: {val_metrics["loss"]:.4f} | '
            f'Cls Acc: {val_metrics["cls_acc"]:.4f} | '
            f'Reg MAE: {val_metrics["reg_mae"]:.4f}'
        )

        # Checkpoint
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            best_model_wts = copy.deepcopy(model.state_dict())
            best_epoch = epoch

    time_elapsed = time.time() - since
    print(f'\nTraining complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val loss: {best_val_loss:.4f} at epoch {best_epoch}')

    # 加载最佳模型
    model.load_state_dict(best_model_wts)

    # === 保存 ===
    # 模型
    torch.save(
        {
            'model_state_dict': best_model_wts,
            'model_config': {
                'variant': model_variant,
                'num_classes': full_dataset.num_classes,
                'num_regression': 3,
                # eval.py 必须用同一个频谱表征, 否则输入分布不符, 指标全错
                'spec_mode': spec_mode,
                'n_fft': 256,
            },
            'best_epoch': best_epoch,
            'best_val_loss': best_val_loss,
            'history': history,
            # 回归目标标准化统计量, eval.py 必须用它才能还原物理单位
            'reg_normalizer': normalizer.state(),
            # 记录划分, 保证 eval.py 在同一个测试集上评估
            'split': {
                'seed': seed,
                'val_split': val_split,
                'test_split': test_split,
                'train_indices': list(train_dataset.indices),
                'val_indices': list(val_dataset.indices),
                'test_indices': list(test_dataset.indices),
            },
        },
        os.path.join(act_result_path, 'models', 'best_model.pt')
    )

    # 训练历史
    with open(os.path.join(act_result_path, 'training_history.pkl'), 'wb') as f:
        pkl.dump(history, f)

    # 训练曲线
    from utils import plot_training_curves
    plot_training_curves(history, os.path.join(act_result_path, 'plots'))

    if writer is not None:
        writer.close()

    print(f'Results saved to {act_result_path}')
    return model, history, act_result_path


# ==================== CLI ====================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='训练干扰识别多任务模型')

    # 数据
    parser.add_argument('--data_dir', type=str, default='data/interference_dataset',
                        help='数据集目录 (相对 interference_recognition/)')
    parser.add_argument('--result_dir', type=str, default='results/interference_experiment',
                        help='结果输出目录 (相对仓库根 interference_recognition/)')

    # 模型
    parser.add_argument('--model', type=str, default='small',
                        choices=['tiny', 'small', 'medium', 'large'],
                        help='模型规模')

    # 训练
    parser.add_argument('--epochs', type=int, default=60, help='训练 epoch 数')
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    parser.add_argument('--lr', type=float, default=0.001, help='初始学习率')
    parser.add_argument('--cls_weight', type=float, default=1.0,
                        help='分类损失权重')
    parser.add_argument('--reg_weight', type=float, default=0.5,
                        help='回归损失权重')
    parser.add_argument('--val_split', type=float, default=0.1,
                        help='验证集比例')
    parser.add_argument('--test_split', type=float, default=0.2,
                        help='测试集比例 (全程不参与训练与调参)')
    parser.add_argument('--spec_mode', type=str, default='log_std',
                        choices=['raw', 'log_std'],
                        help='频谱图表征: log_std=dB幅度+相位(推荐), raw=原始实虚部')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='DataLoader 工作进程数')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--silent', action='store_true', help='关闭进度条')

    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        result_dir=args.result_dir,
        model_variant=args.model,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        cls_weight=args.cls_weight,
        reg_weight=args.reg_weight,
        val_split=args.val_split,
        test_split=args.test_split,
        spec_mode=args.spec_mode,
        num_workers=args.num_workers,
        seed=args.seed,
        verbose=not args.silent,
    )
