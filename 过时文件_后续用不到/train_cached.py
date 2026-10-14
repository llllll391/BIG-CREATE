"""
在预计算的频谱图上快速训练 + 评估 (几分钟跑完, 替代逐样本现算 STFT 的慢路径)。

Usage:
    python train_cached.py --epochs 30 --model small
"""
import os
import sys
import time
import argparse
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.metrics import confusion_matrix, accuracy_score, balanced_accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.se_cnn import create_se_cnn
from train import MultiTaskLoss, RegressionNormalizer
from utils import JAMMING_NAMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--specs', type=str, default='data/interference_dataset/specs.pt')
    ap.add_argument('--model', type=str, default='small')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--val_split', type=float, default=0.1)
    ap.add_argument('--test_split', type=float, default=0.2)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # === 加载预计算频谱图 ===
    data = torch.load(args.specs, map_location='cpu', weights_only=False)
    spec = data['spec'].float()                     # (N,2,F,T)
    y_type = data['type'].long()
    bw = data['bandwidth'].float()
    cf = data['center_freq'].float()
    sr = data['sweep_rate'].float()
    N = spec.shape[0]
    print(f'Loaded {N} samples, spec shape {tuple(spec.shape)}')

    # === 划分 (与 train.py 相同 seed/split) ===
    n_test = int(N * args.test_split)
    n_val = int(N * args.val_split)
    n_train = N - n_val - n_test
    ds = TensorDataset(spec, y_type, bw, cf, sr)
    train_ds, val_ds, test_ds = random_split(
        ds, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(args.seed))
    print(f'Train {n_train} / Val {n_val} / Test {n_test}')

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    # === 模型 + 归一化 + 损失 ===
    model = create_se_cnn(variant=args.model, num_classes=7, num_regression=3).to(device)
    print(f'Model: {args.model}, {model.get_num_params():,} params')

    normalizer = RegressionNormalizer()
    train_idx = train_ds.indices
    raw = torch.stack([bw[train_idx], cf[train_idx], sr[train_idx]], dim=1)
    normalizer.fit(raw)
    print('回归目标标准化: mean=', normalizer.mean.tolist(),
          ' std=', normalizer.std.tolist())

    criterion = MultiTaskLoss(cls_weight=1.0, reg_weight=0.5)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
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
            s = s.to(device); y = y.to(device)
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
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f'Epoch {epoch:3d}/{args.epochs} | train_loss {tr_loss:.4f} '
                  f'acc {tr_acc:.4f} | val_loss {va_loss:.4f} acc {va_acc:.4f} '
                  f'| {time.time()-t0:.0f}s')
    print(f'\n训练完成, 总耗时 {time.time()-t0:.0f}s, best val loss {best_val:.4f}')

    # === 测试集评估 ===
    model.load_state_dict(best_state)
    model.eval()
    all_pred, all_true = [], []
    all_rp, all_rt = [], []
    with torch.no_grad():
        for s, y, b, c, r in test_loader:
            s = s.to(device); y = y.to(device)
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

    acc = accuracy_score(true, pred)
    bal = balanced_accuracy_score(true, pred)
    cm = confusion_matrix(true, pred, labels=range(7))
    print(f'\n=== 测试集分类 (Acc {acc:.4f}, Balanced {bal:.4f}) ===')
    print('混淆矩阵 (行=真实, 列=预测):')
    names = ['多音', '窄带', '宽带', '扫频', '梳状', '直接转发', '调制转发']
    print('        ' + ''.join(f'{n:>6}' for n in names))
    for i in range(7):
        print(f'{names[i]:>4}: ' + ''.join(f'{v:>6}' for v in cm[i]))
    print('\n各类别准确率:')
    for i in range(7):
        m = true == i
        print(f'  {names[i]}: {(pred[m]==i).sum()/m.sum():.4f}')

    print('\n=== 测试集回归 (物理单位, 反归一化后) ===')
    pnames = ['带宽 (Hz)', '中心频率 (Hz)', '扫频速率 (Hz/s)']
    for i, pn in enumerate(pnames):
        mae = np.abs(rp[:, i] - rt[:, i]).mean()
        print(f'  {pn}: MAE = {mae:.3e}')


if __name__ == '__main__':
    main()
