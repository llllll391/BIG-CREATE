"""
模型评估脚本

评估内容:
  1. 分类性能: 混淆矩阵、各类别准确率
  2. 回归性能: 各参数的 MAE / RMSE
  3. 按 SNR / JSR 条件的性能分析
  4. 可视化输出

Usage:
    python eval.py --model_path results/.../models/best_model.pt --data_dir ../data/interference_dataset
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    confusion_matrix, accuracy_score, balanced_accuracy_score,
    classification_report, mean_absolute_error, mean_squared_error
)
import torchmetrics
from tqdm import tqdm
import pickle as pkl

from dataset import InterferenceDataset, TransformSpectrogram
from models.se_cnn import create_se_cnn
from train import RegressionNormalizer
from utils import (
    JAMMING_NAMES, plot_confusion_matrix,
    plot_power_spectrum, plot_iq_waveform
)


@torch.no_grad()
def evaluate_model(
    model, dataloader, device, normalizer
) -> dict:
    """
    全面评估模型

    Returns
    -------
    dict with:
        predictions: 预测类型
        targets: 真实类型
        reg_predictions: 回归预测值 (物理单位)
        reg_targets: 回归真实值
        snrs, jsrs: 条件信息
        sample_ids: 样本 ID
    """
    model.eval()

    all_preds = []
    all_targets = []
    all_reg_preds = []
    all_reg_targets = []
    all_snrs = []
    all_jsrs = []
    all_ids = []

    for batch in tqdm(dataloader, desc='Evaluating'):
        spec = batch['spec'].to(device)
        type_label = batch['type_label'].to(device)

        reg_raw = torch.stack([
            batch['bandwidth'], batch['center_freq'], batch['sweep_rate']
        ], dim=1).to(device)

        outputs = model(spec)

        # 分类
        _, preds = torch.max(outputs['class_logits'], 1)
        all_preds.append(preds.cpu())
        all_targets.append(type_label.cpu())

        # 回归 (反归一化)
        reg_preds_norm = outputs['reg_params'].cpu()
        reg_targets_norm = normalizer.normalize(reg_raw).cpu()

        reg_preds_phys = normalizer.denormalize(reg_preds_norm)
        reg_targets_phys = normalizer.denormalize(reg_targets_norm)

        all_reg_preds.append(reg_preds_phys)
        all_reg_targets.append(reg_targets_phys)

        # 条件信息
        all_snrs.append(batch['snr'].cpu())
        all_jsrs.append(batch['jsr'].cpu())
        all_ids.append(torch.tensor(batch['sample_id']).cpu())

    # 拼接
    return {
        'predictions': torch.cat(all_preds).numpy(),
        'targets': torch.cat(all_targets).numpy(),
        'reg_predictions': torch.cat(all_reg_preds).numpy(),
        'reg_targets': torch.cat(all_reg_targets).numpy(),
        'snrs': torch.cat(all_snrs).numpy(),
        'jsrs': torch.cat(all_jsrs).numpy(),
        'sample_ids': torch.cat(all_ids).numpy(),
    }


def compute_metrics(results: dict, class_names: list) -> dict:
    """计算所有评估指标"""
    preds = results['predictions']
    targets = results['targets']
    reg_preds = results['reg_predictions']
    reg_targets = results['reg_targets']

    # 分类指标
    cls_acc = accuracy_score(targets, preds)
    cls_bal_acc = balanced_accuracy_score(targets, preds)
    cm = confusion_matrix(targets, preds, labels=range(len(class_names)))

    # 各类别准确率
    per_class_acc = {}
    for i, name in enumerate(class_names):
        mask = targets == i
        if mask.sum() > 0:
            per_class_acc[name] = (preds[mask] == i).sum() / mask.sum()
        else:
            per_class_acc[name] = 0.0

    # 回归指标 (每个参数)
    param_names = ['Bandwidth (Hz)', 'Center Freq (Hz)', 'Sweep Rate (Hz/s)']
    reg_metrics = {}
    for i, name in enumerate(param_names):
        reg_metrics[name] = {
            'MAE': mean_absolute_error(reg_targets[:, i], reg_preds[:, i]),
            'RMSE': np.sqrt(mean_squared_error(reg_targets[:, i], reg_preds[:, i])),
        }

    return {
        'cls_accuracy': cls_acc,
        'cls_balanced_accuracy': cls_bal_acc,
        'confusion_matrix': cm,
        'per_class_accuracy': per_class_acc,
        'regression_metrics': reg_metrics,
    }


def per_condition_analysis(results: dict, class_names: list,
                           condition: str = 'snr') -> pd.DataFrame:
    """
    按 SNR 或 JSR 条件逐类分析性能
    """
    if condition == 'snr':
        cond_values = results['snrs']
    else:
        cond_values = results['jsrs']

    unique_vals = np.sort(np.unique(np.round(cond_values)))
    rows = []

    preds = results['predictions']
    targets = results['targets']

    for val in unique_vals:
        mask = np.abs(cond_values - val) < 0.5
        if mask.sum() < 5:
            continue

        acc = accuracy_score(targets[mask], preds[mask])
        bal_acc = balanced_accuracy_score(targets[mask], preds[mask])
        count = mask.sum()

        rows.append({
            condition: val,
            'accuracy': acc,
            'balanced_accuracy': bal_acc,
            'count': count,
        })

    df = pd.DataFrame(rows)
    return df


def run_evaluation(
    model_path: str,
    data_dir: str,
    output_dir: str,
    model_variant: str = 'small',
    batch_size: int = 32,
    num_workers: int = 0,
):
    """主评估流程"""
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'plots'), exist_ok=True)

    # === 加载模型 ===
    print(f'Loading model from {model_path}...')
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model_config = checkpoint.get('model_config', {})

    model = create_se_cnn(
        variant=model_config.get('variant', model_variant),
        num_classes=model_config.get('num_classes', 7),
        num_regression=model_config.get('num_regression', 3),
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    print(f'  Best epoch: {checkpoint.get("best_epoch", "N/A")}')
    print(f'  Best val loss: {checkpoint.get("best_val_loss", "N/A"):.4f}')

    # === 加载数据 ===
    print(f'\nLoading data from {data_dir}...')
    # STFT 在 CPU 上做：DataLoader 用了 pin_memory=True，只支持 CPU 张量。
    # spec_mode 必须与训练时一致, 否则输入分布不符, 指标毫无意义
    spec_mode = model_config.get('spec_mode', 'raw')
    n_fft = model_config.get('n_fft', 256)
    print(f'  频谱表征 spec_mode = {spec_mode}')
    transform = TransformSpectrogram(
        device=torch.device('cpu'), n_fft=n_fft, win_length=n_fft, hop_length=64,
        spec_mode=spec_mode,
    )
    # device 传 cpu：DataLoader 的 pin_memory 只支持 CPU 张量
    full_dataset = InterferenceDataset(
        path=data_dir, transform=transform, device=torch.device('cpu')
    )

    # 只在训练时留出的测试集上评估, 否则报出的准确率含训练样本, 属于自测分
    split = checkpoint.get('split', None)
    if split is not None and 'test_indices' in split:
        from torch.utils.data import Subset
        dataset = Subset(full_dataset, split['test_indices'])
        print(f'  [OK] 使用 checkpoint 中记录的测试集划分 '
              f'(seed={split.get("seed")}, test_split={split.get("test_split")})')
    else:
        dataset = full_dataset
        print('  [警告] checkpoint 未保存测试集划分, 将在全量数据上评估 —— '
              '结果含训练样本, 不能作为论文指标!')

    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    print(f'  Total samples: {len(dataset)}')
    print(f'  Classes: {full_dataset.num_classes}')

    # === 评估 ===
    print(f'\n{"="*60}')
    print('Running evaluation...')
    print(f'{"="*60}')

    # 还原训练时的回归目标标准化统计量, 否则反归一化结果全是错的
    normalizer = RegressionNormalizer()
    reg_state = checkpoint.get('reg_normalizer', None)
    if reg_state is not None:
        normalizer.mean, normalizer.std = reg_state
        print('\n回归目标标准化 (来自 checkpoint):')
        for _nm, _mu, _sd in zip(['带宽 (Hz)', '中心频率 (Hz)', '扫频速率 (Hz/s)'],
                                 normalizer.mean.tolist(), normalizer.std.tolist()):
            print(f'  {_nm:<18} mean={_mu:>13.1f}   std={_sd:>13.1f}')
    else:
        print('\n[警告] checkpoint 未保存标准化统计量, 回归指标将不可信')

    results = evaluate_model(model, dataloader, device, normalizer)

    metrics = compute_metrics(results, JAMMING_NAMES)

    # === 打印结果 ===
    print(f'\n--- 分类性能 ---')
    print(f'  Accuracy:           {metrics["cls_accuracy"]:.4f}')
    print(f'  Balanced Accuracy:  {metrics["cls_balanced_accuracy"]:.4f}')
    print(f'\n  各类别准确率:')
    for name, acc in metrics['per_class_accuracy'].items():
        print(f'    {name}: {acc:.4f}')

    print(f'\n--- 回归性能 ---')
    for name, m in metrics['regression_metrics'].items():
        print(f'  {name}:')
        print(f'    MAE:  {m["MAE"]:.2e}')
        print(f'    RMSE: {m["RMSE"]:.2e}')

    # === 按 SNR 分析 ===
    print(f'\n--- 按 SNR 条件分析 ---')
    snr_df = per_condition_analysis(results, JAMMING_NAMES, condition='snr')
    print(snr_df.to_string(index=False))
    snr_df.to_csv(os.path.join(output_dir, 'accuracy_per_snr.csv'), index=False)

    # === 按 JSR 分析 ===
    print(f'\n--- 按 JSR 条件分析 ---')
    jsr_df = per_condition_analysis(results, JAMMING_NAMES, condition='jsr')
    print(jsr_df.to_string(index=False))
    jsr_df.to_csv(os.path.join(output_dir, 'accuracy_per_jsr.csv'), index=False)

    # === 混淆矩阵可视化 ===
    plot_confusion_matrix(
        metrics['confusion_matrix'],
        JAMMING_NAMES,
        title=f'Confusion Matrix (Acc={metrics["cls_accuracy"]:.3f})',
        normalize=True,
        save_path=os.path.join(output_dir, 'plots', 'confusion_matrix.png'),
    )
    print(f'\nConfusion matrix saved.')

    # === 保存结果 ===
    save_dict = {
        'metrics': metrics,
        'snr_analysis': snr_df,
        'jsr_analysis': jsr_df,
        'model_config': model_config,
        'results_summary': {
            'predictions': results['predictions'],
            'targets': results['targets'],
            'reg_predictions': results['reg_predictions'],
            'reg_targets': results['reg_targets'],
            'snrs': results['snrs'],
            'jsrs': results['jsrs'],
        },
    }

    with open(os.path.join(output_dir, 'evaluation_results.pkl'), 'wb') as f:
        pkl.dump(save_dict, f)

    print(f'\nResults saved to {output_dir}')
    return metrics, results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='评估干扰识别模型')

    parser.add_argument('--model_path', type=str, required=True,
                        help='模型检查点路径 (.pt)')
    parser.add_argument('--data_dir', type=str, default='data/interference_dataset',
                        help='数据集目录 (相对 interference_recognition/)')
    parser.add_argument('--output_dir', type=str, default='results/evaluation',
                        help='输出目录 (相对仓库根 interference_recognition/)')
    parser.add_argument('--model', type=str, default='small',
                        help='模型规模 (与训练时一致)')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=0)

    args = parser.parse_args()

    run_evaluation(
        model_path=args.model_path,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_variant=args.model,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
