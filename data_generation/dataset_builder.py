"""
数据集构建脚本 — 批量生成干扰信号数据并保存为 .pt 文件

Usage:
    python -m data_generation.dataset_builder
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from typing import Optional

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_generation.interference_generator import (
    InterferenceGenerator, InterferenceParams
)


def build_dataset(
    output_dir: str = 'data/interference_dataset',
    samples_per_type: int = 1500,
    sample_rate: float = 100e6,
    signal_length: int = 4096,
    snr_range: tuple = (-10, 30),
    jsr_range: tuple = (-10, 20),
    seed: int = 42,
):
    """
    构建干扰信号数据集

    Parameters
    ----------
    output_dir : str
        输出目录
    samples_per_type : int
        每种干扰类型生成的样本数 (总计 = samples_per_type * 7)
    sample_rate : float
        采样率 (Hz)
    signal_length : int
        信号长度 (采样点数)
    snr_range : tuple
        SNR 范围 (min, max) dB
    jsr_range : tuple
        干信比范围 (min, max) dB
    seed : int
        随机种子
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    os.makedirs(output_dir, exist_ok=True)

    gen = InterferenceGenerator(sample_rate=sample_rate, signal_length=signal_length)
    comm_bw = gen.comm_bandwidth  # 通信信号占用带宽 (Hz)

    jamming_types = InterferenceGenerator.JAMMING_TYPES
    total_samples = samples_per_type * len(jamming_types)

    print(f"{'='*60}")
    print(f"干扰信号数据集构建")
    print(f"{'='*60}")
    print(f"  干扰类型: {len(jamming_types)} 种")
    print(f"  每种样本数: {samples_per_type}")
    print(f"  总样本数: {total_samples}")
    print(f"  采样率: {sample_rate/1e6:.0f} MHz")
    print(f"  信号长度: {signal_length} 点 ({signal_length/sample_rate*1e6:.0f} us)")
    print(f"  SNR 范围: {snr_range} dB")
    print(f"  JSR 范围: {jsr_range} dB")
    print(f"  输出目录: {output_dir}")
    print(f"{'='*60}")

    # === 参数配置 ===
    # 各干扰类型的参数范围
    type_param_ranges = {
        0: {  # 多音干扰
            'cf_range': (-40e6, 40e6),
            'bw_range': (1e6, 15e6),
            'num_tones_range': (2, 8),
            'tone_spacing_range': (0.5e6, 5e6),
        },
        1: {  # 窄带干扰
            'cf_range': (-40e6, 40e6),
            'bw_range': (0.5e6, 5e6),
        },
        2: {  # 宽带干扰
            'cf_range': (-20e6, 20e6),
            'bw_range': (20e6, 80e6),
        },
        3: {  # 线性扫频
            'cf_range': (-30e6, 30e6),
            'bw_range': (2e6, 20e6),
            'sweep_factor_range': (1.0, 2.0),   # 扫频在样本窗口内扫过 sweep_factor × bandwidth
            'duty_range': (0.5, 1.0),
        },
        4: {  # 梳状谱
            'cf_range': (-40e6, 40e6),
            'bw_range': (5e6, 30e6),
            'comb_teeth_range': (3, 10),
            'tone_spacing_range': (1e6, 8e6),
        },
        5: {  # 直接转发 (同频透明转发)
            'cf_range': (0.0, 0.0),          # 同频: 不搬频, 中心频率 = 0
            'bw_range': (comm_bw, comm_bw),  # 干扰带宽 = 通信信号带宽
            'delay_range': (0.5e-6, 10e-6),
        },
        6: {  # 调制转发 (搬频转发)
            'cf_range': (15e6, 40e6),        # 搬频量幅值, 符号在循环里随机
            'bw_range': (comm_bw, comm_bw),
            'delay_range': (0.5e-6, 10e-6),
        },
    }

    # === 逐类型逐样本生成 ===
    sample_id = 0
    all_records = []

    for j_type, type_name in jamming_types.items():
        type_dir = os.path.join(output_dir, f"type{j_type}_{type_name.replace(' ', '_')}")
        os.makedirs(type_dir, exist_ok=True)

        print(f"\n生成 {type_name} (type={j_type})...")

        for i in tqdm(range(samples_per_type), desc=type_name):
            # 构建参数
            cfg = type_param_ranges[j_type]
            params = InterferenceParams(
                jamming_type=j_type,
                center_freq=np.random.uniform(*cfg['cf_range']),
                bandwidth=np.random.uniform(*cfg['bw_range']),
                jsr_db=np.random.uniform(*jsr_range),
                snr_db=np.random.uniform(*snr_range),
            )

            # 类型特定参数
            if j_type == 0:  # 多音
                params.num_tones = np.random.randint(*cfg['num_tones_range'])
                params.tone_spacing = np.random.uniform(*cfg['tone_spacing_range'])
            elif j_type == 3:  # 线性扫频
                # 扫频速率 = 扫过的频率范围 / 样本时长。旧 sr_range=(1e6,100e6) Hz/s
                # 在 40.96µs 内只扫 41Hz~4kHz，实为固定单音(bug)。改为按带宽缩放：
                # 窗口内扫过 sweep_factor(1~2)× bandwidth，量级 ≈ 4.9e10~9.8e11 Hz/s。
                T = signal_length / sample_rate
                sweep_factor = np.random.uniform(*cfg['sweep_factor_range'])
                params.sweep_rate = sweep_factor * params.bandwidth / T
                params.duty_cycle = np.random.uniform(*cfg['duty_range'])
            elif j_type == 4:  # 梳状谱
                params.comb_teeth = np.random.randint(*cfg['comb_teeth_range'])
                params.tone_spacing = np.random.uniform(*cfg['tone_spacing_range'])
            elif j_type == 5:  # 直接转发 (同频)
                params.repeater_delay = np.random.uniform(*cfg['delay_range'])
            elif j_type == 6:  # 调制转发 (搬频)
                # 搬频符号随机 (搬移量的正负), 幅值已在 cf_range 里随机
                params.center_freq *= np.random.choice([-1, 1])
                params.repeater_delay = np.random.uniform(*cfg['delay_range'])

            # 生成样本
            sample = gen.generate_sample(params)

            # 文件名: Interf_sample{ID}_type{T}_bw{BW}_cf{CF}_sr{SR}_jsr{JSR}_snr{SNR}.pt
            filename = (
                f"Interf_sample{sample_id:06d}"
                f"_type{j_type}"
                f"_bw{params.bandwidth:.1f}"
                f"_cf{params.center_freq:.1f}"
                f"_sr{params.sweep_rate:.1f}"
                f"_jsr{params.jsr_db:.1f}"
                f"_snr{params.snr_db:.1f}"
                f".pt"
            )

            save_dict = {
                'x_iq': torch.from_numpy(sample['x_iq']),
                'y_type': torch.tensor(j_type, dtype=torch.long),
                'bandwidth': torch.tensor(params.bandwidth, dtype=torch.float32),
                'center_freq': torch.tensor(params.center_freq, dtype=torch.float32),
                'sweep_rate': torch.tensor(params.sweep_rate, dtype=torch.float32),
                'jsr': torch.tensor(params.jsr_db, dtype=torch.float32),
                'snr': torch.tensor(params.snr_db, dtype=torch.float32),
            }

            filepath = os.path.join(type_dir, filename)
            torch.save(save_dict, filepath)

            # 记录统计信息
            all_records.append({
                'sample_id': sample_id,
                'type': j_type,
                'type_name': type_name,
                'bandwidth': params.bandwidth,
                'center_freq': params.center_freq,
                'sweep_rate': params.sweep_rate,
                'jsr_db': params.jsr_db,
                'snr_db': params.snr_db,
                'filename': filename,
            })
            sample_id += 1

        print(f"  [OK] 已生成 {samples_per_type} 个样本")

    # === 保存统计 CSV ===
    df = pd.DataFrame(all_records)

    # 类别统计
    class_stats = df.groupby(['type', 'type_name']).size().reset_index(name='count')
    class_stats = class_stats.rename(columns={'type_name': 'class'})
    class_stats.to_csv(os.path.join(output_dir, 'class_stats.csv'), index=False)

    # SNR 统计
    snr_bins = [-10, -5, 0, 5, 10, 15, 20, 25, 30]
    snr_labels = snr_bins[:-1]
    df['snr_bin'] = pd.cut(df['snr_db'], bins=snr_bins, labels=snr_labels)
    snr_stats = df.groupby('snr_bin', observed=False).size().reset_index(name='count')
    snr_stats = snr_stats.rename(columns={'snr_bin': 'SNR'})
    snr_stats.to_csv(os.path.join(output_dir, 'SNR_stats.csv'), index=False)

    # 完整记录
    df.to_csv(os.path.join(output_dir, 'dataset_records.csv'), index=False)

    print(f"\n{'='*60}")
    print(f"数据集构建完成!")
    print(f"  总样本数: {sample_id}")
    print(f"  输出目录: {output_dir}")
    print(f"  各类别统计:")
    for _, row in class_stats.iterrows():
        print(f"    type {int(row['type'])} - {row['class']}: {int(row['count'])} 样本")
    print(f"{'='*60}")

    return df


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='构建干扰信号数据集')
    parser.add_argument('--output_dir', type=str, default='data/interference_dataset',
                        help='输出目录 (相对仓库根 interference_recognition/)')
    parser.add_argument('--samples_per_type', type=int, default=1500,
                        help='每种干扰类型的样本数')
    parser.add_argument('--sample_rate', type=float, default=100e6,
                        help='采样率 (Hz)')
    parser.add_argument('--signal_length', type=int, default=4096,
                        help='信号长度')
    parser.add_argument('--snr_min', type=float, default=-10,
                        help='最小 SNR (dB)')
    parser.add_argument('--snr_max', type=float, default=30,
                        help='最大 SNR (dB)')
    parser.add_argument('--jsr_min', type=float, default=-10,
                        help='最小 JSR (dB)')
    parser.add_argument('--jsr_max', type=float, default=20,
                        help='最大 JSR (dB)')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    args = parser.parse_args()

    build_dataset(
        output_dir=args.output_dir,
        samples_per_type=args.samples_per_type,
        sample_rate=args.sample_rate,
        signal_length=args.signal_length,
        snr_range=(args.snr_min, args.snr_max),
        jsr_range=(args.jsr_min, args.jsr_max),
        seed=args.seed,
    )
