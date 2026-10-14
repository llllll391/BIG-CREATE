"""
干扰信号生成演示 — 生成并可视化 7 种干扰类型

Usage:
    python generate_demo.py
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_generation.interference_generator import (
    InterferenceGenerator, InterferenceParams
)
from utils import JAMMING_NAMES


def demo_all_types(output_dir: str = 'demo_output'):
    """为每种干扰类型生成演示样本并可视化"""
    os.makedirs(output_dir, exist_ok=True)

    gen = InterferenceGenerator(sample_rate=100e6, signal_length=4096)

    # 演示参数配置
    demo_configs = [
        # type 0: 多音干扰
        InterferenceParams(
            jamming_type=0, center_freq=10e6, bandwidth=10e6,
            jsr_db=10, snr_db=15, num_tones=5, tone_spacing=2e6,
        ),
        # type 1: 窄带干扰
        InterferenceParams(
            jamming_type=1, center_freq=-5e6, bandwidth=3e6,
            jsr_db=10, snr_db=15,
        ),
        # type 2: 宽带干扰
        InterferenceParams(
            jamming_type=2, center_freq=0, bandwidth=50e6,
            jsr_db=5, snr_db=15,
        ),
        # type 3: 线性扫频干扰
        InterferenceParams(
            jamming_type=3, center_freq=0, bandwidth=20e6,
            sweep_rate=4.88e11, jsr_db=10, snr_db=15, duty_cycle=0.8,  # 20MHz/40.96µs
        ),
        # type 4: 梳状谱干扰
        InterferenceParams(
            jamming_type=4, center_freq=0, bandwidth=30e6,
            comb_teeth=7, tone_spacing=5e6, jsr_db=10, snr_db=15,
        ),
        # type 5: 直接转发干扰 (同频透明转发)
        InterferenceParams(
            jamming_type=5, center_freq=0, bandwidth=10.16e6,
            repeater_delay=2e-6, jsr_db=10, snr_db=15,
        ),
        # type 6: 调制转发干扰 (搬频转发)
        InterferenceParams(
            jamming_type=6, center_freq=20e6, bandwidth=10.16e6,
            repeater_delay=3e-6, jsr_db=10, snr_db=15,
        ),
    ]

    fig, axes = plt.subplots(7, 3, figsize=(16, 21))

    for i, params in enumerate(demo_configs):
        comm = gen.generate_comm_signal('ofdm')
        sample = gen.generate_sample(params, comm)

        type_name = JAMMING_NAMES[params.jamming_type]

        # 列1: 功率谱 (时域)
        iq_noisy = sample['x_iq']
        power = np.log10(np.sqrt(iq_noisy[0, :]**2 + iq_noisy[1, :]**2) + 1e-10)
        axes[i, 0].plot(power, linewidth=0.5)
        axes[i, 0].set_ylabel(type_name, fontsize=10)
        axes[i, 0].grid(True, alpha=0.3)
        if i == 0:
            axes[i, 0].set_title('Power (Time Domain)')
        if i == 6:
            axes[i, 0].set_xlabel('Sample')

        # 列2: FFT 频谱
        iq_clean = sample['x_iq_clean']
        fft_clean = np.fft.fftshift(np.abs(np.fft.fft(iq_clean[0, :] + 1j * iq_clean[1, :])))
        fft_noisy = np.fft.fftshift(np.abs(np.fft.fft(iq_noisy[0, :] + 1j * iq_noisy[1, :])))
        axes[i, 1].plot(fft_clean, alpha=0.5, linewidth=0.5, label='Clean')
        axes[i, 1].plot(fft_noisy, alpha=0.8, linewidth=0.5, label='+Jamming')
        axes[i, 1].grid(True, alpha=0.3)
        if i == 0:
            axes[i, 1].set_title('FFT Spectrum')
            axes[i, 1].legend(fontsize=8)
        if i == 6:
            axes[i, 1].set_xlabel('Frequency Bin')

        # 列3: 星座图
        axes[i, 2].plot(iq_clean[0, ::20], iq_clean[1, ::20], '.',
                        alpha=0.4, markersize=1.5, label='Clean')
        axes[i, 2].plot(iq_noisy[0, ::20], iq_noisy[1, ::20], '.',
                        alpha=0.4, markersize=1, label='+Jamming')
        axes[i, 2].grid(True, alpha=0.3)
        if i == 0:
            axes[i, 2].set_title('Constellation')
            axes[i, 2].legend(fontsize=8, markerscale=3)
        if i == 6:
            axes[i, 2].set_xlabel('I')
        axes[i, 2].set_ylabel('Q')

        # 添加参数信息
        info = f'BW={params.bandwidth/1e6:.1f}M, CF={params.center_freq/1e6:.1f}M'
        if params.jamming_type == 3:
            info += f', SR={params.sweep_rate/1e9:.1f}G/s'
        axes[i, 1].text(0.02, 0.95, info, transform=axes[i, 1].transAxes,
                        fontsize=8, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

    plt.suptitle('7 Interference Types — Demo\n(JSR=10dB, SNR=15dB)', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '7_types_overview.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Overview saved to {output_dir}/7_types_overview.png')

    # === 单独每个类型的详细可视化 ===
    from utils import generate_sample_visualization

    for params in demo_configs:
        type_name = JAMMING_NAMES[params.jamming_type]
        name_safe = type_name.replace(' ', '_').replace('(', '').replace(')', '')
        output_path = os.path.join(output_dir, f'detail_{params.jamming_type}_{name_safe}.png')
        generate_sample_visualization(gen, params, output_path)
        print(f'  Detail: {output_path}')


if __name__ == '__main__':
    demo_all_types()
