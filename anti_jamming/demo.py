"""
抗干扰方案演示: 对 7 类干扰分别生成受扰信号 → 频域陷波 → 打印干扰抑制量 (dB)

注意:
  - 本演示用"真实参数"来陷波, 展示方法能达到的抑制上限。
    接入目标①模型时, 只需把 center_freq / bandwidth 换成模型的回归输出即可
    (这正是"识别 → 对抗"闭环的落点)。
  - 直接转发干扰与通信信号同频重叠, 频域陷波无法分离, 抑制量接近 0 dB,
    这如实反映了频域方法的边界, 也是方案里"难点/后续工作"的说明点。

Usage:
    python anti_jamming/demo.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_generation.interference_generator import (
    InterferenceGenerator, InterferenceParams,
)
from anti_jamming.notch_filter import frequency_notch


def main():
    fs = 100e6
    n = 4096
    gen = InterferenceGenerator(sample_rate=fs, signal_length=n)

    snr_db = 20
    jsr_db = 15

    # 每类干扰一组典型参数 (中心频率/带宽即目标①要回归的量)
    cases = [
        ('多音',   InterferenceParams(jamming_type=0, center_freq=20e6,  bandwidth=10e6, num_tones=5)),
        ('窄带',   InterferenceParams(jamming_type=1, center_freq=-25e6, bandwidth=3e6)),
        ('宽带',   InterferenceParams(jamming_type=2, center_freq=-10e6, bandwidth=60e6)),
        ('扫频',   InterferenceParams(jamming_type=3, center_freq=0.0,   bandwidth=20e6, sweep_rate=4.88e11)),  # 20MHz/40.96µs≈4.88e11 Hz/s
        ('梳状',   InterferenceParams(jamming_type=4, center_freq=18e6,  bandwidth=20e6, comb_teeth=6, tone_spacing=4e6)),
        ('直接转发', InterferenceParams(jamming_type=5, center_freq=0.0,   bandwidth=gen.comm_bandwidth, repeater_delay=2e-6)),
        ('调制转发', InterferenceParams(jamming_type=6, center_freq=30e6,  bandwidth=gen.comm_bandwidth, repeater_delay=2e-6)),
    ]

    print(f'SNR = {snr_db} dB, JSR = {jsr_db} dB, 通信带宽 ≈ {gen.comm_bandwidth/1e6:.1f} MHz')
    print(f'{"干扰类型":<6} {"中心频率":>10} {"带宽":>9} {"抑制量":>10}')
    print('-' * 44)

    for name, p in cases:
        p.jsr_db = jsr_db
        p.snr_db = snr_db

        sample = gen.generate_sample(p)
        rx = sample['x_iq'][0] + 1j * sample['x_iq'][1]            # 通信 + 干扰 + 噪声
        comm = sample['x_iq_clean'][0] + 1j * sample['x_iq_clean'][1]  # 干净通信

        # 抑制前: 干扰+噪声总功率
        jam_noise_before = rx - comm
        p_before = np.mean(np.abs(jam_noise_before) ** 2)

        # 频域陷波
        rx_after = frequency_notch(rx, fs, p.center_freq, p.bandwidth)

        # 抑制后: 残余干扰+噪声功率
        residual = rx_after - comm
        p_after = np.mean(np.abs(residual) ** 2)

        suppress_db = 10 * np.log10(p_before / max(p_after, 1e-12))
        print(f'{name:<6} {p.center_freq/1e6:>8.1f}M {p.bandwidth/1e6:>7.1f}M {suppress_db:>9.2f} dB')


if __name__ == '__main__':
    main()
