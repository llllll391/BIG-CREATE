"""
真闭环演示 (目标②): 模型识别干扰 → 按类型选手段抗干扰 → 输出干净信号

与 demo.py 的区别:
  - demo.py 用"真实参数"(上帝视角) 陷波, 只证明陷波器本身有效;
  - 本脚本接入目标①训练的模型 (v2, 中心频率频点分类版), 由模型自动
    识别干扰类型并回归出中心频率/带宽/扫频速率, 再由策略决策层按类型
    选择手段 (type5→ICS / type3→FRFT / 其余→陷波) —— 这才是
    "识别 → 决策 → 对抗"闭环。

⚠️ 历史缺陷 (2026-10-17 修复): 本脚本原先只 import frequency_notch,
7 类一律走陷波, 导致直接转发/扫频的抑制量是假的。现已改为与 ber_eval.py
共用 anti_jamming/strategy_router.py 的 mitigate(), 演示路径 = 评估路径。

依赖:
  - best_model_small_v2.pt (train_autodl.py v2 训练的权重, 放在项目根目录)
  - models/se_cnn_v2.py, dataset.py, data_generation/ (项目自带)

Usage:
    python anti_jamming/demo_closed_loop.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.se_cnn_v2 import create_se_cnn
from dataset import TransformSpectrogram
from data_generation.interference_generator import (
    InterferenceGenerator, InterferenceParams,
)
from anti_jamming.strategy_router import mitigate, strategy_name
from anti_jamming.freq_hopping import choose_clean_band

JAMMING_NAMES = ['多音', '窄带', '宽带', '扫频', '梳状', '直接转发', '调制转发']


def load_model(path='best_model_small_v2.pt'):
    """加载 v2 模型权重 (回归归一化参数已存在 checkpoint 里)

    2026-11-08: checkpoint 里 freq_coords_cf 的长度 = n_fft // 2**cf_n_pools,
    cf_n_pools=3, 所以可由它反推训练时用的 n_fft。这样换 STFT 窗长后
    不用加命令行参数, 调用方拿 model.cf_n_fft 去构造 TransformSpectrogram 即可。
    """
    state = torch.load(path, map_location='cpu', weights_only=True)
    n_fft = 256
    if 'freq_coords_cf' in state:
        n_fft = int(state['freq_coords_cf'].numel()) * (2 ** 3)
    model = create_se_cnn('small', n_fft=n_fft)
    model.load_state_dict(state)
    model.cf_n_fft = n_fft          # 供调用方构造同参数的 STFT
    model.eval()
    return model


def predict(model, transform, x_iq):
    """IQ 信号 → 频谱图 → 模型前向 → (类型, 中心频率, 带宽, 扫频速率)

    x_iq : np.ndarray, shape (2, N)
    """
    x = torch.from_numpy(np.ascontiguousarray(x_iq)).float()  # (2, N)
    with torch.no_grad():
        spec = transform(x).unsqueeze(0)                       # (1, 2, F, T)
        # 支持模型放在 GPU 上 (2026-11-08): 此前写死 CPU, 模型搬 GPU 会 device 不匹配
        dev = next(model.parameters()).device
        out = model(spec.to(dev))

    type_pred = int(out['class_logits'].argmax(1).item())
    center_freq = float(out['center_freq'][0].item())          # 物理 Hz (soft-argmax)
    reg_phys = out['reg_params'][0] * model.reg_std + model.reg_mean  # 反归一化
    bandwidth = float(reg_phys[0].item())                      # 物理 Hz
    sweep_rate = float(reg_phys[1].item())                     # 物理 Hz/s
    return type_pred, center_freq, bandwidth, sweep_rate


def main():
    np.random.seed(42)
    torch.manual_seed(42)

    fs = 100e6
    n = 4096
    gen = InterferenceGenerator(sample_rate=fs, signal_length=n)
    transform = TransformSpectrogram(
        device=torch.device('cpu'), n_fft=256, win_length=256,
        hop_length=64, spec_mode='log_std')

    model = load_model()
    print('模型已加载: best_model_small_v2.pt (small, v2 中心频率频点分类版)')

    snr_db = 20
    jsr_db = 15

    # 与 demo.py 相同的 7 组典型参数, 便于对照
    cases = [
        ('多音',   InterferenceParams(jamming_type=0, center_freq=20e6,  bandwidth=10e6, num_tones=5)),
        ('窄带',   InterferenceParams(jamming_type=1, center_freq=-25e6, bandwidth=3e6)),
        ('宽带',   InterferenceParams(jamming_type=2, center_freq=-10e6, bandwidth=60e6)),
        ('扫频',   InterferenceParams(jamming_type=3, center_freq=0.0,   bandwidth=20e6, sweep_rate=4.88e11)),  # 20MHz/40.96µs≈4.88e11 Hz/s
        ('梳状',   InterferenceParams(jamming_type=4, center_freq=18e6,  bandwidth=20e6, comb_teeth=6, tone_spacing=4e6)),
        ('直接转发', InterferenceParams(jamming_type=5, center_freq=0.0,   bandwidth=gen.comm_bandwidth, repeater_delay=2e-6)),
        ('调制转发', InterferenceParams(jamming_type=6, center_freq=30e6,  bandwidth=gen.comm_bandwidth, repeater_delay=2e-6)),
    ]

    print(f'SNR={snr_db}dB, JSR={jsr_db}dB, 通信带宽≈{gen.comm_bandwidth/1e6:.1f}MHz')
    print(f'{"真实类型":<8} {"预测类型":<8} {"手段":>6} {"真实cf(MHz)":>12} {"预测cf(MHz)":>12} '
          f'{"真实bw(MHz)":>12} {"预测bw(MHz)":>12} {"抑制量(dB)":>10}')
    print('-' * 99)

    for name, p in cases:
        p.jsr_db = jsr_db
        p.snr_db = snr_db

        sample = gen.generate_sample(p)
        rx = sample['x_iq'][0] + 1j * sample['x_iq'][1]            # 通信 + 干扰 + 噪声
        comm = sample['x_iq_clean'][0] + 1j * sample['x_iq_clean'][1]  # 干净通信

        # ① 模型识别 + 回归 (闭环第一步)
        type_pred, cf_pred, bw_pred, sr_pred = predict(model, transform, sample['x_iq'])

        # ② 按识别结果选手段抗干扰 (闭环第二步)
        #    type 5 直接转发 → ICS 抵消; type 3 扫频 → FRFT; type 2 宽带 → 跳频;
        #    其余 → 频域陷波。与 ber_eval.py 共用 strategy_router.mitigate()。
        bw_use = float(np.clip(bw_pred, 0.5e6, 80e6))             # 防异常值
        used = strategy_name(type_pred)

        if type_pred == 2:
            # 宽带 → 频率跳变(传输策略): 收发双方跳到干净子带, 没有"抑制量 dB"
            # 概念, 收益体现在 BER (见 ber_eval.py / freq_hopping._demo)。
            # 这里只展示按模型估计选出的干净子带。
            f_hop, _ = choose_clean_band(cf_pred, bw_use, fs)
            print(f'{name:<8} {JAMMING_NAMES[type_pred]:<8} {used:>6} '
                  f'{p.center_freq/1e6:>12.1f} {cf_pred/1e6:>12.1f} '
                  f'{p.bandwidth/1e6:>12.1f} {bw_pred/1e6:>12.1f} '
                  f'跳至{f_hop/1e6:+.0f}MHz')
            continue

        rx_after = mitigate(rx, fs, type_pred, cf_pred, bw_use, sr_pred)

        # ③ 评估抑制量
        jam_noise_before = rx - comm
        p_before = np.mean(np.abs(jam_noise_before) ** 2)
        residual = rx_after - comm
        p_after = np.mean(np.abs(residual) ** 2)
        suppress_db = 10 * np.log10(p_before / max(p_after, 1e-12))

        print(f'{name:<8} {JAMMING_NAMES[type_pred]:<8} {used:>6} '
              f'{p.center_freq/1e6:>12.1f} {cf_pred/1e6:>12.1f} '
              f'{p.bandwidth/1e6:>12.1f} {bw_pred/1e6:>12.1f} '
              f'{suppress_db:>10.2f}')


if __name__ == '__main__':
    main()
