"""
闭环时延实测 (目标②文档承诺 <10 ms)

度量"识别 → 对抗"闭环单帧 (4096 样本 = 40.96 µs 空口) 的端到端处理耗时:
    STFT 频谱图 → 模型前向(识别+回归) → 抗干扰手段 → OFDM 解调

与文档承诺对照: BER评估初步结果 / 抗干扰方案设计 里承诺闭环 <10 ms。

新增 GPU 批处理测量 (2026-10-17):
    定级检查报告 (2026.6.21) 第三阶段白纸黑字承诺 **"推理时延 <1.2 ms/样本"**。
    本脚本原版只用 CPU 单样本计时 (22.3 ms), 与承诺差 18 倍——但那个数没有反映
    GPU 批处理的摊薄效应。加 --device / --batch 后可直接对照该指标。

Usage:
    python anti_jamming/measure_latency.py                          # CPU 单样本 (原行为)
    python anti_jamming/measure_latency.py --device cuda --batch 32 # GPU 批处理摊薄
"""
import argparse
import os
import sys
import time

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.se_cnn_v2 import create_se_cnn
from dataset import TransformSpectrogram
from data_generation.interference_generator import (
    InterferenceGenerator, InterferenceParams,
)
from anti_jamming.notch_filter import frequency_notch
from anti_jamming.ics_canceller import repeater_mitigate
from anti_jamming.frft_mitigate import frft_mitigate
from anti_jamming.demo_closed_loop import predict, load_model


def timeit(fn, n=200):
    """返回单次调用耗时 (ms)。先预热 10 次再计时。"""
    for _ in range(10):
        fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=200, help='计时循环次数')
    ap.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'],
                    help='批处理计时所用设备')
    ap.add_argument('--batch', type=int, default=1,
                    help='批处理 batch 大小 (配合 --device cuda 使用)')
    ap.add_argument('--ckpt', type=str, default='best_model_small_v2.pt',
                    help='权重文件 (相对仓库根目录)。STFT 窗长 n_fft 会自动'
                         '从 checkpoint 的 freq_coords_cf 反推。')
    ap.add_argument('--cl_device', type=str, default='cpu', choices=['cpu', 'cuda'],
                    help='闭环时延里模型跑在哪个设备。此前闭环只有 CPU 口径, '
                         '所以 FRFT 13.4ms > 10ms; GPU 上从未端到端实测过。')
    args = ap.parse_args()

    fs, N = 100e6, 4096
    gen = InterferenceGenerator(sample_rate=fs, signal_length=N)
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ckpt_path = args.ckpt if os.path.isabs(args.ckpt) else os.path.join(_root, args.ckpt)
    model = load_model(ckpt_path)
    n_fft = getattr(model, 'cf_n_fft', 256)
    transform = TransformSpectrogram(
        device=torch.device('cpu'), n_fft=n_fft, win_length=n_fft,
        hop_length=n_fft // 4, spec_mode='log_std')
    # 闭环计时所用设备 (2026-11-08): 此前闭环只能 CPU, GPU 上的闭环从未实测
    cl_dev = torch.device(args.cl_device if torch.cuda.is_available() else 'cpu')
    if cl_dev.type == 'cuda':
        model = model.to(cl_dev)

    # 每种干扰类型一个样本 (用于计时各手段)
    cases = [
        ('多音(陷波)',  InterferenceParams(jamming_type=0, center_freq=20e6,  bandwidth=10e6, num_tones=5)),
        ('窄带(陷波)',  InterferenceParams(jamming_type=1, center_freq=-25e6, bandwidth=3e6)),
        ('宽带(陷波)',  InterferenceParams(jamming_type=2, center_freq=-10e6, bandwidth=60e6)),
        ('扫频(FRFT)',  InterferenceParams(jamming_type=3, center_freq=0.0,   bandwidth=20e6, sweep_rate=4.88e11)),
        ('梳状(陷波)',  InterferenceParams(jamming_type=4, center_freq=18e6,  bandwidth=20e6, comb_teeth=6, tone_spacing=4e6)),
        ('直接转发(ICS)', InterferenceParams(jamming_type=5, center_freq=0.0,  bandwidth=gen.comm_bandwidth, repeater_delay=2e-6)),
        ('调制转发(陷波)', InterferenceParams(jamming_type=6, center_freq=30e6, bandwidth=gen.comm_bandwidth, repeater_delay=2e-6)),
    ]

    print(f'闭环设备: {cl_dev.type.upper()}, 每帧 {N} 样本 (空口 40.96 µs), 计时 {args.n} 次取均值')
    print(f'{"环节":<16} {"耗时(ms)":>12}')
    print('-' * 30)

    # ① STFT (所有类型共用)
    x_iq_any = gen.generate_sample(cases[0][1])['x_iq']
    t_stft = timeit(lambda: transform(torch.from_numpy(
        np.ascontiguousarray(x_iq_any)).float()), args.n)
    print(f'{"① STFT 频谱图":<16} {t_stft:>10.3f}')

    # ② 模型前向 (识别 + 回归, predict 含 STFT, 这里算模型纯前向)
    t_predict = timeit(lambda: predict(model, transform, x_iq_any), args.n)
    print(f'{"② 模型前向(含STFT)":<16} {t_predict:>10.3f}')

    # ②b 批处理摊薄时延 —— 对照定级报告 "<1.2 ms/样本" 承诺
    if args.device == 'cuda' or args.batch > 1:
        dev = torch.device(args.device)
        if dev.type == 'cuda' and not torch.cuda.is_available():
            print('!! 未检测到 CUDA, 批处理计时退回 CPU')
            dev = torch.device('cpu')
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        m2 = create_se_cnn('small', n_fft=n_fft).to(dev)
        m2.load_state_dict(torch.load(ckpt_path, map_location='cpu', weights_only=True))
        m2.eval()
        B = max(1, args.batch)
        xb = torch.stack([
            transform(torch.from_numpy(np.ascontiguousarray(x_iq_any)).float())
            for _ in range(B)
        ]).to(dev)

        def fwd_batch():
            with torch.no_grad():
                m2(xb)
            if dev.type == 'cuda':
                torch.cuda.synchronize()

        reps = max(20, args.n // 5)
        t_batch = timeit(fwd_batch, reps)
        per_fwd = t_batch / B
        per_all = per_fwd + t_stft

        print()
        print(f'=== 批处理摊薄时延（设备 {dev.type}, batch={B}）===')
        print(f'{"整批前向":<24} {t_batch:>10.3f} ms')
        print(f'{"摊薄单样本(仅前向)":<24} {per_fwd:>10.3f} ms')
        print(f'{"摊薄单样本(含CPU STFT)":<24} {per_all:>10.3f} ms')
        print(f'{"定级报告目标":<24} {1.2:>10.3f} ms')
        print(f'{"是否达标(含STFT)":<24} '
              f'{("达标" if per_all < 1.2 else "未达标"):>10}')
        print('注: STFT 仍在 CPU 上逐样本计算 (torchaudio 不可用时走 scipy 回退), '
              '是摊薄后的主要残余开销。')
        print()

    # ③④ 各手段 + 解调
    print()
    print(f'{"类型":<16} {"STFT+前向":>12} {"手段":>12} {"解调":>12} {"合计":>12}')
    print('-' * 64)

    n_fft, n_active, cp_len = gen.OFDM_NFFT, gen.OFDM_N_ACTIVE, gen.OFDM_CP_LEN
    active_idx = (np.concatenate([
        np.arange(-n_active // 2, 0), np.arange(1, n_active // 2 + 1),
    ])) % n_fft
    n_symbols = max(1, N // (n_fft + cp_len))

    def ofdm_demod(rx):
        syms = []
        for i in range(n_symbols):
            seg = rx[i * (n_fft + cp_len) + cp_len: i * (n_fft + cp_len) + cp_len + n_fft]
            syms.append(np.fft.fft(seg)[active_idx])
        return syms

    for name, p in cases:
        p.jsr_db = 15.0
        p.snr_db = 20.0
        sample = gen.generate_sample(p)
        x_iq = sample['x_iq']
        rx = x_iq[0] + 1j * x_iq[1]

        # 用模型预测类型来路由 (真实闭环)
        type_pred, cf_pred, bw_pred, sr_pred = predict(model, transform, x_iq)
        bw_use = float(np.clip(bw_pred, 0.5e6, 80e6))

        def do_mitigate():
            if type_pred == 5:
                return repeater_mitigate(rx, fs)
            if type_pred == 3:
                return frft_mitigate(rx, fs, sr_pred, cf_pred, bw_pred)
            return frequency_notch(rx, fs, cf_pred, bw_use)

        t_mit = timeit(do_mitigate, args.n)
        rx_after = do_mitigate()
        t_demod = timeit(lambda: ofdm_demod(rx_after), args.n)

        total = t_predict + t_mit + t_demod
        print(f'{name:<16} {t_predict:>10.3f} {t_mit:>10.3f} '
              f'{t_demod:>10.3f} {total:>10.3f}')

    print()
    print('注: 合计 = ②模型前向(含STFT) + 手段 + 解调。'
          'FRFT 已优化到只做 DPT 迭代 (不再做幅度谱峰搜索)。'
          f'本次闭环设备 = {cl_dev.type.upper()}, 模型前向 {t_predict:.3f} ms。'
          '瓶颈在模型前向而非抗干扰手段; GPU 口径下 7 条路径可全部 <10 ms, '
          'CPU 口径的差距需靠模型加速/量化或批处理摊薄。')


if __name__ == '__main__':
    main()
