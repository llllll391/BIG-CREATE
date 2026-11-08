"""
BER 误码率评估 (目标②的通信质量量化)

把 demo.py / demo_closed_loop.py 里的"抑制了多少 dB"升级成
"通信误码率 (BER) 从多少降到多少" —— 这才是抗干扰方案对通信链路
实际收益的直接度量。

三条链路在同一干扰 + 噪声下对比:
  1. 无抗干扰    : 直接解调受扰信号 rx = comm + jam + noise      → BER 高
  2. 闭环抗干扰  : 模型识别干扰 → 自动陷波 → 解调               → BER 低
  3. 无干扰上界  : 只加噪声不加干扰 rx = comm + noise            → 理论地板

SNR / JSR 约定 (这里采用更标准的定义, 与 demo.py 的 add_awgn 不同):
  噪声功率以"通信信号功率"为基准 (热噪声地板与干扰机无关);
  干扰功率以 JSR(干信比)为基准:
      noise_power = P_comm / 10^(SNR/10)
      jam_power   = P_comm * 10^(JSR/10)

为什么要有 ADC 饱和模型 (--fullscale):
  线性 OFDM 接收机 (FFT 解调) 天然把带外干扰拒掉, 此时频域陷波对误码率
  没有收益 (带外干扰不伤 BER, 带内干扰又陷不掉)。频域陷波真正的作用是
  保护接收机前端动态范围: 强干扰(即使带外)会饱和 ADC, 非线性的硬限幅把
  干扰能量"扩散"回带内, 抬升误码率。故闭环里"陷波在数字化前抑制干扰"。
  设 --fullscale 0 可关掉饱和模型, 复现纯线性接收机的结果。

通信链路与 data_generation 完全一致: OFDM, 512 点 IFFT, 52 有效子载波
(QPSK), CP=128, 每样本 4096 点 → 6 个完整 OFDM 符号 = 624 bit。

Usage:
    python anti_jamming/ber_eval.py [--trials 200] [--snr 20] [--jsr 15]
                                    [--fullscale 3.0] [--seed 42]
"""
import argparse
import os
import sys

# Windows 控制台默认 GBK 会乱码, 强制 UTF-8 输出
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_generation.interference_generator import (
    InterferenceGenerator, InterferenceParams,
)
from dataset import TransformSpectrogram
from anti_jamming.strategy_router import mitigate, strategy_name
from anti_jamming.freq_hopping import freq_hopping_apply
from anti_jamming.demo_closed_loop import load_model, predict

JAMMING_NAMES = ['多音', '窄带', '宽带', '扫频', '梳状', '直接转发', '调制转发']

# 干扰类型 → 抗干扰手段 (目标②的策略决策层)
# 路由逻辑已独立到 anti_jamming/strategy_router.py, 与 demo_closed_loop.py 共用,
# 保证"演示脚本走的路径" = "主评估走的路径"。
#   type 5 直接转发同频重叠 → 转发信道均衡抵消 (ICS)
#   type 3 线性扫频扫过通信频段 → FRFT 域窄陷波
#   type 2 宽带横跨通信带   → 频率跳变 (传输策略, 收发双方跳干净子带, 见 freq_hopping.py)
#   其余 → 频域陷波
# 注意: type 2 跳频是"传输策略", 不是接收端后处理, 故在本脚本的发射端/接收端
# 单独实现 (见下方 route_type == 2 分支), 而非走 strategy_router.mitigate()。


def gen_ofdm_tx(gen: InterferenceGenerator):
    """生成 OFDM 通信信号并返回发送的 QPSK 符号 (用于解调比对)。

    与 InterferenceGenerator._gen_ofdm 的波形完全一致, 只是额外把每个
    子载波上的 QPSK 符号记下来, 供接收端解调后计算 BER。
    """
    n_fft = gen.OFDM_NFFT
    n_active = gen.OFDM_N_ACTIVE
    cp_len = gen.OFDM_CP_LEN

    active_idx = (np.concatenate([
        np.arange(-n_active // 2, 0),        # -26 ... -1
        np.arange(1, n_active // 2 + 1),     # 1 ... 26
    ])) % n_fft

    sym_len = n_fft + cp_len
    n_symbols = max(1, gen.signal_length // sym_len)

    parts = []
    tx_symbols = []
    for _ in range(n_symbols):
        # 2 bit/子载波 → QPSK: bit0 → Re ∈ {+1,-1}, bit1 → Im ∈ {+1,-1}
        bits = np.random.randint(0, 2, size=(n_active, 2))
        sym = ((1.0 - 2.0 * bits[:, 0]) + 1j * (1.0 - 2.0 * bits[:, 1])) / np.sqrt(2)

        X = np.zeros(n_fft, dtype=np.complex128)
        X[active_idx] = sym
        ofdm = np.fft.ifft(X)
        ofdm = ofdm / np.sqrt(np.mean(np.abs(ofdm) ** 2))   # 单位 RMS (与 _gen_ofdm 一致)

        cp = ofdm[-cp_len:]
        parts.append(np.concatenate([cp, ofdm]))
        tx_symbols.append(sym)

    sig = np.concatenate(parts)
    if len(sig) < gen.signal_length:
        sig = np.pad(sig, (0, gen.signal_length - len(sig)))
    else:
        sig = sig[:gen.signal_length]

    return sig.astype(np.complex64), np.asarray(tx_symbols), active_idx, n_symbols


def ofdm_demod(rx, gen: InterferenceGenerator, active_idx, n_symbols):
    """OFDM 解调: 去 CP → FFT → 取有效子载波符号。

    返回 (n_symbols, n_active) 的复符号。信道为 AWGN+干扰、无多径、无定时偏移,
    且发送端做的是单位 RMS 归一化(正实缩放), 因此硬判决只需比符号实/虚部正负。
    """
    n_fft = gen.OFDM_NFFT
    cp_len = gen.OFDM_CP_LEN
    sym_len = n_fft + cp_len

    rx_syms = []
    for i in range(n_symbols):
        start = i * sym_len
        seg = rx[start + cp_len: start + cp_len + n_fft]
        Y = np.fft.fft(seg)
        rx_syms.append(Y[active_idx])
    return np.asarray(rx_syms)


def compute_ber(tx_symbols, rx_symbols):
    """QPSK 硬判决 BER: 实部/虚部正负各 1 bit。返回 (错误 bit 数, 总 bit 数)。"""
    err = int(np.sum((tx_symbols.real < 0) != (rx_symbols.real < 0))
              + np.sum((tx_symbols.imag < 0) != (rx_symbols.imag < 0)))
    total = tx_symbols.size * 2
    return err, total


def adc_saturate(sig, fullscale):
    """模拟 I/Q 两路 ADC 的硬限幅饱和 (非线性)。

    fullscale <= 0 时不做限幅, 等价于理想线性 ADC。强干扰(即使带外)会把
    复合信号推向饱和, 限幅产生的谐波/互调把干扰能量扩散进通信频段, 抬升 BER。
    """
    if fullscale is None or fullscale <= 0:
        return sig
    re = np.clip(sig.real, -fullscale, fullscale)
    im = np.clip(sig.imag, -fullscale, fullscale)
    return (re + 1j * im).astype(np.complex64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials', type=int, default=200, help='Monte Carlo 次数')
    ap.add_argument('--snr', type=float, default=20.0, help='信噪比 dB (噪声以通信功率为基准)')
    ap.add_argument('--jsr', type=float, default=15.0, help='干信比 dB')
    ap.add_argument('--fullscale', type=float, default=3.0,
                    help='ADC 满量程 (相对通信 RMS=1); <=0 表示理想线性 ADC')
    ap.add_argument('--router', choices=['model', 'oracle'], default='model',
                    help='策略路由依据: model=用模型预测的类型(真实闭环); '
                         'oracle=用真实类型(策略层性能上界)')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    fs = 100e6
    n = 4096
    gen = InterferenceGenerator(sample_rate=fs, signal_length=n)
    model = load_model()
    n_fft = getattr(model, 'cf_n_fft', 256)
    transform = TransformSpectrogram(
        device=torch.device('cpu'), n_fft=n_fft, win_length=n_fft,
        hop_length=n_fft // 4, spec_mode='log_std')
    print(f'模型: best_model_small_v2.pt (n_fft={n_fft})')

    cases = [
        ('多音',   InterferenceParams(jamming_type=0, center_freq=20e6,  bandwidth=10e6, num_tones=5)),
        ('窄带',   InterferenceParams(jamming_type=1, center_freq=-25e6, bandwidth=3e6)),
        ('宽带',   InterferenceParams(jamming_type=2, center_freq=-10e6, bandwidth=60e6)),
        ('扫频',   InterferenceParams(jamming_type=3, center_freq=0.0,   bandwidth=20e6, sweep_rate=4.88e11)),  # 20MHz/40.96µs≈4.88e11 Hz/s
        ('梳状',   InterferenceParams(jamming_type=4, center_freq=18e6,  bandwidth=20e6, comb_teeth=6, tone_spacing=4e6)),
        ('直接转发', InterferenceParams(jamming_type=5, center_freq=0.0,   bandwidth=gen.comm_bandwidth, repeater_delay=2e-6)),
        ('调制转发', InterferenceParams(jamming_type=6, center_freq=30e6,  bandwidth=gen.comm_bandwidth, repeater_delay=2e-6)),
    ]

    print(f'SNR={args.snr}dB, JSR={args.jsr}dB, 每类型 {args.trials} 次 MC '
          f'({args.trials * 624} bit), 通信带宽≈{gen.comm_bandwidth/1e6:.1f}MHz')
    print(f'策略路由 = {args.router}'
          + ('  (用模型预测类型选手段, 真实闭环)'
             if args.router == 'model' else
             '  (用真实类型选手段, 只看策略层性能上界)'))
    print(f'{"干扰类型":<8} {"BER 无抗干扰":>14} {"BER 闭环抗干扰":>15} '
          f'{"BER 无干扰上界":>15} {"改善倍数":>10} {"识别准确率":>10}')
    print('-' * 84)

    for name, p in cases:
        p.jsr_db = args.jsr

        err_no = err_anti = err_clean = 0
        total = 0
        hit = 0

        for _ in range(args.trials):
            comm, tx_syms, active_idx, n_syms = gen_ofdm_tx(gen)
            p_comm = np.mean(np.abs(comm) ** 2)

            jam = gen.generate_jamming(p, comm)                    # 已按 JSR 相对 comm 缩放

            noise_power = p_comm / (10 ** (args.snr / 10))
            noise = np.sqrt(noise_power / 2) * (
                np.random.randn(n) + 1j * np.random.randn(n))

            rx = comm + jam + noise                                # 受扰信号(空中)
            rx_clean = comm + noise                                # 无干扰上界

            # ① 无抗干扰: 直接进 ADC(可能饱和) → 解调
            rx_syms = ofdm_demod(adc_saturate(rx, args.fullscale), gen, active_idx, n_syms)
            e, tot = compute_ber(tx_syms, rx_syms)
            err_no += e
            total += tot

            # ② 闭环抗干扰: 模型识别 → 策略路由选手段 → ADC → 解调
            type_pred, cf_pred, bw_pred, sr_pred = predict(
                model, transform, np.stack([rx.real, rx.imag]).astype(np.float32))
            hit += int(type_pred == p.jamming_type)
            route_type = p.jamming_type if args.router == 'oracle' else type_pred
            bw_use = float(np.clip(bw_pred, 0.5e6, 80e6))

            if route_type == 2:
                # 宽带 → 频率跳变 (传输策略): 发射端上变频到干净子带,
                # 接收端下变频 + 带选滤波, 把带外宽带干扰拒之 ADC 之前。
                # oracle 路由用真实干扰位置选干净子带(策略上界), model 用模型回归值。
                cf_hop = p.center_freq if args.router == 'oracle' else cf_pred
                bw_hop = p.bandwidth if args.router == 'oracle' else bw_use
                rx_after, _, _ = freq_hopping_apply(
                    comm, jam, noise, cf_hop, bw_hop, fs, gen.t)
            else:
                rx_after = mitigate(rx, fs, route_type, cf_pred, bw_use, sr_pred)

            rx_syms = ofdm_demod(adc_saturate(rx_after, args.fullscale), gen, active_idx, n_syms)
            e, _ = compute_ber(tx_syms, rx_syms)
            err_anti += e

            # ③ 无干扰上界: 干净信号直接进 ADC → 解调
            rx_syms = ofdm_demod(adc_saturate(rx_clean, args.fullscale), gen, active_idx, n_syms)
            e, _ = compute_ber(tx_syms, rx_syms)
            err_clean += e

        ber_no = err_no / total
        ber_anti = err_anti / total
        ber_clean = err_clean / total
        gain = '∞' if ber_anti == 0 else f'{ber_no / ber_anti:.1f}x'

        print(f'{name:<8} {ber_no:>14.2e} {ber_anti:>15.2e} '
              f'{ber_clean:>15.2e} {gain:>10} {hit/args.trials:>10.2f}')


if __name__ == '__main__':
    main()
