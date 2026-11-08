"""抗干扰增益曲线 (分工交付物: BER vs JSR 扫描) —— 报告第4章主图的数据源。

`协作规范.md` 给廖勇哲的分工原话: "5 种映射策略 + 抗干扰增益曲线"。
ber_eval.py 只能跑单个 JSR 点(默认 15 dB)出一张表, 本脚本把它扫成曲线:

    横轴 = JSR (干信比, -10 ~ +30 dB)
    纵轴 = BER (对数轴)
    每类干扰一个子图, 三条线:
      - 无抗干扰基线 (灰虚线): rx 直接进 ADC 解调
      - 闭环抗干扰-模型路由 (蓝实线): 模型识别类型+回归参数 → 策略路由 (真实系统)
      - 闭环抗干扰-oracle路由 (橙点线): 真实类型+真实参数 (策略层性能上界)

    ⚠️ oracle 语义: 本脚本的 oracle = 真类型 + 真参数 (与 cluster_sim 一致,
    是策略层的干净上界); ber_eval.py 的 oracle 只换类型、参数仍用模型值,
    两者数值不可直接互比 (ber_eval 那张表是单点旧口径)。

输出:
    anti_jamming/figs/gain_curve.png   2x4 子图 (7 类 + 图例面板)
    anti_jamming/figs/gain_curve.csv   原始数据 (utf-8-sig, Excel 直接开)

Usage:
    python anti_jamming/gain_curve.py [--trials 100] [--snr 20]
        [--jsrs -10,-5,0,5,10,15,20,25,30] [--fullscale 3.0] [--seed 42]

Runtime: 本机 CPU 约 3~6 分钟 (7 类 x 9 点 x 100 次 MC, 每次含一次模型前向)。
"""
import argparse
import csv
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

from data_generation.interference_generator import (
    InterferenceGenerator, InterferenceParams,
)
from dataset import TransformSpectrogram
from anti_jamming.strategy_router import mitigate, strategy_name
from anti_jamming.freq_hopping import freq_hopping_apply
from anti_jamming.demo_closed_loop import load_model, predict
from anti_jamming.ber_eval import gen_ofdm_tx, ofdm_demod, compute_ber, adc_saturate

JAMMING_NAMES = ['多音', '窄带', '宽带', '扫频', '梳状', '直接转发', '调制转发']
DEFAULT_JSRS = [-10, -5, 0, 5, 10, 15, 20, 25, 30]
BER_PLOT_FLOOR = 1e-7   # BER=0 时画在地板上 (CSV 里保留精确值 0)


def build_cases(gen: InterferenceGenerator):
    """7 类干扰的固定参数, 与 ber_eval.py 完全一致 (保证两张结果可对照)。"""
    return [
        InterferenceParams(jamming_type=0, center_freq=20e6, bandwidth=10e6, num_tones=5),
        InterferenceParams(jamming_type=1, center_freq=-25e6, bandwidth=3e6),
        InterferenceParams(jamming_type=2, center_freq=-10e6, bandwidth=60e6),
        InterferenceParams(jamming_type=3, center_freq=0.0, bandwidth=20e6,
                           sweep_rate=4.88e11),   # 20MHz/40.96us, 修正后的真扫频
        InterferenceParams(jamming_type=4, center_freq=18e6, bandwidth=20e6,
                           comb_teeth=6, tone_spacing=4e6),
        InterferenceParams(jamming_type=5, center_freq=0.0,
                           bandwidth=gen.comm_bandwidth, repeater_delay=2e-6),
        InterferenceParams(jamming_type=6, center_freq=30e6,
                           bandwidth=gen.comm_bandwidth, repeater_delay=2e-6),
    ]


def run_point(gen, model, transform, p, args, jsr, trials, seed):
    """一个 (类型, JSR) 格点: MC `trials` 次, 同时测三条线的累计误码。

    一次 MC 里生成一份样本, 复用同一份 rx 做三种处理 —— 三条线严格同场景可比。
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    n = gen.signal_length
    fs = gen.sample_rate
    p.jsr_db = jsr

    err_no = err_model = err_oracle = 0
    total = 0
    hit = 0

    for _ in range(trials):
        comm, tx_syms, active_idx, n_syms = gen_ofdm_tx(gen)
        p_comm = np.mean(np.abs(comm) ** 2)

        jam = gen.generate_jamming(p, comm)
        noise_power = p_comm / (10 ** (args.snr / 10))
        noise = np.sqrt(noise_power / 2) * (np.random.randn(n) + 1j * np.random.randn(n))
        rx = comm + jam + noise

        # ① 无抗干扰基线 (与路由无关, 两条闭环线共用它做分母)
        rx_syms = ofdm_demod(adc_saturate(rx, args.fullscale), gen, active_idx, n_syms)
        e, tot = compute_ber(tx_syms, rx_syms)
        err_no += e
        total += tot

        # 模型只前向一次, 两条闭环线共用识别结果
        type_pred, cf_pred, bw_pred, sr_pred = predict(
            model, transform, np.stack([rx.real, rx.imag]).astype(np.float32))
        hit += int(type_pred == p.jamming_type)
        bw_use = float(np.clip(bw_pred, 0.5e6, 80e6))

        # ② 闭环 - 模型路由 (真实系统: 预测类型 + 预测参数)
        if type_pred == 2:
            rx_m, _, _ = freq_hopping_apply(comm, jam, noise, cf_pred, bw_use, fs, gen.t)
        else:
            rx_m = mitigate(rx, fs, type_pred, cf_pred, bw_use, sr_pred)
        rx_syms = ofdm_demod(adc_saturate(rx_m, args.fullscale), gen, active_idx, n_syms)
        e, _ = compute_ber(tx_syms, rx_syms)
        err_model += e

        # ③ 闭环 - oracle 路由 (真类型 + 真参数 = 策略层上界)
        if p.jamming_type == 2:
            rx_o, _, _ = freq_hopping_apply(
                comm, jam, noise, p.center_freq, p.bandwidth, fs, gen.t)
        else:
            rx_o = mitigate(rx, fs, p.jamming_type,
                            p.center_freq, p.bandwidth, p.sweep_rate)
        rx_syms = ofdm_demod(adc_saturate(rx_o, args.fullscale), gen, active_idx, n_syms)
        e, _ = compute_ber(tx_syms, rx_syms)
        err_oracle += e

    return {
        'ber_no': err_no / total, 'ber_model': err_model / total,
        'ber_oracle': err_oracle / total, 'acc': hit / trials,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials', type=int, default=100, help='每个 (类型,JSR) 格点的 MC 次数')
    ap.add_argument('--snr', type=float, default=20.0)
    ap.add_argument('--jsrs', type=str,
                    default=','.join(str(x) for x in DEFAULT_JSRS),
                    help='逗号分隔的 JSR 列表 (dB)')
    ap.add_argument('--fullscale', type=float, default=3.0)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--outdir', default=None, help='默认 anti_jamming/figs/')
    args = ap.parse_args()

    jsrs = [float(x) for x in args.jsrs.split(',')]
    outdir = args.outdir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'figs')
    os.makedirs(outdir, exist_ok=True)

    fs = 100e6
    gen = InterferenceGenerator(sample_rate=fs, signal_length=4096)
    model = load_model()
    n_fft = getattr(model, 'cf_n_fft', 256)
    transform = TransformSpectrogram(
        device=torch.device('cpu'), n_fft=n_fft, win_length=n_fft,
        hop_length=n_fft // 4, spec_mode='log_std')

    cases = build_cases(gen)
    print(f'增益曲线: 7 类 x {len(jsrs)} 个 JSR 点 x {args.trials} MC, '
          f'SNR={args.snr} dB, ADC 满量程={args.fullscale}, seed={args.seed}')
    print(f'{"类型":<6} {"JSR":>5} {"BER基线":>11} {"BER模型":>11} '
          f'{"BERoracle":>11} {"识别acc":>8} {"耗时":>7}')
    print('-' * 70)

    t0 = time.time()
    rows = []
    for ti, p in enumerate(cases):
        for jsr in jsrs:
            tp = time.time()
            r = run_point(gen, model, transform, p, args, jsr, args.trials,
                          seed=args.seed * 100000 + ti * 1000 + int(jsr + 10) * 7)
            r.update(type_name=JAMMING_NAMES[ti], jsr=jsr,
                     strategy=strategy_name(p.jamming_type))
            rows.append(r)
            print(f'{r["type_name"]:<6} {jsr:>5.0f} {r["ber_no"]:>11.2e} '
                  f'{r["ber_model"]:>11.2e} {r["ber_oracle"]:>11.2e} '
                  f'{r["acc"]:>8.2f} {time.time() - tp:>6.1f}s')

    total_min = (time.time() - t0) / 60
    print(f'\n总耗时 {total_min:.1f} 分钟')

    # ---- CSV (utf-8-sig, Excel 双击直接开) ----
    csv_path = os.path.join(outdir, 'gain_curve.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['类型', '手段', 'JSR_dB', 'BER_无抗干扰', 'BER_模型闭环',
                    'BER_oracle上界', '识别准确率'])
        for r in rows:
            w.writerow([r['type_name'], r['strategy'], f'{r["jsr"]:.0f}',
                        f'{r["ber_no"]:.6e}', f'{r["ber_model"]:.6e}',
                        f'{r["ber_oracle"]:.6e}', f'{r["acc"]:.4f}'])
    print(f'CSV 已保存: {csv_path}')

    # ---- PNG (2x4: 7 类子图 + 图例面板) ----
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    for ti in range(7):
        ax = axes[ti // 4][ti % 4]
        pts = [r for r in rows if r['type_name'] == JAMMING_NAMES[ti]]
        xs = [r['jsr'] for r in pts]

        def cl(v):
            return max(v, BER_PLOT_FLOOR)

        ax.semilogy(xs, [cl(r['ber_no']) for r in pts], '--', c='gray',
                    marker='.', label='无抗干扰')
        ax.semilogy(xs, [cl(r['ber_model']) for r in pts], '-', c='tab:blue',
                    marker='o', ms=4, label='闭环(模型)')
        ax.semilogy(xs, [cl(r['ber_oracle']) for r in pts], ':', c='tab:orange',
                    marker='s', ms=4, label='闭环(oracle)')
        ax.axhline(1e-3, c='red', lw=0.8, alpha=0.6)
        ax.set_title(f'{JAMMING_NAMES[ti]} → {pts[0]["strategy"]}', fontsize=11)
        ax.set_xlabel('JSR (dB)')
        ax.set_ylabel('BER')
        ax.set_ylim(BER_PLOT_FLOOR, 1.1)
        ax.grid(True, which='both', alpha=0.25)
        # 识别率放子图标题下方, 一眼看到"哪段是识别掉的锅"
        ax.text(0.02, 0.02,
                f"识别率 {min(r['acc'] for r in pts):.2f}~{max(r['acc'] for r in pts):.2f}",
                transform=ax.transAxes, fontsize=8, c='dimgray')

    # 第 8 格: 图例 + 说明
    lax = axes[1][3]
    lax.axis('off')
    lax.set_title('图例', fontsize=11)
    lines = [
        ('灰虚线  无抗干扰基线', 'gray'),
        ('蓝实线  闭环·模型路由 (真实系统)', 'tab:blue'),
        ('橙点线  闭环·oracle (策略层上界)', 'tab:orange'),
        ('红横线  BER=1e-3 中断门限', 'red'),
    ]
    for i, (txt, c) in enumerate(lines):
        lax.text(0.05, 0.85 - i * 0.14, txt, fontsize=10, color=c,
                 transform=lax.transAxes)
    lax.text(0.05, 0.22,
             f'SNR=20dB, {args.trials} 次 MC/点\n'
             f'BER=0 的点画在 1e-7 地板\n'
             f'(CSV 中保留精确值)',
             fontsize=9, color='dimgray', transform=lax.transAxes)

    fig.suptitle(f'抗干扰增益曲线: BER vs JSR (7 类干扰, SNR={args.snr:.0f} dB, '
                 f'{args.trials} MC/点, seed={args.seed})', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    png_path = os.path.join(outdir, 'gain_curve.png')
    fig.savefig(png_path, dpi=150, bbox_inches='tight')
    print(f'图已保存: {png_path}')


if __name__ == '__main__':
    main()
