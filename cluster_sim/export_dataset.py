"""目标③ 多源训练集生成：1~3 个干扰源叠加 + 多标签标注。

设计要点
--------
1. **分布对齐原数据集**：SNR ∈ [−10, 30] dB、每源 JSR ∈ [−10, 20] dB，
   与 `data/interference_dataset` 的取值一致（分层评估的分档边界就是这两个范围）。
2. **不做功率归一**：我们的 `TransformSpectrogram(spec_mode='log_std')` 对 dB 幅度做
   **逐样本标准化** —— 信号整体缩放会在减均值那一步被消掉，所以先做 RMS 归一属于
   无操作（方案 §3.2 抄自刘佳楠，对他们的 raw 输入才有意义）。这里省略，避免改动输入分布。
3. **多标签**：7 维 0/1，第 k 位 = 1 表示第 k 类干扰存在。同源类型不重复
   （对应集群里 7 个干扰机各一类）。
4. **回归标签 = 最强源**：cf / bw / sr 取 JSR 最大那个源的真实参数。
   同时记录 `jsr_gap`（最强 − 次强），供后续分析"识别率 vs 源间功率差"。

Usage
-----
    # pilot（默认 300 条，先验证流水线）
    python cluster_sim/export_dataset.py --per_tier 100 --out data/multi_pilot.pt

    # 全量（方案 §3.2：每档 3500，共 10500）
    python cluster_sim/export_dataset.py --per_tier 3500 --out data/multi_specs.pt
"""
import argparse
import os
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_generation.interference_generator import InterferenceGenerator
from dataset import TransformSpectrogram
from anti_jamming.ber_eval import gen_ofdm_tx
from cluster_sim.scene import jammer_params

FS = 100e6
N_SAMP = 4096
N_TYPES = 7

SNR_RANGE = (-10.0, 30.0)      # 对齐原数据集
JSR_RANGE = (-10.0, 20.0)      # 主瓣源 JSR 范围（与场景一致）


def gen_one_sample(gen, n_sources, rng, beam=False, gap_range=(20.0, 35.0),
                   recipe='v1'):
    """生成一条多源叠加样本。

    Parameters
    ----------
    beam : bool
        False = 旧口径: 每源 JSR 独立均匀采样 → 源间功率差小 (gap 中位 ~3 dB)。
        True  = **定向波束口径 (10-23 实测定标)**: 模拟"每节点 1 个主瓣源 +
        其余走旁瓣"的场景 —— 主瓣源 JSR ~ U(−10, 20)，每个旁瓣源的 JSR =
        主瓣 JSR − gap_i，gap_i ~ U(gap_range)。
        gap_range 默认 (20, 35) dB，对应场景实测分布
        （旁瓣 −25 dB + 几何差，gap 中位 28.8 dB，见方案 §2.3）。
        这样最强源必为主瓣源，训练分布与名义场景一致（训练域匹配）。
    gap_range : tuple
        beam 模式下旁瓣源相对主瓣源的功率差范围 (dB)。

    Returns
    -------
    rx : np.ndarray (2, N) float32
    multi_label : np.ndarray (7,) float32
    dom : dict  最强源的 type / cf / bw / sr / jsr
    info : dict n_sources / snr / jsr_total / jsr_gap
    """
    comm, _tx_syms, _act, _nsym = gen_ofdm_tx(gen)

    # 类型不重复采样（集群里 7 个干扰机各一类）
    types = rng.choice(N_TYPES, size=n_sources, replace=False)
    if beam:
        # 主瓣源(第 0 个) JSR 均匀; 旁瓣源按 gap 递减 → 最强源必为主瓣源
        jsr_main = float(rng.uniform(*JSR_RANGE))
        gaps = rng.uniform(gap_range[0], gap_range[1], size=n_sources - 1)
        jsrs = np.concatenate([[jsr_main], jsr_main - gaps])
    else:
        jsrs = rng.uniform(*JSR_RANGE, size=n_sources)

    # 每源参数用派生 seed 生成: jammer_params 内部是 default_rng(seed),
    # 传 None 会走操作系统熵 → 完全绕开全局种子, 数据不可复现。
    params = [jammer_params(int(t), float(j), gen.comm_bandwidth,
                            seed=int(rng.integers(0, 2 ** 31 - 1)),
                            recipe=recipe)
              for t, j in zip(types, jsrs)]

    jam_total = np.zeros(len(comm), dtype=np.complex128)
    for p in params:
        jam_total += gen.generate_jamming(p, comm)

    snr_db = float(rng.uniform(*SNR_RANGE))
    noise_power = np.mean(np.abs(comm) ** 2) / (10 ** (snr_db / 10.0))
    noise = np.sqrt(noise_power / 2.0) * (
        rng.standard_normal(len(comm)) + 1j * rng.standard_normal(len(comm)))
    rx = comm + jam_total + noise

    # 最强源 = JSR 最大者；jsrs 可能有并列, 用 argsort 稳定取第一个
    order = np.argsort(jsrs)[::-1]
    k0 = int(order[0])
    dom_p = params[k0]

    multi_label = np.zeros(N_TYPES, dtype=np.float32)
    multi_label[types] = 1.0

    jsr_sorted = np.sort(jsrs)[::-1]
    gap = float(jsr_sorted[0] - jsr_sorted[1]) if n_sources > 1 else 99.0

    jam_power = np.mean(np.abs(jam_total) ** 2)
    comm_power = np.mean(np.abs(comm) ** 2)
    jsr_total = 10.0 * np.log10(jam_power / max(comm_power, 1e-30))

    dom = dict(
        dom_type=int(types[k0]),
        dom_cf=float(dom_p.center_freq),
        dom_bw=float(dom_p.bandwidth),
        dom_sr=float(dom_p.sweep_rate),
        dom_jsr=float(jsrs[k0]),
    )
    info = dict(n_sources=int(n_sources), snr_db=snr_db,
                jsr_total=float(jsr_total), jsr_gap=gap)
    return np.stack([rx.real, rx.imag]).astype(np.float32), multi_label, dom, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=str, default='data/multi_specs.pt')
    ap.add_argument('--per_tier', type=int, default=3500,
                    help='每个源数档(1/2/3源)各生成多少条')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n_fft', type=int, default=256)
    ap.add_argument('--hop', type=int, default=0,
                    help='STFT 帧移。0 = 按 n_fft//4 自动取 (256→64, 512→128)，'
                         '与推理端 run_cluster/measure_latency 的口径一致')
    ap.add_argument('--beam', action='store_true',
                    help='定向波束口径 (10-23 定标): 主瓣源 + 旁瓣源(gap 20~35 dB), '
                         '与名义场景一致。不加则旧口径(均匀随机 JSR, 作对照/压力数据)')
    ap.add_argument('--gap_min', type=float, default=20.0,
                    help='beam 模式: 旁瓣源相对主瓣源的最小功率差 (dB)')
    ap.add_argument('--gap_max', type=float, default=35.0,
                    help='beam 模式: 旁瓣源相对主瓣源的最大功率差 (dB)')
    ap.add_argument('--recipe', choices=['v1', 'v2', 'v3'], default='v1',
                    help='v1 = 原配方 (默认, 与冻结测试集一致); '
                         'v2 = 多音增强 (音数 2~12 + 最小音间距 1.2 MHz), '
                         '已证伪: 音数超过梳状齿数上限会吞掉梳状; '
                         'v3 = 修正版 (最小音间距 1.2 MHz, 但音数锁 2~7) '
                         '(2026-11-08)')
    args = ap.parse_args()

    # 2026-11-08: 波形级随机 (音位置/相位/OFDM 比特) 走全局 np.random,
    # 此前从未播种 → 同一个 --seed 重建出的数据集参数分布相同但波形全不同。
    # 这里补上播种, 使**新生成**的数据集可逐比特复现。
    # (注意: 已有的 multi_specs_beam.pt 是未播种时生成的, 无法复现, 只能当冻结集保留)
    np.random.seed(args.seed)

    rng = np.random.default_rng(args.seed)
    hop = args.hop if args.hop > 0 else args.n_fft // 4
    gen = InterferenceGenerator(sample_rate=FS, signal_length=N_SAMP)
    transform = TransformSpectrogram(
        device=torch.device('cpu'), n_fft=args.n_fft, win_length=args.n_fft,
        hop_length=hop, spec_mode='log_std')
    print(f'STFT: n_fft={args.n_fft}, hop={hop}')

    specs, mlabels = [], []
    d_type, d_bw, d_cf, d_sr, d_jsr = [], [], [], [], []
    n_src, snrs, jsr_tot, jsr_gap = [], [], [], []

    total = args.per_tier * 3
    with tqdm(total=total, desc='生成多源样本') as pbar:
        for n_sources in (1, 2, 3):
            for _ in range(args.per_tier):
                rx, ml, dom, info = gen_one_sample(
                    gen, n_sources, rng, beam=args.beam,
                    gap_range=(args.gap_min, args.gap_max),
                    recipe=args.recipe)
                with torch.no_grad():
                    spec = transform(torch.from_numpy(rx))
                specs.append(spec)
                mlabels.append(torch.from_numpy(ml))
                d_type.append(dom['dom_type'])
                d_cf.append(dom['dom_cf'])
                d_bw.append(dom['dom_bw'])
                d_sr.append(dom['dom_sr'])
                d_jsr.append(dom['dom_jsr'])
                n_src.append(info['n_sources'])
                snrs.append(info['snr_db'])
                jsr_tot.append(info['jsr_total'])
                jsr_gap.append(info['jsr_gap'])
                pbar.update(1)

    out = {
        # 与原 specs.pt 同名同义的键（train_v2.py 直接可读）
        'spec': torch.stack(specs),
        'type': torch.tensor(d_type, dtype=torch.long),          # = 最强源类别
        'bandwidth': torch.tensor(d_bw, dtype=torch.float32),    # = 最强源带宽
        'center_freq': torch.tensor(d_cf, dtype=torch.float32),  # = 最强源中心频率
        'sweep_rate': torch.tensor(d_sr, dtype=torch.float32),   # = 最强源扫频速率
        'jsr': torch.tensor(d_jsr, dtype=torch.float32),         # = 最强源 JSR
        'snr': torch.tensor(snrs, dtype=torch.float32),
        # 多源专用
        'multi_label': torch.stack(mlabels),
        'n_sources': torch.tensor(n_src, dtype=torch.long),
        'jsr_total': torch.tensor(jsr_tot, dtype=torch.float32),
        'jsr_gap': torch.tensor(jsr_gap, dtype=torch.float32),
    }
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    torch.save(out, args.out)

    print(f'\n已保存 {len(specs)} 条 -> {args.out}')
    print(f'  spec 形状      {tuple(out["spec"].shape)}')
    print(f'  multi_label    {tuple(out["multi_label"].shape)}')
    ns = out['n_sources'].numpy()
    print(f'  源数分布       1源 {int((ns==1).sum())} / '
          f'2源 {int((ns==2).sum())} / 3源 {int((ns==3).sum())}')
    print(f'  SNR 范围       {out["snr"].min():.1f} ~ {out["snr"].max():.1f} dB')
    print(f'  最强源JSR范围  {out["jsr"].min():.1f} ~ {out["jsr"].max():.1f} dB')
    g2 = out['jsr_gap'].numpy()[ns > 1]
    if len(g2):
        print(f'  源间功率差     中位数 {np.median(g2):.1f} dB '
              f'(仅多源样本, 越小越难)')


if __name__ == '__main__':
    main()
