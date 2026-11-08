"""目标③ 场景层: 按时隙推进, 为每条链路产出接收 IQ = 通信 + 多源干扰 + 噪声。

复用 `data_generation.InterferenceGenerator` 与 `anti_jamming.ber_eval` 的
OFDM 收发函数。每个活跃干扰源按各自的 JSR (由 channel.py 算好) 独立生成后
功率域叠加, 再按链路 SNR 加噪声 —— 与方案 §五 的多源叠加一致。
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_generation.interference_generator import (
    InterferenceGenerator, InterferenceParams,
)
from anti_jamming.ber_eval import gen_ofdm_tx, ofdm_demod, compute_ber

# 观测窗口时长 (s): 采样率 100MHz, 样本 4096 点
T_WINDOW = 4096 / 100e6

# 每类干扰的参数范围 —— 严格对齐 data_generation/dataset_builder.py 的
# type_param_ranges, 保证集群里的干扰"在模型训练分布内", 识别率有真实起伏。
_RANGES = {
    0: dict(cf=(-40e6, 40e6), bw=(1e6, 15e6), num_tones=(2, 8), tone_spacing=(0.5e6, 5e6)),
    1: dict(cf=(-40e6, 40e6), bw=(0.5e6, 5e6)),
    2: dict(cf=(-20e6, 20e6), bw=(20e6, 80e6)),
    3: dict(cf=(-30e6, 30e6), bw=(2e6, 20e6), sweep_factor=(1.0, 2.0)),
    4: dict(cf=(-40e6, 40e6), bw=(5e6, 30e6), comb_teeth=(3, 10), tone_spacing=(1e6, 8e6)),
    5: dict(delay=(0.5e-6, 10e-6)),                     # 同频, cf=0, bw=comm_bw
    6: dict(cf=(15e6, 40e6), delay=(0.5e-6, 10e-6)),    # 搬频 ±, bw=comm_bw
}

# v2 多音配方的最小音间距 (2026-11-08): ~3 个 STFT bin (0.39 MHz/bin),
# 消除"7 条线挤进 1~2 个 bin 退化成窄带"的物理歧义。
MIN_TONE_SEP = 1.2e6


def jammer_params(jamming_type, jsr_db, comm_bw, seed=None, recipe='v1'):
    """按数据集参数范围随机采样, 为指定类型构造 InterferenceParams。

    Parameters
    ----------
    jamming_type : int (0~6)
    jsr_db : float, 该源在此链路的干信比 (dB)
    comm_bw : float, 通信带宽 (Hz), 转发类带宽取此值
    recipe : str, 'v1' = 原配方 (默认, 与冻结测试集完全一致);
             'v2' = 2026-11-08 多音增强配方 —— 音数扩到 2~12 并施加
             最小音间距约束 (已证伪, 见 v3);
             'v3' = 2026-11-08 修正配方 —— 最小音间距 1.2 MHz, 但音数
             仍锁 v1 的 2~7, 避免与梳状 (3~9 齿) 在音数上撞车。
             其余六类三种配方完全一致。
    """
    rng = np.random.default_rng(seed)
    t = int(jamming_type)
    R = _RANGES[t]

    if t == 0:
        bw0 = rng.uniform(*R['bw'])
        if recipe in ('v2', 'v3'):
            # 音数上限随带宽自适应: 保证 (n-1)*MIN_TONE_SEP 能装进带宽。
            # 小带宽自动退回少量音 (与冻结测试集的小带宽覆盖一致),
            # 大带宽才能抽到"清晰"多音。
            cap = max(2, int(bw0 / MIN_TONE_SEP) + 1)
            # v3 关键修正 (2026-11-08): 音数上限仍锁在 v1 的 2~7。
            # v2 把上限放到 12, 超过了梳状的齿数上限 9 (comb_teeth=(3,10)),
            # 模型于是学到"线多=多音", 把 8~9 齿的梳状整片吸进多音
            # (实测 梳状 0.7362, 其中 69/306 误判为多音)。锁回 2~7 后
            # 音数不再能单靠计数区分, 必须依赖间距的规则性 —— 这才是
            # 多音 (随机不等间距) 与梳状 (严格等间距) 的物理差别。
            hi = 13 if recipe == 'v2' else R['num_tones'][1]
            n = int(rng.integers(2, min(hi, cap + 1)))
            # 带宽装不下 1.2 MHz 间距时按比例收窄, 而不是退回无约束随机:
            # 后者会让两音落得比 1 个 STFT bin 还近, 又变回窄带。
            # 乘 0.9 留一点余量, 保证 (n-1)*sep 一定 < bw, 永不触发兜底分支。
            sep = min(MIN_TONE_SEP, 0.9 * bw0 / (n - 1)) if n > 1 else 0.0
        else:
            n = int(rng.integers(*R['num_tones']))
            sep = 0.0
        p = InterferenceParams(jamming_type=0, center_freq=rng.uniform(*R['cf']),
                               bandwidth=bw0,
                               num_tones=n,
                               tone_spacing=rng.uniform(*R['tone_spacing']),
                               min_tone_sep=sep,
                               jsr_db=jsr_db)
    elif t == 1:
        p = InterferenceParams(jamming_type=1, center_freq=rng.uniform(*R['cf']),
                               bandwidth=rng.uniform(*R['bw']), jsr_db=jsr_db)
    elif t == 2:
        p = InterferenceParams(jamming_type=2, center_freq=rng.uniform(*R['cf']),
                               bandwidth=rng.uniform(*R['bw']), jsr_db=jsr_db)
    elif t == 3:
        bw = rng.uniform(*R['bw'])
        p = InterferenceParams(jamming_type=3, center_freq=rng.uniform(*R['cf']),
                               bandwidth=bw,
                               sweep_rate=rng.uniform(*R['sweep_factor']) * bw / T_WINDOW,
                               jsr_db=jsr_db)
    elif t == 4:
        p = InterferenceParams(jamming_type=4, center_freq=rng.uniform(*R['cf']),
                               bandwidth=rng.uniform(*R['bw']),
                               comb_teeth=int(rng.integers(*R['comb_teeth'])),
                               tone_spacing=rng.uniform(*R['tone_spacing']),
                               jsr_db=jsr_db)
    elif t == 5:
        p = InterferenceParams(jamming_type=5, center_freq=0.0, bandwidth=comm_bw,
                               repeater_delay=rng.uniform(*R['delay']), jsr_db=jsr_db)
    else:  # t == 6
        sign = rng.choice([-1.0, 1.0])
        p = InterferenceParams(jamming_type=6, center_freq=sign * rng.uniform(*R['cf']),
                               bandwidth=comm_bw,
                               repeater_delay=rng.uniform(*R['delay']), jsr_db=jsr_db)
    return p


def gen_one_link(gen, link, topo, seed=None, max_sources=None):
    """为一个节点链路生成一条完整样本 (通信/干扰/噪声分开)。

    Parameters
    ----------
    max_sources : int or None
        最多叠加的活跃源数 (L1 单源基线传 1; L2/L3 传 None 即全叠)。

    Returns
    -------
    dict:
        rx(2,N) / comm / jam / noise / tx_syms / ofdm_active_idx / n_symbols
        dominant_type / dominant_cf / dominant_bw / dominant_sr :
            最强活跃源的类型与真实参数 (oracle 路由与"真实主干扰类型"评估用)
    """
    comm, tx_syms, active_idx, n_symbols = gen_ofdm_tx(gen)

    act = link['active_idx']
    if max_sources is not None:
        act = act[:max_sources]

    # 一次性生成各活跃源参数, 保证"真实值"与叠加波形严格一致
    jam_params = []
    for a in act:
        t = int(topo['jammer_types'][a])
        jsr = float(link['jsr_db'][a])
        jam_params.append(jammer_params(t, jsr, gen.comm_bandwidth, seed=seed))

    jam_total = np.zeros(len(comm), dtype=np.complex128)
    for p in jam_params:
        jam_total += gen.generate_jamming(p, comm)

    noise_power = np.mean(np.abs(comm) ** 2) / (10 ** (link['snr_db'] / 10))
    noise = np.sqrt(noise_power / 2) * (
        np.random.randn(len(comm)) + 1j * np.random.randn(len(comm)))
    rx = comm + jam_total + noise

    dom = jam_params[0] if jam_params else None
    dominant_type = int(topo['jammer_types'][act[0]]) if len(act) > 0 else -1

    return {
        'node_idx': link['node_idx'],
        'head_idx': link['head_idx'],
        'snr_db': link['snr_db'],
        'jsr_db': link['jsr_db'],
        'active_idx': act,
        'rx': np.stack([rx.real, rx.imag]).astype(np.float32),
        'comm': comm,
        'jam': jam_total.astype(np.complex64),
        'noise': noise.astype(np.complex64),
        'tx_syms': tx_syms,
        'ofdm_active_idx': active_idx,
        'n_symbols': n_symbols,
        'dominant_type': dominant_type,
        'dominant_cf': dom.center_freq if dom else 0.0,
        'dominant_bw': dom.bandwidth if dom else 0.0,
        'dominant_sr': dom.sweep_rate if dom else 0.0,
    }
