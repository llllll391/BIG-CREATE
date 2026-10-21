"""
频率跳变抗宽带干扰 (Frequency Hopping against Wideband Jamming)

对应定级报告承诺: 二阶段 "宽带 → 动态跳频通信（按估计带宽选干净频段）"

==================================================================
一、为什么频域陷波对宽带无效 (BER 只改善 1.0x)
==================================================================
宽带/阻塞干扰 (type 2) 带宽 60 MHz, 通信 OFDM 只有 ~10.16 MHz 且固定在一个
频段 (DC 附近)。干扰完全覆盖通信频段: 陷波若挖掉干扰, 通信信号也一起被挖掉
(保护带内不陷波 → 干扰原样残留)。故频域不可分, 是陷波的"物理边界"。

==================================================================
二、本方案: 频率跳变 (收发双方在 N=8 个子带间跳变)
==================================================================
核心思想不是"消干扰", 而是"躲干扰": 通信收发双方约定在 N=8 个子带间跳变,
接收端根据模型估计的干扰中心频率/带宽, 选择**不在干扰覆盖范围内**的"干净子带",
双方跳到该子带通信。

与陷波/ICS/FRFT 的本质区别:
  跳频是**传输策略**(收发双方一起跳), 不是接收端的后处理手段。
  所以本模块提供的是 tx(发射上变频) / rx(接收下变频 + 带选滤波) 一对函数,
  由 ber_eval.py 在"生成 rx"这一层调用, 而非在 mitigate() 里后处理。

增益来源:
  1. 只要宽带干扰没铺满整个可用带宽, 就存在干净子带。
     60 MHz 干扰只占 100 MHz 奈奎斯特带的 60%, 故存在干净子带。
  2. 接收端前端带通滤波器只让当前子带通过, 把带外宽带干扰拒之门外
     (与陷波"数字化前抑制干扰"同一思路), 保护 ADC 动态范围。

==================================================================
三、关键工程点
==================================================================
1. 干净子带选择依赖模型回归的干扰中心频率/带宽。带宽估计偏小会误选到
   实际被干扰覆盖的子带, 故选择时留 guard_ratio 余量 (默认 1.2)。
2. 接收端带选滤波 (下变频后低通) 必须放在 ADC 之前, 否则带外宽带干扰
   仍会饱和 ADC, 非线性扩散回通信频段, 抵消跳频增益。

中断率口径 (见 _demo 与交接说明):
  - 固定频段(不跳变): 干扰必然覆盖通信 → 中断率 100%。
  - 随机跳变(不选干净子带): 中断率 = 被干扰覆盖的子带占比, 60 MHz 干扰
    覆盖 8 个子带中的约 6 个 → ~60~75%。
  - 选干净子带(本方案): 中断率 → 0 (只要存在干净子带)。
"""
import numpy as np

# 通信信号占用带宽, 与 data_generation/interference_generator.py 一致
COMM_BANDWIDTH = 52 * 100e6 / 512

# 跳变子带数
N_HOP = 8


def hop_subbands(fs, n_hop=N_HOP, comm_bw=COMM_BANDWIDTH):
    """返回 n_hop 个子带中心频率 (Hz), 均匀铺满奈奎斯特带, 留半个子带宽度的边距。"""
    half_bw = comm_bw / 2.0
    usable = fs / 2.0 - half_bw
    return np.linspace(-usable, usable, n_hop)


def subband_overlap(center, comm_bw, cf_jam, bw_jam, guard_ratio=1.2):
    """子带 [center±comm_bw/2] 与干扰 [cf_jam±guard_ratio·bw_jam/2] 的重叠宽度 (Hz)。

    重叠 > 0 表示该子带被干扰覆盖(至少部分), 重叠 == 0 表示完全干净。
    """
    sub_lo = center - comm_bw / 2.0
    sub_hi = center + comm_bw / 2.0
    jam_half = bw_jam * guard_ratio / 2.0
    jam_lo = cf_jam - jam_half
    jam_hi = cf_jam + jam_half
    return max(0.0, min(sub_hi, jam_hi) - max(sub_lo, jam_lo))


def choose_clean_band(cf_jam, bw_jam, fs, n_hop=N_HOP, comm_bw=COMM_BANDWIDTH,
                      guard_ratio=1.2):
    """选择不被干扰覆盖的干净子带中心频率 (Hz)。

    遍历 n_hop 个子带, 返回 (center, overlap): 与干扰重叠最小者的中心频率与重叠宽度。
    overlap == 0 表示找到完全干净的子带; overlap > 0 表示干扰铺满了所有子带
    (无干净频段), 调用方应放弃跳频、退回原信号。
    """
    centers = hop_subbands(fs, n_hop, comm_bw)
    best_center = float(centers[0])
    best_overlap = np.inf
    best_dist = -1.0
    for c in centers:
        ov = subband_overlap(float(c), comm_bw, cf_jam, bw_jam, guard_ratio)
        # 下变频后干扰落在 cf_jam - f_hop 处, 离 DC 越远泄漏越小。
        # 故优先重叠最小; 重叠相同时选离干扰中心最远的子带。
        dist = abs(float(c) - cf_jam)
        if (ov < best_overlap - 1e-12
                or (abs(ov - best_overlap) <= 1e-12 and dist > best_dist)):
            best_overlap = ov
            best_center = float(c)
            best_dist = dist
    return best_center, float(best_overlap)


def interruption_rate(cf_jam, bw_jam, fs, n_hop=N_HOP, comm_bw=COMM_BANDWIDTH,
                      guard_ratio=1.2):
    """随机跳变下的期望中断率 = 被干扰覆盖(有重叠)的子带数 / 总子带数。"""
    centers = hop_subbands(fs, n_hop, comm_bw)
    hit = sum(1 for c in centers
              if subband_overlap(float(c), comm_bw, cf_jam, bw_jam, guard_ratio) > 0)
    return hit / n_hop


def hop_tx(comm, f_hop, t):
    """发射端上变频: 把基带通信信号搬到子带中心 f_hop。"""
    return (comm * np.exp(1j * 2.0 * np.pi * f_hop * t)).astype(np.complex64)


def hop_rx(rx, f_hop, t, fs, comm_bw=COMM_BANDWIDTH, rolloff=0.3):
    """接收端: 下变频回基带 + 带选低通滤波 (前端滤波器, 拒掉带外宽带干扰)。

    下变频后通信信号回到 DC, 带外宽带干扰被移到远离 DC 的位置;
    带选低通只保留 DC ± comm_bw/2, 把带外干扰拒之 ADC 之前。
    """
    rx_base = rx * np.exp(-1j * 2.0 * np.pi * f_hop * t)

    n = len(rx_base)
    X = np.fft.fft(rx_base)
    freqs = np.fft.fftfreq(n, d=1.0 / fs)
    mag = np.abs(freqs)

    # 带选低通 cutoff 取 comm_bw*0.6 而非 comm_bw/2: 最外侧 OFDM 子载波
    # (±comm_bw/2 处) 的主瓣还要向外延伸约一个子载波间隔, 若 cutoff 恰卡在
    # comm_bw/2 会切伤边缘子载波 (实测引入 ~2.6e-3 BER)。放宽到 0.6 倍后
    # 干扰(下变频后已在几十 MHz 之外)仍被完全拒掉, 通信信号零损伤。
    cutoff = comm_bw * 0.6
    tr = max(rolloff * comm_bw, 1e-9)
    keep = np.zeros(n, dtype=np.float64)
    keep[mag <= cutoff] = 1.0
    edge = (mag > cutoff) & (mag < cutoff + tr)
    keep[edge] = 0.5 * (1.0 - np.cos(np.pi * (mag[edge] - cutoff) / tr))

    return np.fft.ifft(X * keep).astype(np.complex64)


def freq_hopping_apply(comm, jam, noise, cf_jam, bw_jam, fs, t, guard_ratio=1.2):
    """执行一次完整跳频, 返回 (rx_after, f_hop, overlap)。

    Parameters
    ----------
    comm, jam, noise : 基带通信 / 干扰 / 噪声 (复数, 等长)
    cf_jam, bw_jam : 干扰中心频率/带宽估计 (模型回归, 或 oracle 真值)
    fs : 采样率 (Hz)
    t : 时间轴 (np.arange(N)/fs)

    Returns
    -------
    rx_after : 跳频解调后的信号 (已回到基带, 可直接 OFDM 解调)
    f_hop : 选中的子带中心 (Hz); 无干净子带时为 None
    overlap : 选中子带与干扰的重叠宽度 (Hz), 0 表示完全干净
    """
    f_hop, overlap = choose_clean_band(cf_jam, bw_jam, fs, guard_ratio=guard_ratio)
    if overlap > 0:
        # 无干净子带 (干扰铺满整个可用带宽), 跳频无效, 退回原受扰信号
        return (comm + jam + noise).astype(np.complex64), None, overlap

    comm_tx = hop_tx(comm, f_hop, t)
    rx = comm_tx + jam + noise
    rx_after = hop_rx(rx, f_hop, t, fs)
    return rx_after, f_hop, overlap


def _demo():
    """独立自检: 构造 type2 宽带干扰场景, 展示子带几何 + 跳频前后的 BER。"""
    import os
    import sys
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from data_generation.interference_generator import (
        InterferenceGenerator, InterferenceParams,
    )

    fs, N = 100e6, 4096
    gen = InterferenceGenerator(sample_rate=fs, signal_length=N)
    t = gen.t

    # 与 ber_eval.py 相同的 OFDM 收发 (内联, 避免循环导入)
    n_fft, n_active, cp_len = gen.OFDM_NFFT, gen.OFDM_N_ACTIVE, gen.OFDM_CP_LEN
    active_idx = (np.concatenate([
        np.arange(-n_active // 2, 0), np.arange(1, n_active // 2 + 1),
    ])) % n_fft
    sym_len = n_fft + cp_len
    n_symbols = max(1, N // sym_len)

    def _gen_ofdm():
        parts, tx = [], []
        for _ in range(n_symbols):
            bits = np.random.randint(0, 2, size=(n_active, 2))
            sym = ((1.0 - 2.0 * bits[:, 0]) + 1j * (1.0 - 2.0 * bits[:, 1])) / np.sqrt(2)
            X = np.zeros(n_fft, dtype=np.complex128)
            X[active_idx] = sym
            ofdm = np.fft.ifft(X)
            ofdm = ofdm / np.sqrt(np.mean(np.abs(ofdm) ** 2))
            parts.append(np.concatenate([ofdm[-cp_len:], ofdm]))
            tx.append(sym)
        sig = np.concatenate(parts)
        if len(sig) < N:
            sig = np.pad(sig, (0, N - len(sig)))
        else:
            sig = sig[:N]
        return sig.astype(np.complex64), np.asarray(tx)

    def _demod(rx):
        syms = []
        for i in range(n_symbols):
            seg = rx[i * sym_len + cp_len: i * sym_len + cp_len + n_fft]
            syms.append(np.fft.fft(seg)[active_idx])
        return np.asarray(syms)

    def _ber(tx, rx):
        err = int(np.sum((tx.real < 0) != (rx.real < 0))
                  + np.sum((tx.imag < 0) != (rx.imag < 0)))
        return err, tx.size * 2

    np.random.seed(42)
    p = InterferenceParams(jamming_type=2, center_freq=-10e6, bandwidth=60e6,
                           jsr_db=15, snr_db=20)

    # ① 几何: 8 个子带与 60MHz 干扰的重叠情况
    print('宽带干扰: 60 MHz @ -10 MHz (覆盖 [-40, +20] MHz), 通信 ~10.16 MHz')
    centers = hop_subbands(fs)
    print(f'{"子带中心(MHz)":>14} {"重叠(MHz)":>12}  状态')
    for c in centers:
        ov = subband_overlap(float(c), COMM_BANDWIDTH, p.center_freq, p.bandwidth)
        state = '干净' if ov == 0 else '被覆盖'
        print(f'{c/1e6:>14.2f} {ov/1e6:>12.2f}  {state}')
    print(f'随机跳变中断率 = {interruption_rate(p.center_freq, p.bandwidth, fs)*100:.0f}% '
          f'(60MHz 干扰覆盖 8 子带中的 {int(round(interruption_rate(p.center_freq, p.bandwidth, fs)*8))} 个)')

    f_hop, overlap = choose_clean_band(p.center_freq, p.bandwidth, fs)
    print(f'选干净子带: 中心 {f_hop/1e6:.1f} MHz, 重叠 {overlap/1e6:.2f} MHz')

    # ② BER 对照 (MC)
    err_no = err_hop = err_clean = 0
    tot = 0
    n_trials = 100
    for _ in range(n_trials):
        comm, tx = _gen_ofdm()
        p_comm = np.mean(np.abs(comm) ** 2)
        jam = gen.generate_jamming(p, comm)
        noise_power = p_comm / (10 ** (20 / 10))
        noise = np.sqrt(noise_power / 2) * (np.random.randn(N) + 1j * np.random.randn(N))

        # 无抗干扰: comm 固定 DC, 被宽带干扰完全覆盖
        e, t2 = _ber(tx, _demod(comm + jam + noise))
        err_no += e

        # 跳频: 选干净子带 → 上变频 → 下变频+带选滤波
        rx_after, _, _ = freq_hopping_apply(
            comm, jam, noise, p.center_freq, p.bandwidth, fs, t)
        e, _ = _ber(tx, _demod(rx_after))
        err_hop += e

        # 无干扰上界
        e, _ = _ber(tx, _demod(comm + noise))
        err_clean += e
        tot += t2

    print(f'\nBER 对照 ({n_trials} 次 MC, JSR=15/SNR=20):')
    print(f'  无抗干扰      : {err_no/tot:.3e}')
    print(f'  跳频(选干净子带): {err_hop/tot:.3e}')
    print(f'  无干扰上界    : {err_clean/tot:.3e}')


if __name__ == '__main__':
    _demo()
