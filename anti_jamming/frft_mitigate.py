"""
分数阶傅里叶变换 (FRFT) 域线性扫频干扰 (type 3) 抑制

==================================================================
一、为什么固定频域陷波对扫频无效 (BER 只改善 1.2x)
==================================================================
线性扫频 j(t) = A·exp(j2π·(f_start·t + 0.5·k·t²)) 的瞬时频率
f(t) = f_start + k·t, 在观测窗内扫过 k·T Hz。固定陷波是在"原始频域"挖一个
固定频段, 而扫频干扰扫过通信频段的那个时段内与通信信号同频重叠, 那段恰恰被
通信保护带挡住不能挖 → 只压掉带外部分, 带内那半段扫频能量原样残留。

==================================================================
二、本方案: FRFT (解啁啾) + 匹配滤波重构相减
==================================================================
FRFT 的几何意义是"时频平面旋转"。取旋转角匹配扫频斜率时, 线性扫频干扰在旋转
后的域里坍缩成 f_start 处的一个窄峰, 而通信信号(与该啁啾率不匹配)被摊薄。
匹配阶次 α (cotα = k) 的 FRFT 等价于"解啁啾 → 傅里叶变换"。

坍缩成单音后, 干扰变成一个可精确估计参数的窄带信号: 用匹配滤波估计其频率
(粗峰 + 亚 bin 细搜)、复幅度(幅度+相位), 然后在原始时域**重构整段扫频波形并
直接相减**。相比频域"置零陷波", 重构相减有两个决定性优势:
  1. 无谱泄漏: 单音 f_start 通常不落在 FFT 格点上, 置零陷波会漏掉 sinc 旁瓣
     (残余干扰), 且陷波带还会误伤通信信号; 重构相减则把整段干扰精确扣除。
  2. 不碰通信信号: 只减掉估计出的干扰波形, 通信信号零损耗(理论上到噪声地板)。

==================================================================
三、关键工程点
==================================================================
1. 啁啾率 k 不直接信模型回归头 —— 回归头对 sweep_rate 的估计误差实测达 35%
   (demo 真 4.88e11 → 模型给 3.2e11), 解啁啾对此极敏感。但 DPT(离散多项式相位
   变换)的一阶延迟积 z(t+τ)·conj(z(t)) 对**任意** Δk 都精确是单音
   exp(j2π·Δk·τ·t/fs), 无"小啁啾"近似, 故模型回归值可直接作 DPT 的初值, 一次迭代
   即收敛 (默认 3 次留余量, 全程 ~数 ms, 精度 0.0036%), 不需要旧版
   estimate_chirp_rate 的幅度谱峰粗搜+细搜 (省去 ~69 ms)。
2. 单音频率(解啁啾后的 f_start)用"粗峰 + 亚 bin 细搜(零填充 FFT + 抛物线插值)"
   精确估计, 消除 f_start 落在格点间带来的匹配滤波失配。
3. 峰显著度校验: 若干扰没坍缩(说明 k 估计失败), 原样返回, 绝不毁通信信号
   —— 与 ics_canceller 的 peak_ratio 校验同一思路。
"""
import numpy as np

# 通信信号占用带宽, 与 notch_filter / 干扰生成器一致
COMM_BANDWIDTH = 52 * 100e6 / 512


def _collapse_score(rx, t, fs, k, protect_bw=COMM_BANDWIDTH):
    """解啁啾后频谱峰尖锐度 (peak / median), 越大说明干扰坍缩得越好。

    通信信号与该啁啾率不匹配, 解啁啾后被摊平(背景), 只有干扰在 k≈k_true 时
    坍缩成尖峰, 故该代价函数在真啁啾率处取极值。
    """
    n = len(rx)
    y = rx * np.exp(-1j * np.pi * k * t ** 2)
    P = np.abs(np.fft.fft(y)) ** 2
    freqs = np.fft.fftfreq(n, d=1.0 / fs)
    protect = np.abs(freqs) <= protect_bw / 2
    Pc = P[~protect]
    if Pc.size == 0:
        return 0.0
    med = float(np.median(Pc))
    if med <= 0.0:
        return 0.0
    return float(Pc.max()) / med


def estimate_chirp_rate(rx, fs, k_init=None, k_min=5e9, k_max=2e12,
                        n_coarse=64, n_fine=64):
    """最大似然估计线性扫频干扰的啁啾率 k (Hz/s)。

    以 k_init 为中心做几何粗搜, 再在最优粗格点两侧做线性细搜。k_init 缺失或
    异常时退化为全范围搜索。

    Returns
    -------
    k_est : float
        估计的啁啾率 (Hz/s)
    score : float
        最优格点的坍缩尖锐度 (peak/median), 可用于校验估计可信度
    """
    rx = np.asarray(rx)
    n = len(rx)
    t = np.arange(n) / fs

    if k_init is not None and np.isfinite(k_init) and k_init > 0:
        lo = max(float(k_init) / 4.0, k_min)
        hi = min(float(k_init) * 4.0, k_max)
    else:
        lo, hi = k_min, k_max
    if lo >= hi:
        lo, hi = k_min, k_max

    # 粗搜 (几何网格)
    ks = np.geomspace(lo, hi, n_coarse)
    scores = np.array([_collapse_score(rx, t, fs, float(k)) for k in ks])
    i = int(np.argmax(scores))
    kc = float(ks[i])

    # 细搜 (线性, 围绕粗搜最优格点)
    if i > 0 and i < n_coarse - 1:
        lo2, hi2 = float(ks[i - 1]), float(ks[i + 1])
    else:
        lo2, hi2 = kc / 1.1, kc * 1.1
    ks2 = np.linspace(lo2, hi2, n_fine)
    scores2 = np.array([_collapse_score(rx, t, fs, float(k)) for k in ks2])
    j = int(np.argmax(scores2))

    return float(ks2[j]), float(scores2[j])


def _refine_chirp_rate_dpt(rx, fs, k_coarse, n_iter=3):
    """离散多项式相位变换 (DPT) 精化啁啾率 (相位信息)。

    关键洞察: 解啁啾后残余 z(t) = A·exp(j2π f_start·t + jπ·Δk·t²) 做一阶延迟积
        z(t+τ)·conj(z(t)) = |A|²·exp(j2π·Δk·τ·t/fs + const)
    对**任意** Δk 都精确是一个单音(常数相位项含 f_start, 不影响峰值位置), 无
    "小啁啾"近似。故可直接从模型回归初值(误差可达 35%+) 迭代收敛, 不再需要
    estimate_chirp_rate 的幅度谱峰搜索, 也不必先混频到基带。Δk 的无歧义范围是
    |Δk| < fs²/(2τ) ≈ 4.9e12 Hz/s, 覆盖整个啁啾率取值域。

    迭代中该单音频率 f1 = Δk·τ/fs, 反解 Δk = f1·fs/τ 累加到 k。必须做 f1 的
    抛物线亚 bin 插值: 否则 f1 卡在 FFT 整数 bin (fs/L≈3 kHz, 折合 Δk≈3e8 Hz/s)
    只到 ~11 dB; 用相邻 bin 幅度差反插真实峰位, 误差压到 ~1e7 Hz/s → SIR 18 dB+。
    """
    rx = np.asarray(rx)
    n = len(rx)
    t = np.arange(n) / fs
    tau = max(1, n // 4)
    L = 8 * n
    f1_grid = np.fft.fftfreq(L, d=1.0 / fs)
    k = float(k_coarse)
    for _ in range(n_iter):
        y = rx.astype(np.complex128) * np.exp(-1j * np.pi * k * t ** 2)
        z1 = y[tau:] * np.conj(y[: n - tau])
        Z1 = np.fft.fft(z1, L)
        i1 = int(np.argmax(np.abs(Z1)))
        a = abs(Z1[(i1 - 1) % L])
        b = abs(Z1[i1])
        c = abs(Z1[(i1 + 1) % L])
        denom = a - 2.0 * b + c
        delta = 0.5 * (a - c) / denom if abs(denom) > 1e-30 else 0.0
        f1 = float(f1_grid[i1]) + float(delta) * (fs / L)
        dk = f1 * fs / tau
        k = k + dk
        if not np.isfinite(k):
            break
    return k


def _subbin_peak(y, fs, peak_idx, pad=8):
    """在粗峰 peak_idx 附近做亚 bin 内插, 返回精确单音频率 (Hz)。

    显式 gram 矩阵 Σ y·exp(-j2π f t) 对大幅角复数 exp 极慢 (64×4096 实测
    13~19ms, 因 arg≈-2573 rad 触发参数约减), 而零填充 FFT 是 O(pad·N·log(pad·N))
    且耗时与频率无关, 再配抛物线插值把峰位推到亚 bin。
    """
    n = len(y)
    L = pad * n
    Y = np.fft.fft(y, L)
    freqs = np.fft.fftfreq(L, d=1.0 / fs)
    if peak_idx < n // 2:
        center = peak_idx * pad
    else:
        center = (peak_idx - n) * pad + L
    lo = center - pad
    hi = center + pad
    seg = Y[lo:hi + 1]
    m = int(np.argmax(np.abs(seg)))
    a = abs(seg[m - 1]) if m - 1 >= 0 else 0.0
    b = abs(seg[m])
    c = abs(seg[m + 1]) if m + 1 < len(seg) else 0.0
    denom = a - 2.0 * b + c
    delta = 0.5 * (a - c) / denom if abs(denom) > 1e-30 else 0.0
    return float(freqs[lo + m]) + float(delta) * (fs / L)


def frft_mitigate(rx, fs, sweep_rate, center_freq=None, bandwidth=None,
                  protect_bw=COMM_BANDWIDTH, peak_ratio=8.0, min_k=1e6,
                  refine=True, n_fine_f=48):
    """FRFT(解啁啾)域估计并消除线性扫频干扰 (type 3)。

    接口与 frequency_notch / repeater_mitigate 保持一致 (rx, fs, center_freq,
    bandwidth), 额外需要 sweep_rate(模型回归值, 仅作啁啾率搜索初始中心)。

    Parameters
    ----------
    rx : np.ndarray (complex), shape (N,)
        接收信号 (通信 + 扫频干扰 + 噪声)
    fs : float
        采样率 (Hz)
    sweep_rate : float
        模型回归的啁啾率 (Hz/s), 作 estimate_chirp_rate 的初始范围中心
    center_freq, bandwidth : float, optional
        扫频干扰中心频率/带宽估计, 保留用于接口统一与未来先验约束
    protect_bw : float
        通信保护带宽。若干扰坍缩后的单音落在保护带内, 说明干扰与通信不可分,
        放弃消除 (宁可不压, 不毁通信)
    peak_ratio : float
        坍缩峰须高出背景中位数该倍数, 否则判为"未坍缩", 原样返回
    min_k : float
        |sweep_rate| 小于此值认为不是扫频, 原样返回
    refine : bool
        True 时用 estimate_chirp_rate 精化啁啾率; False 直接信 sweep_rate
        (仿真/诊断用)
    n_fine_f : int
        单音频率细搜点数 (亚 bin 分辨率)

    Returns
    -------
    out : np.ndarray (complex64), shape (N,)
        消除干扰后的信号, 与输入等长对齐
    """
    rx = np.asarray(rx)
    n = len(rx)

    k_init = float(sweep_rate)
    if (not np.isfinite(k_init)) or abs(k_init) < min_k:
        return rx.astype(np.complex64)

    # 精化啁啾率: DPT 一阶延迟积对任意 Δk 都是精确单音, 直接从模型回归初值
    # (误差 35%+) 迭代收敛, 不再需要 estimate_chirp_rate 的幅度谱峰搜索。
    k = k_init
    if refine:
        k = _refine_chirp_rate_dpt(rx, fs, k)
        if not np.isfinite(k) or abs(k) < min_k:
            return rx.astype(np.complex64)

    t = np.arange(n) / fs

    # ① 解啁啾: 匹配 k, 干扰 j → 单音 A·exp(j2π·f_start·t)
    y = rx.astype(np.complex128) * np.exp(-1j * np.pi * k * t ** 2)

    # ② 找坍缩单音的频率 (粗峰)
    Y = np.fft.fft(y)
    freqs = np.fft.fftfreq(n, d=1.0 / fs)
    P = np.abs(Y) ** 2
    protect = np.abs(freqs) <= protect_bw / 2
    P_search = np.where(protect, 0.0, P)
    peak_idx = int(np.argmax(P_search))
    f_coarse = float(freqs[peak_idx])

    # 峰显著度校验: 不显著 → 啁啾率估计失败, 原样返回
    bg = float(np.median(P_search[~protect])) if (~protect).any() else 0.0
    if bg <= 0.0 or P[peak_idx] < peak_ratio * bg:
        return rx.astype(np.complex64)

    # 干扰单音落在通信保护带内 → 干扰与通信不可分, 放弃
    if abs(f_coarse) <= protect_bw / 2:
        return rx.astype(np.complex64)

    # ③ 亚 bin 细搜单音频率 (零填充 FFT + 抛物线插值, 避开复数 exp 的 O(M·N) 开销)
    f_peak = _subbin_peak(y, fs, peak_idx)

    # ④ 复幅度估计 (匹配滤波): Â = (1/N) Σ y·exp(-j2π f_peak t)
    A_hat = np.sum(y * np.exp(-1j * 2.0 * np.pi * f_peak * t)) / n

    # ⑤ 重构整段扫频干扰并相减
    jam_est = A_hat * np.exp(1j * (2.0 * np.pi * f_peak * t + np.pi * k * t ** 2))
    out = rx - jam_est

    return out.astype(np.complex64)


def _demo():
    """独立自检: 构造 type 3 场景, 看啁啾率估计精度与残余信干比。"""
    import sys
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    sys.path.insert(0, __import__('os').path.dirname(
        __import__('os').path.dirname(__import__('os').path.abspath(__file__))))

    from data_generation.interference_generator import (
        InterferenceGenerator, InterferenceParams,
    )

    fs, N = 100e6, 4096
    gen = InterferenceGenerator(sample_rate=fs, signal_length=N)
    comm = gen.generate_comm_signal('ofdm')
    p = InterferenceParams(jamming_type=3, center_freq=0.0, bandwidth=20e6,
                           sweep_rate=4.88e11, jsr_db=15, snr_db=20)
    jam = gen.generate_chirp(comm, p)
    noise_power = np.mean(np.abs(comm) ** 2) / (10 ** (20 / 10))
    noise = np.sqrt(noise_power / 2) * (np.random.randn(N) + 1j * np.random.randn(N))
    rx = comm + jam + noise

    def _sir(out):
        e = out - comm
        return 10 * np.log10(np.mean(np.abs(comm) ** 2) / np.mean(np.abs(e) ** 2))

    print(f'真值啁啾率 k = {p.sweep_rate:.3e} Hz/s')
    k_est, score = estimate_chirp_rate(rx, fs, k_init=3.2e11)  # 模拟模型给的坏初值
    print(f'估计 (初值 3.2e11)  k = {k_est:.3e} Hz/s (误差 {(k_est/p.sweep_rate-1)*100:+.2f}%), 尖锐度 {score:.1f}')

    print(f'无处理      : 信干噪比 {_sir(rx):6.2f} dB')
    out_est = frft_mitigate(rx, fs, 3.2e11)                    # 坏初值 + MLE 精化
    print(f'FRFT(估计 k): 信干噪比 {_sir(out_est):6.2f} dB')


if __name__ == '__main__':
    _demo()
