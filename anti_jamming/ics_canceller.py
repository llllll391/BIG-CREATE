"""
转发式干扰自适应抵消 / 均衡 (Repeater Jamming Cancellation, ICS)

适用对象: type 5 直接转发干扰 (同频透明转发), j(t) = a·s(t-τ)

==================================================================
一、为什么频域陷波对 type 5 无效
==================================================================
直接转发与通信信号完全同频重叠 (cf=0, bw=comm_bw), 陷波器的通信保护带
(±comm_bw/2) 把整个干扰频段划为"不可挖", 实测抑制量仅 0.1 dB, BER 无改善。

==================================================================
二、为什么"延迟线自参考 + 功率最小化"类自适应抵消也无效
==================================================================
参考信号 r(n-τ) 同时包含期望信号 s(n-τ) 与干扰副本, 二者完全相关。
令 z(n) = r(n) - g·r(n-τ), 代入 r(n) = s(n) + a·s(n-τ):
    z(n) = s(n) + (a-g)·s(n-τ) - g·a·s(n-2τ)
若目标是"消掉延迟副本", MMSE 最优 g = a/(1+|a|²) ≈ 1/a, 此时我们只是把
**强径**削弱了, 而真正需要保留的正是强径。相对强径的信干比
    g=0   : |a|² / 1     = 31.6  (15.0 dB, JSR=15dB)
    g=1/a : 29.5 / 1.94  = 15.2 dB
即只赚约 0.16 dB。根本原因: 转发干扰不是"独立干扰", 而是期望信号的
延迟副本, 与期望信号强相关 —— 参考信号里既有干扰又有信号, 抵消器无从分辨。

==================================================================
三、本方案: 建模为二径最大相位信道, 做稳定逆滤波均衡
==================================================================
    r(n) = s(n) + a·s(n-τ)      ⇔      H(z) = 1 + a·z^{-τ}
H(z) 的零点满足 z^{τ} = -a → |z| = |a|^{1/τ} > 1 (转发增益 |a| > 1),
即 H 是**最大相位**系统: 因果逆 1/H = Σ_k (-a)^k z^{-kτ} 发散 (|a|>1)。
必须取**反因果(稳定)逆**:

    1/H(z) = Σ_{k≥0} (-1)^k · a^{-(k+1)} · z^{(k+1)τ}
    ŝ(n)   = Σ_{k=0}^{K-1} (-1)^k · a^{-(k+1)} · r(n + (k+1)τ)

系数按 |a|^{-(k+1)} 衰减, K 项截断后残余信干比 ≈ |a|^{2K}:
    JSR=15dB (|a|=5.62):  K=1 → 15 dB,  K=2 → 30 dB,  K=3 → 45 dB

硬件可实现性: 输出整体延迟 K·τ 后所有抽头变为因果, 即经典的"多抽头
延迟线横向滤波器"结构; 在 RF/模拟域可在 ADC 之前实现, 顺带保护接收机
动态范围。本函数在仿真中返回**对齐输出** (用零填充代替未来样点), 代价是
帧尾 K·τ 个样点无效 —— 只要 K·τ 落在 OFDM 有效窗之外即不影响解调。

==================================================================
四、参数盲估计 (不需要导频)
==================================================================
  τ̂ : 循环自相关 R(l) = IFFT(|FFT(r)|²), 取 l≠0 处的峰。
      必须屏蔽 OFDM 循环前缀造成的伪峰: l ≈ NFFT(512) 及其倍数、
      符号周期 (640)。这类伪峰幅度 ~128/640=0.2, 与真实峰
      |a|/(1+|a|²)=0.173 量级相当, 不屏蔽会误判。
  â : ρ = |R(τ̂)|/R(0) = |a|/(1+|a|²), 解二次方程取大根 (|a|>1 那一支);
      相位取 arg R(τ̂)。再用最小二乘迭代重拟合 1~2 次做精化。

参考:
  - 陈希信 (2024) 自适应干扰抵消 LMS 权值递推
  - 任晓亚 (2007) LMS / NLMS / 变步长 LMS 选型结论:
    变步长 LMS 收敛最快 (约 100 次迭代) 且稳态 MSE 最低
"""
import sys

# Windows 控制台默认 GBK 会乱码, 强制 UTF-8 输出 (自检 _demo 里含 τ̂/â 组合字符)
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import numpy as np

# OFDM 结构参数 (与 data_generation/interference_generator.py 一致),
# 仅用于屏蔽循环前缀造成的自相关伪峰
OFDM_NFFT = 512
OFDM_CP_LEN = 128
SYM_LEN = OFDM_NFFT + OFDM_CP_LEN          # 640

# 合理转发增益范围: 超出则认为未检出发达径, 不做处理 (避免把信号本身毁掉)
A_MIN = 1.15          # ≈ JSR 1.2 dB
A_MAX = 200.0         # ≈ JSR 46 dB


def cyclic_autocorr(rx):
    """循环自相关 R(l) = Σ_n rx(n)·conj(rx(n-l)), 用 FFT 计算。

    Returns
    -------
    R : np.ndarray (complex), shape (N,)
        R[0] 为信号总功率 (实数, 正)。
    """
    X = np.fft.fft(rx)
    return np.fft.ifft(np.abs(X) ** 2)


def estimate_repeater_params(rx, fs=None, min_lag=40, max_lag=None,
                             cp_guard=24, peak_ratio=3.0):
    """盲估计转发径的时延 τ̂ 与复增益 â。

    流程: 循环自相关 → 跳过通信信号自身的短时相关区 & 屏蔽 CP 伪峰
          → 取峰得 τ̂ → 解二次方程得 â。

    为什么必须跳过小 lag 区 (min_lag)
    ---------------------------------
    通信信号只占 comm_bw/fs ≈ 10 MHz / 100 MHz, 严重过采样, 相邻样点高度
    相关, 其归一化自相关包络实测为
        lag=1 → 0.98,  lag=7 → 0.33,  lag=15 → 0.21,
        lag=30 → 0.05, lag=40 → 0.015, lag=200 → 0.003
    而转发径产生的峰只有 |a|/(1+|a|²) ≈ 0.17 (JSR=15dB)。若从 lag=1 开始
    搜索, 必然被自身相关淹没 (实测误判到 lag=1)。跳过前 ~4·fs/comm_bw
    (≈ 40) 个样点后, 背景降到 0.015, 转发峰有 10 倍以上余量。

    注: 试过 AR 预白化, 反而更差 —— 通信谱在带外接近 0, 白化滤波器把带外
    噪声放大数十倍, 完全淹没有用信息。故不做白化。

    Parameters
    ----------
    rx : np.ndarray (complex), shape (N,)
        接收信号 (通信 + 转发干扰 + 噪声)
    fs : float, optional
        采样率 (Hz), 暂仅用于接口一致
    min_lag : int
        最小搜索时延 (样点), 跳过通信信号自身短时相关区
    max_lag : int, optional
        最大搜索时延 (样点), 默认 N//4
    cp_guard : int
        循环前缀 / 符号周期伪峰的屏蔽半宽 (样点)
    peak_ratio : float
        峰必须高出搜索带内 ρ 的中位数该倍数, 否则判为未检出

    Returns
    -------
    (tau, a, rho) or None
        tau : int, 转发时延 (样点)
        a   : complex, 转发复增益
        rho : float, 归一化自相关峰 |R(τ̂)|/R(0)
        返回 None 表示未检到可信的转发径 (此时不应做抵消)
    """
    rx = np.asarray(rx)
    n = len(rx)
    if max_lag is None:
        max_lag = max(min_lag + 1, n // 4)
    max_lag = int(min(max_lag, n - 1))
    min_lag = int(max(1, min(min_lag, max_lag - 1)))

    R = cyclic_autocorr(rx)
    R0 = float(np.abs(R[0]))
    if R0 < 1e-30:
        return None
    rho = np.abs(R) / R0

    # 屏蔽 DC、小 lag 自身相关区、循环前缀 / 符号周期造成的伪峰
    mask = np.zeros(n, dtype=bool)
    mask[min_lag:max_lag + 1] = True
    for period in (OFDM_NFFT, SYM_LEN):
        m = period
        while m <= n:
            lo = max(0, m - cp_guard)
            hi = min(n, m + cp_guard + 1)
            mask[lo:hi] = False
            m += period
    if not mask.any():
        return None

    tau = int(np.argmax(np.where(mask, rho, -1.0)))
    rho_pk = float(rho[tau])
    if tau <= 0 or rho_pk <= 1e-3:
        return None

    # 峰必须显著高于搜索带内的背景, 否则认为没有转发径
    bg = float(np.median(rho[mask]))
    if rho_pk < peak_ratio * max(bg, 1e-3):
        return None

    # ρ = |a|/(1+|a|²), 其最大值 0.5 对应 |a|=1 (JSR 0 dB)。
    # ρ 越接近 0.5 说明转发增益越接近 1 (没有抵消价值), 直接判为未检出。
    if rho_pk >= 0.45:
        return None

    # ρ = |a| / (1 + |a|²) → |a|² - |a|/ρ + 1 = 0, 取大根 (|a| > 1)
    if rho_pk >= 0.5:
        rho_pk = 0.5 - 1e-6
    inv = 1.0 / rho_pk
    disc = inv * inv - 4.0
    if disc < 0:
        return None
    abs_a = 0.5 * (inv + np.sqrt(disc))
    abs_a = float(np.clip(abs_a, A_MIN, A_MAX))

    a = abs_a * np.exp(1j * float(np.angle(R[tau])))
    return tau, a, rho_pk


def _inverse_filter(rx, tau, a, K):
    """反因果稳定逆滤波: ŝ(n) = Σ_k (-1)^k a^{-(k+1)} r(n + (k+1)τ)。"""
    n = len(rx)
    K = int(max(1, min(K, (n - 1) // max(tau, 1))))
    rp = np.concatenate([rx.astype(np.complex128),
                         np.zeros(K * tau, dtype=np.complex128)])
    out = np.zeros(n, dtype=np.complex128)
    for k in range(K):
        c = ((-1.0) ** k) / (a ** (k + 1))
        out += c * rp[(k + 1) * tau: (k + 1) * tau + n]
    return out


def repeater_mitigate(rx, fs=None, center_freq=None, bandwidth=None,
                      tau=None, a=None, K=3, refine=2):
    """抑制直接转发干扰 (type 5): 二径信道估计 + 稳定逆滤波均衡。

    接口与 anti_jamming.notch_filter.frequency_notch 保持一致
    (rx, fs, center_freq, bandwidth), center_freq / bandwidth 对转发类
    干扰无意义, 仅为路由层统一调用而保留。

    Parameters
    ----------
    rx : np.ndarray (complex), shape (N,)
        接收信号 (通信 + 干扰 + 噪声)
    fs : float
        采样率 (Hz)
    tau, a : int, complex, optional
        若已知转发时延/增益可直接传入 (仿真/诊断用); 缺省则盲估计
    K : int
        逆滤波截断项数, 残余信干比 ≈ |a|^{2K}; 内部会限制 K·τ ≤ N/4
    refine : int
        最小二乘重拟合次数 (迭代信道精化)

    Returns
    -------
    out : np.ndarray (complex64), shape (N,)
        抵消后的信号 (≈ 通信信号 s), 与输入等长对齐
    """
    rx = np.asarray(rx)
    n = len(rx)

    if tau is None or a is None:
        est = estimate_repeater_params(rx, fs)
        if est is None:
            # 未检到可信转发径 → 原样返回, 绝不破坏信号
            return rx.astype(np.complex64)
        tau, a, _ = est

    tau = int(max(1, tau))
    # 控制帧尾无效区长度 ≤ N/4
    K = int(max(1, min(K, max(1, (n // 4) // tau))))

    out = _inverse_filter(rx, tau, a, K)

    # 最小二乘迭代重拟合信道增益: r(n) ≈ ŝ(n) + a·ŝ(n-τ)
    for _ in range(int(refine)):
        ref = np.concatenate([np.zeros(tau, dtype=np.complex128),
                              out[:-tau]])
        denom = float(np.vdot(ref, ref).real)
        if denom < 1e-20:
            break
        a_new = np.vdot(ref, rx.astype(np.complex128) - out) / denom
        if not np.isfinite(a_new) or abs(a_new) < A_MIN:
            break
        a = complex(a_new)
        out = _inverse_filter(rx, tau, a, K)

    return out.astype(np.complex64)


def _demo():
    """独立自检: 构造 type5 场景, 看 τ̂ / â 估计与残余信干比。"""
    fs, N = 100e6, 4096
    rng = np.random.default_rng(0)

    comm = (rng.normal(size=N) + 1j * rng.normal(size=N)) / np.sqrt(2)
    tau_true, jsr_db = 200, 15.0
    a_true = np.sqrt(10 ** (jsr_db / 10))

    jam = np.zeros(N, dtype=np.complex128)
    jam[tau_true:] = a_true * comm[:-tau_true]
    rx = comm + jam

    est = estimate_repeater_params(rx, fs)
    print(f'真值  : τ={tau_true}, |a|={abs(a_true):.3f} (JSR {jsr_db} dB), '
          f'arg(a)=0.000')
    print(f'估计  : τ̂={est[0]}, |â|={abs(est[1]):.3f}, '
          f'arg(â)={np.angle(est[1]):+.3f}, ρ={est[2]:.3f}')

    def _sir(out, sl):
        e = out[sl] - comm[sl]
        return 10 * np.log10(np.mean(np.abs(comm[sl]) ** 2) / np.mean(np.abs(e) ** 2))

    print('无处理  : 信干比 '
          f'{_sir(rx, slice(0, N)):6.2f} dB')
    for K in (1, 2, 3):
        out = repeater_mitigate(rx, fs, tau=tau_true, a=a_true, K=K, refine=0)
        valid = slice(0, N - K * tau_true)
        print(f'K={K}   : 信干比 有效区 {_sir(out, valid):6.2f} dB  '
              f'(帧尾 {K*tau_true} 样点无效, 占 {K*tau_true/N*100:.1f}%)  '
              f'全帧 {_sir(out, slice(0, N)):6.2f} dB')
        # 盲估计版本
        out_b = repeater_mitigate(rx, fs, K=K)
        print(f'        盲估计(τ̂,â): 有效区 {_sir(out_b, valid):6.2f} dB')


if __name__ == '__main__':
    _demo()
