"""
频域陷波抗干扰 (Frequency-Domain Notch Filtering)

思路 (对应"识别 → 对抗"闭环):
  1. 目标①的模型识别干扰类型, 并回归出干扰的中心频率 (center_freq) 和带宽 (bandwidth)
  2. 在频域把干扰所在频段 [center_freq - bandwidth/2, center_freq + bandwidth/2] 的谱分量置零
  3. IFFT 回来得到抑制后的信号

适用性 (与信号设计一致: 通信 OFDM 只占 DC 附近 ±5MHz):
  - 窄带 / 多音 / 梳状 / 调制转发: 中心频率偏离通信频段 → 抑制效果好
  - 宽带 / 扫频: 部分重叠通信频段 → 只能抑制带外部分
  - 直接转发: 与通信信号同频重叠 → 频域无法分离 (需时域自干扰消除, 作为后续工作)
"""
import numpy as np

# 通信信号占用带宽, 与 data_generation/interference_generator.py 中 OFDM 参数一致
# 52 个有效子载波 * 100MHz / 512 ≈ 10.16 MHz
COMM_BANDWIDTH = 52 * 100e6 / 512


def frequency_notch(rx, fs, center_freq, bandwidth, protect_bw=COMM_BANDWIDTH,
                    guard_ratio=1.5, rolloff=0.25):
    """
    对接收信号做频域陷波, 抑制指定频段的干扰。

    Parameters
    ----------
    rx : np.ndarray (complex64), shape (N,)
        接收到的时域复信号 (通信 + 干扰 + 噪声)
    fs : float
        采样率 (Hz)
    center_freq : float
        干扰中心频率估计值 (Hz), 来自目标①模型的回归输出
    bandwidth : float
        干扰带宽估计值 (Hz), 来自目标①模型的回归输出
    protect_bw : float
        要保护的通信带宽 (Hz)。DC 两侧 protect_bw/2 内的频谱不陷波,
        避免把通信信号本身也挖掉。
    guard_ratio : float
        陷波余量倍数。把陷波带放大到 guard_ratio * bandwidth,
        以覆盖滤波器滚降 / 边界谱线泄漏, 避免只削掉干扰的一半。
    rolloff : float
        陷波窗边缘的升余弦过渡带宽度 (占 bandwidth 的比例)。
        矩形窗 (rolloff=0) 在频域有陡峭边沿, 反变换到时域会造成
        sinc 振铃, 把干扰能量扩散到窗外的通信频段 —— 实测线性扫频
        干扰下陷波后 BER 反而从 0 恶化到 1.2e-3。加升余弦滚降可消除。

    Returns
    -------
    rx_clean : np.ndarray (complex64), shape (N,)
        陷波后的时域信号
    """
    n = len(rx)
    X = np.fft.fft(rx)
    freqs = np.fft.fftfreq(n, d=1.0 / fs)

    # 保护通信频段: DC 两侧 protect_bw/2 内一律不挖
    in_protect = np.abs(freqs) <= protect_bw / 2

    # 待陷波频段: 中心频率 ± guard_ratio * bandwidth/2 (留余量覆盖泄漏)
    half = bandwidth * guard_ratio / 2
    dist = np.abs(freqs - center_freq) - half      # <0 在陷波带内

    # 升余弦过渡带: dist <= 0 全挖(0), dist >= tr 全留(1), 之间平滑过渡
    tr = max(rolloff * bandwidth, 1e-9)
    keep = np.zeros(n, dtype=np.float64)
    keep[dist >= tr] = 1.0
    edge = (dist > 0) & (dist < tr)
    keep[edge] = 0.5 * (1.0 - np.cos(np.pi * dist[edge] / tr))

    # 保护带内的频谱一律保留 (不能把通信信号本身挖掉)
    mask = np.maximum(keep, in_protect.astype(np.float64))

    X_filtered = X * mask
    return np.fft.ifft(X_filtered).astype(np.complex64)
