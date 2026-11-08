"""
7种典型干扰信号的数学建模与生成

干扰类型:
  0: 多音干扰 (Multi-tone Jamming)
  1: 窄带干扰 (Narrowband Jamming)
  2: 宽带干扰 (Wideband/Barrage Jamming)
  3: 线性扫频干扰 (Linear Chirp Jamming)
  4: 梳状谱干扰 (Comb Spectrum Jamming)
  5: 直接转发干扰 (Direct Repeater Jamming)
  6: 调制转发干扰 (Modulated Repeater Jamming)

每个样本包含:
  - IQ 基带信号 (含通信信号 + 干扰 + 噪声)
  - 干扰类型标签
  - 关键参数: 干扰带宽、中心频率、扫频速率
"""

import numpy as np
from scipy import signal as scipy_signal
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Tuple


@dataclass
class InterferenceParams:
    """干扰参数容器"""
    # === 通用参数 ===
    jamming_type: int                    # 0-6, 干扰类型
    center_freq: float                   # 中心频率偏移 (Hz), 相对基带中心
    bandwidth: float                     # 干扰带宽 (Hz)
    sweep_rate: float = 0.0              # 扫频速率 (Hz/s), 仅线性扫频有效
    jsr_db: float = 10.0                 # 干信比 (dB)
    snr_db: float = 10.0                 # 信噪比 (dB), 接收端总信号对噪声

    # === 类型特定参数 ===
    num_tones: int = 3                   # 多音: 音调数量
    tone_spacing: float = 1e6            # 多音/梳状: 音调间隔 (Hz)
    min_tone_sep: float = 0.0           # 多音 v2 配方: 相邻音最小间距 (Hz), 0 = 原行为
    comb_teeth: int = 5                  # 梳状谱: 梳齿数量
    repeater_delay: float = 1e-6         # 转发: 延迟 (s)
    duty_cycle: float = 1.0              # 占空比 (0~1)


class InterferenceGenerator:
    """
    7种干扰信号的数学建模生成器

    Parameters
    ----------
    sample_rate : float
        采样率 (Hz), 默认 100 MHz
    signal_length : int
        信号长度 (采样点数), 默认 4096
    """

    # 干扰类型名称映射
    JAMMING_TYPES = {
        0: '多音干扰 (Multi-tone)',
        1: '窄带干扰 (Narrowband)',
        2: '宽带干扰 (Wideband)',
        3: '线性扫频干扰 (Linear Chirp)',
        4: '梳状谱干扰 (Comb Spectrum)',
        5: '直接转发干扰 (Direct Repeater)',
        6: '调制转发干扰 (Modulated Repeater)',
    }

    # === 通信信号 (OFDM) 设计参数 ===
    # 通信信号只占用基带中心附近的部分带宽 (~10 MHz), 而不是铺满整个奈奎斯特频带。
    # 这样转发式干扰的"频率搬移"才能在频谱上可见, 与通信信号本身区分开。
    OFDM_NFFT = 512            # IFFT 点数 (子载波间隔 = fs/NFFT ≈ 195 kHz)
    OFDM_N_ACTIVE = 52         # 有效子载波数 (类似 802.11a/g), 占用带宽 ≈ 10.2 MHz
    OFDM_CP_LEN = 128          # 循环前缀长度 (NFFT/4)

    def __init__(self, sample_rate: float = 100e6, signal_length: int = 4096):
        self.sample_rate = sample_rate
        self.signal_length = signal_length
        self.t = np.arange(signal_length) / sample_rate  # 时间轴

    @property
    def comm_bandwidth(self) -> float:
        """通信信号占用带宽 (Hz)"""
        return self.OFDM_N_ACTIVE * self.sample_rate / self.OFDM_NFFT

    # ==================== 通信信号生成 ====================

    def generate_comm_signal(self, modulation: str = 'ofdm') -> np.ndarray:
        """
        生成干净的通信信号 (模拟无人机群通信)

        Parameters
        ----------
        modulation : str
            调制方式: 'ofdm', 'qpsk', 'fsk'

        Returns
        -------
        comm_signal : np.ndarray, shape (signal_length,), dtype complex64
        """
        if modulation == 'ofdm':
            return self._gen_ofdm()
        elif modulation == 'qpsk':
            return self._gen_qpsk()
        elif modulation == 'fsk':
            return self._gen_fsk()
        else:
            raise ValueError(f"Unknown modulation: {modulation}")

    def _gen_ofdm(self) -> np.ndarray:
        """生成 OFDM 通信信号 (部分带宽, 约 10 MHz)

        采用类似 802.11 的子载波配置: 512 点 IFFT, 52 个有效子载波对称分布在
        DC 两侧 (排除 DC 与两侧保护带), 子载波间隔 = fs/512 ≈ 195 kHz,
        占用带宽 ≈ 52 * 195 kHz ≈ 10.2 MHz。

        通信信号只占部分带宽 (而非铺满 ±50 MHz), 这样转发式干扰的
        频率搬移才能在频谱上可见, 与通信信号本身区分开。
        """
        n_fft = self.OFDM_NFFT
        n_active = self.OFDM_N_ACTIVE
        cp_len = self.OFDM_CP_LEN

        # 有效子载波索引: DC 两侧各 n_active/2 个 (排除 DC 与两侧保护带)
        active_idx = (np.concatenate([
            np.arange(-n_active // 2, 0),        # -26 ... -1
            np.arange(1, n_active // 2 + 1),     # 1 ... 26
        ])) % n_fft                                # 映射到 0..n_fft-1

        sym_len = n_fft + cp_len
        n_symbols = max(1, self.signal_length // sym_len)

        signal_parts = []
        for _ in range(n_symbols):
            # 随机 QPSK 符号, 放在有效子载波上 (|symbol| = 1)
            symbols = (np.random.choice([-1, 1], n_active) +
                       1j * np.random.choice([-1, 1], n_active)) / np.sqrt(2)

            # 构造频域, IFFT → 时域
            X = np.zeros(n_fft, dtype=np.complex128)
            X[active_idx] = symbols
            ofdm_symbol = np.fft.ifft(X)

            # 归一化到单位 RMS 功率 (使 JSR/SNR 语义与其它干扰类型一致)
            rms = np.sqrt(np.mean(np.abs(ofdm_symbol) ** 2))
            ofdm_symbol = ofdm_symbol / rms

            # 加循环前缀
            cp = ofdm_symbol[-cp_len:]
            signal_parts.append(np.concatenate([cp, ofdm_symbol]))

        signal = np.concatenate(signal_parts)
        # 截断或填充至目标长度
        if len(signal) < self.signal_length:
            signal = np.pad(signal, (0, self.signal_length - len(signal)))
        else:
            signal = signal[:self.signal_length]
        return signal.astype(np.complex64)

    def _gen_qpsk(self) -> np.ndarray:
        """生成 QPSK 通信信号"""
        n_symbols = self.signal_length // 8
        symbols = (np.random.choice([-1, 1], n_symbols) +
                   1j * np.random.choice([-1, 1], n_symbols)) / np.sqrt(2)
        # 脉冲成型 (升余弦)
        samples_per_symbol = self.signal_length // n_symbols
        signal = np.repeat(symbols, samples_per_symbol)
        if len(signal) < self.signal_length:
            signal = np.pad(signal, (0, self.signal_length - len(signal)))
        else:
            signal = signal[:self.signal_length]
        # 简单低通滤波
        b, a = scipy_signal.butter(4, 0.1, 'low')
        signal = scipy_signal.lfilter(b, a, signal)
        return signal.astype(np.complex64)

    def _gen_fsk(self) -> np.ndarray:
        """生成 FSK 通信信号"""
        n_symbols = self.signal_length // 32
        symbols = np.random.choice([-1, 1], n_symbols)
        freq_dev = 5e6  # 频偏
        samples_per_symbol = self.signal_length // n_symbols

        phase = np.zeros(self.signal_length, dtype=np.float32)
        for i in range(n_symbols):
            start = i * samples_per_symbol
            end = min((i + 1) * samples_per_symbol, self.signal_length)
            freq = freq_dev * symbols[i]
            t_seg = np.arange(end - start) / self.sample_rate
            phase[start:end] = 2 * np.pi * freq * t_seg

        signal = np.exp(1j * np.cumsum(phase / self.sample_rate))
        return signal.astype(np.complex64)

    # ==================== 噪声 ====================

    def add_awgn(self, signal: np.ndarray, snr_db: float) -> np.ndarray:
        """
        添加加性高斯白噪声

        Parameters
        ----------
        signal : complex ndarray
        snr_db : SNR in dB

        Returns
        -------
        noisy_signal : complex ndarray
        """
        signal_power = np.mean(np.abs(signal) ** 2)
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise = np.sqrt(noise_power / 2) * (
            np.random.randn(*signal.shape) + 1j * np.random.randn(*signal.shape)
        )
        return signal + noise.astype(np.complex64)

    # ==================== 7种干扰信号生成 ====================

    def _scale_to_jsr(self, jamming: np.ndarray, comm_signal: np.ndarray,
                      jsr_db: float) -> np.ndarray:
        """按干信比缩放干扰信号功率"""
        comm_power = np.mean(np.abs(comm_signal) ** 2)
        if comm_power < 1e-12:
            comm_power = 1e-12
        jam_power = np.mean(np.abs(jamming) ** 2)
        if jam_power < 1e-12:
            jam_power = 1e-12
        target_jam_power = comm_power * (10 ** (jsr_db / 10))
        scale = np.sqrt(target_jam_power / jam_power)
        return jamming * scale

    def generate_multitone(self, comm_signal: np.ndarray,
                           params: InterferenceParams) -> np.ndarray:
        """
        多音干扰: 在干扰带宽内随机放置多个正弦波 (频点不规律)

        j(t) = Σ A * exp(j * (2π * f_k * t + φ_k))

        其中 f_k 在 [f_center - BW/2, f_center + BW/2] 内随机均匀分布。
        与梳状谱干扰的区别: 梳状谱是"等间隔规则梳齿", 多音是"频点任意",
        频谱上的规则性/不规则性是二者最本质的可区分特征。
        """
        f_center = params.center_freq
        num_tones = params.num_tones
        bandwidth = params.bandwidth

        # v2 配方 (2026-11-08): 保证相邻音可分辨, 消除"多音挤进 1~2 个 STFT bin
        # 退化成窄带"的物理歧义。带宽装不下 (n-1)*min_sep 时回退原行为
        # (保留小带宽覆盖, 与冻结测试集分布一致)。
        fs = self._place_tones(num_tones, f_center, bandwidth,
                               getattr(params, 'min_tone_sep', 0.0))

        jamming = np.zeros(self.signal_length, dtype=np.complex64)
        for f_k in fs:
            phase = np.random.uniform(0, 2 * np.pi)
            jamming += np.exp(1j * (2 * np.pi * f_k * self.t + phase))

        jamming = self._scale_to_jsr(jamming, comm_signal, params.jsr_db)
        return jamming

    @staticmethod
    def _place_tones(n, f_center, bandwidth, min_sep):
        """在 [f_c - bw/2, f_c + bw/2] 内放 n 个频点。

        min_sep <= 0 或带宽装不下时: 无约束随机 (v1 原行为)。
        否则先做 50 次拒绝采样; 失败则退化为"等距网格 + 抖动", 保证满足间距。
        """
        if min_sep <= 0 or n < 2 or bandwidth < (n - 1) * min_sep:
            return [f_center + np.random.uniform(-bandwidth / 2, bandwidth / 2)
                    for _ in range(n)]
        half = bandwidth / 2
        for _ in range(50):
            fs = np.sort(f_center + np.random.uniform(-half, half, size=n))
            if np.all(np.diff(fs) >= min_sep):
                return list(fs)
        # 回退: 等距铺满整个带宽 (间距 = bw/(n-1) >= min_sep),
        # 内部点加受限抖动, 抖动幅度取 slack/2 保证新间距仍 >= min_sep
        base = np.linspace(f_center - half, f_center + half, n)
        slack = bandwidth / (n - 1) - min_sep
        if slack > 1e-9:
            jit = np.random.uniform(-slack / 2, slack / 2, size=n)
            jit[0] = 0.0
            jit[-1] = 0.0
            base = base + jit
        return list(base)

    def generate_narrowband(self, comm_signal: np.ndarray,
                            params: InterferenceParams) -> np.ndarray:
        """
        窄带干扰: 带限高斯噪声, 带宽相对较窄

        j(t) = h_BPF(t) * n(t)
        n(t) ~ CN(0, σ²), 通过带通滤波器后频移到中心频率
        """
        f_center = params.center_freq
        bandwidth = params.bandwidth

        # 生成高斯噪声
        noise = np.random.randn(self.signal_length) + 1j * np.random.randn(self.signal_length)

        # 设计带通滤波器 (基带等效为低通)
        nyq = self.sample_rate / 2
        cutoff = bandwidth / 2 / nyq
        cutoff = np.clip(cutoff, 0.001, 0.99)
        b, a = scipy_signal.butter(6, cutoff, 'low')
        filtered = scipy_signal.lfilter(b, a, noise)

        # 频移到中心频率
        jamming = filtered * np.exp(1j * 2 * np.pi * f_center * self.t)
        jamming = self._scale_to_jsr(jamming, comm_signal, params.jsr_db)
        return jamming

    def generate_wideband(self, comm_signal: np.ndarray,
                          params: InterferenceParams) -> np.ndarray:
        """
        宽带/阻塞干扰: 宽带高斯噪声覆盖很大频段

        j(t) = n_wideband(t), 带宽通常占采样率的大部分
        """
        bandwidth = params.bandwidth

        # 宽带高斯噪声
        noise = np.random.randn(self.signal_length) + 1j * np.random.randn(self.signal_length)

        # 宽带低通滤波
        nyq = self.sample_rate / 2
        cutoff = bandwidth / 2 / nyq
        cutoff = np.clip(cutoff, 0.001, 0.99)
        b, a = scipy_signal.butter(4, cutoff, 'low')
        jamming = scipy_signal.lfilter(b, a, noise)

        # 频移到中心频率
        if params.center_freq != 0:
            jamming = jamming * np.exp(1j * 2 * np.pi * params.center_freq * self.t)

        jamming = self._scale_to_jsr(jamming, comm_signal, params.jsr_db)
        return jamming

    def generate_chirp(self, comm_signal: np.ndarray,
                       params: InterferenceParams) -> np.ndarray:
        """
        线性扫频干扰 (Chirp):

        j(t) = A * exp(j * 2π * (f_start * t + 0.5 * k * t²))

        其中 k = sweep_rate (Hz/s), 瞬时频率 f(t) = f_start + k*t
        """
        f_start = params.center_freq - params.bandwidth / 2
        sweep_rate = params.sweep_rate  # Hz/s

        # 瞬时相位: φ(t) = ∫ 2π * f(t) dt = 2π * (f_start * t + 0.5 * k * t²)
        instantaneous_phase = 2 * np.pi * (f_start * self.t + 0.5 * sweep_rate * self.t ** 2)
        jamming = np.exp(1j * instantaneous_phase.astype(np.float32))

        # 应用占空比
        if params.duty_cycle < 1.0:
            mask = self._duty_cycle_mask(params.duty_cycle)
            jamming = jamming * mask

        jamming = self._scale_to_jsr(jamming, comm_signal, params.jsr_db)
        return jamming

    def generate_comb(self, comm_signal: np.ndarray,
                      params: InterferenceParams) -> np.ndarray:
        """
        梳状谱干扰: 等间隔排列的多个窄带音调

        j(t) = Σ A * exp(j * (2π * (f_c + k * Δf) * t))

        类似多音但间隔均匀, 覆盖更宽频率范围
        """
        f_center = params.center_freq
        num_teeth = params.comb_teeth
        spacing = params.tone_spacing

        jamming = np.zeros(self.signal_length, dtype=np.complex64)
        for k in range(num_teeth):
            f_k = f_center + (k - (num_teeth - 1) / 2) * spacing
            jamming += np.exp(1j * (2 * np.pi * f_k * self.t))

        jamming = self._scale_to_jsr(jamming, comm_signal, params.jsr_db)
        return jamming

    def generate_direct_repeater(self, comm_signal: np.ndarray,
                                 params: InterferenceParams) -> np.ndarray:
        """
        直接转发干扰 (同频透明转发): 接收通信信号后延迟转发, 不做频率搬移

        j(t) = A * s(t - τ)

        直接转发 = 同频透明转发: 干扰信号与通信信号在同一频段 (基带中心附近),
        频谱上表现为"通信信号 + 自身延迟回波" (同频重叠, 有相干波纹)。
        与"调制转发"(把副本搬移到 center_freq) 的区别在于: 这里不做频率搬移。
        """
        delay_samples = int(params.repeater_delay * self.sample_rate)
        delay_samples = max(1, min(delay_samples, self.signal_length - 1))

        # 延迟转发 (同频, 不搬频)
        jamming = np.zeros(self.signal_length, dtype=np.complex64)
        jamming[delay_samples:] = comm_signal[:-delay_samples]

        # 加轻微相位噪声模拟实际转发失真 (不影响幅度谱)
        phase_noise = np.random.randn(self.signal_length) * 0.05
        jamming = jamming * np.exp(1j * phase_noise)

        jamming = self._scale_to_jsr(jamming, comm_signal, params.jsr_db)
        return jamming

    def generate_modulated_repeater(self, comm_signal: np.ndarray,
                                    params: InterferenceParams) -> np.ndarray:
        """
        调制转发干扰 (搬频转发): 接收通信信号后搬移到新频率转发

        j(t) = A * s(t - τ) * exp(j * 2π * f_c * t)

        调制转发 = 搬频转发: 把截获的通信信号副本搬移到 center_freq,
        与通信信号本身在频谱上分开 (形成两个分开的频带块)。
        这是转发式干扰里与"直接转发(同频)"最本质的区别。
        """
        delay_samples = int(params.repeater_delay * self.sample_rate)
        delay_samples = max(1, min(delay_samples, self.signal_length - 1))

        # 延迟转发
        jamming = np.zeros(self.signal_length, dtype=np.complex64)
        jamming[delay_samples:] = comm_signal[:-delay_samples]

        # 搬频转发: 把副本搬移到 center_freq
        jamming = jamming * np.exp(1j * 2 * np.pi * params.center_freq * self.t)

        jamming = self._scale_to_jsr(jamming, comm_signal, params.jsr_db)
        return jamming

    def _duty_cycle_mask(self, duty_cycle: float) -> np.ndarray:
        """生成占空比掩码: 周期性开关"""
        mask = np.zeros(self.signal_length, dtype=np.float32)
        period_samples = max(2, self.signal_length // 10)  # 10个周期
        on_samples = int(period_samples * duty_cycle)
        for start in range(0, self.signal_length, period_samples):
            end = min(start + on_samples, self.signal_length)
            mask[start:end] = 1.0
        return mask

    # ==================== 统一生成接口 ====================

    def generate_jamming(self, params: InterferenceParams,
                         comm_signal: Optional[np.ndarray] = None) -> np.ndarray:
        """
        根据参数生成干扰信号

        Parameters
        ----------
        params : InterferenceParams
        comm_signal : np.ndarray or None
            通信信号, 若为 None 则自动生成 OFDM 信号

        Returns
        -------
        jamming : np.ndarray, shape (signal_length,), dtype complex64
        """
        if comm_signal is None:
            comm_signal = self.generate_comm_signal()

        generators = {
            0: self.generate_multitone,
            1: self.generate_narrowband,
            2: self.generate_wideband,
            3: self.generate_chirp,
            4: self.generate_comb,
            5: self.generate_direct_repeater,
            6: self.generate_modulated_repeater,
        }

        if params.jamming_type not in generators:
            raise ValueError(f"Unknown jamming type: {params.jamming_type}")

        return generators[params.jamming_type](comm_signal, params)

    def generate_sample(self, params: InterferenceParams,
                        comm_signal: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        生成一个完整样本: 通信信号 + 干扰 + 噪声

        Returns
        -------
        sample : dict with keys:
            'x_iq': 含干扰+噪声的 IQ 信号, shape (2, signal_length)
            'x_iq_clean': 干净通信信号, shape (2, signal_length)
            'interference_type': int
            'bandwidth': float
            'center_freq': float
            'sweep_rate': float
            'jsr_db': float
            'snr_db': float
        """
        if comm_signal is None:
            comm_signal = self.generate_comm_signal()

        # 生成干扰
        jamming = self.generate_jamming(params, comm_signal)

        # 叠加: 通信信号 + 干扰
        combined = comm_signal + jamming

        # 添加噪声
        combined_noisy = self.add_awgn(combined, params.snr_db)

        # 转为 2 通道实数 IQ
        x_iq = np.stack([combined_noisy.real, combined_noisy.imag], axis=0).astype(np.float32)
        x_iq_clean = np.stack([comm_signal.real, comm_signal.imag], axis=0).astype(np.float32)

        return {
            'x_iq': x_iq,
            'x_iq_clean': x_iq_clean,
            'interference_type': params.jamming_type,
            'bandwidth': np.float32(params.bandwidth),
            'center_freq': np.float32(params.center_freq),
            'sweep_rate': np.float32(params.sweep_rate),
            'jsr_db': np.float32(params.jsr_db),
            'snr_db': np.float32(params.snr_db),
        }

    def random_params(self, jamming_type: Optional[int] = None,
                      snr_range: Tuple[float, float] = (-10, 30),
                      jsr_range: Tuple[float, float] = (-10, 20),
                      bw_range: Tuple[float, float] = (0.5e6, 20e6),
                      cf_range: Tuple[float, float] = (-40e6, 40e6),
                      sweep_factor_range: Tuple[float, float] = (1.0, 2.0)) -> InterferenceParams:
        """
        随机生成干扰参数

        Parameters
        ----------
        jamming_type : int or None
            若为 None 则随机选择一种干扰类型
        snr_range, jsr_range, bw_range, cf_range, sweep_factor_range:
            各参数的取值范围

        Returns
        -------
        InterferenceParams
        """
        if jamming_type is None:
            jamming_type = np.random.randint(0, 7)

        params = InterferenceParams(
            jamming_type=jamming_type,
            center_freq=np.random.uniform(*cf_range),
            bandwidth=np.random.uniform(*bw_range),
            sweep_rate=0.0,
            jsr_db=np.random.uniform(*jsr_range),
            snr_db=np.random.uniform(*snr_range),
            num_tones=np.random.randint(2, 8),
            tone_spacing=np.random.uniform(0.5e6, 5e6),
            comb_teeth=np.random.randint(3, 10),
            repeater_delay=np.random.uniform(0.5e-6, 10e-6),
            duty_cycle=np.random.uniform(0.5, 1.0),
        )

        # 线性扫频的扫频速率: 按带宽缩放, 窗口内扫过 sweep_factor × bandwidth
        if jamming_type == 3:
            T = self.signal_length / self.sample_rate
            sweep_factor = np.random.uniform(*sweep_factor_range)
            params.sweep_rate = sweep_factor * params.bandwidth / T
        else:
            params.sweep_rate = 0.0  # 非扫频类型设为 0

        # 转发类: 同频(直接)/搬频(调制) 的中心频率与带宽
        if jamming_type == 5:  # 直接转发 (同频)
            params.center_freq = 0.0
            params.bandwidth = self.comm_bandwidth
        elif jamming_type == 6:  # 调制转发 (搬频)
            params.center_freq = np.random.choice([-1, 1]) * np.random.uniform(15e6, 40e6)
            params.bandwidth = self.comm_bandwidth

        return params
