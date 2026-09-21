"""
PyTorch Dataset 类 — 加载干扰 IQ 信号数据集

文件命名: Interf_sample{ID}_type{T}_bw{BW}_cf{CF}_sr{SR}_jsr{JSR}_snr{SNR}.pt
数据格式: dict with keys x_iq, y_type, bandwidth, center_freq, sweep_rate, jsr, snr
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset


class InterferenceDataset(Dataset):
    """
    干扰信号数据集

    Parameters
    ----------
    path : str
        数据目录
    transform : callable or None
        IQ → 频谱图变换
    device : torch.device or None
    """

    def __init__(self, path: str, transform=None, device=None):
        self.path = path
        self.transform = transform
        self.device = device

        # 递归扫描数据文件 (支持子目录)
        self.files = []
        for root, dirs, files in os.walk(path):
            for f in files:
                if f.endswith('.pt') and f.startswith('Interf_sample'):
                    rel_path = os.path.relpath(os.path.join(root, f), path)
                    self.files.append(rel_path)

        if len(self.files) == 0:
            raise FileNotFoundError(f"No interference .pt files found in {path}")

        # 从文件名解析标签
        self.type_labels = []       # 干扰类型 (0-6)
        self.bandwidths = []        # 干扰带宽 (Hz)
        self.center_freqs = []      # 中心频率 (Hz)
        self.sweep_rates = []       # 扫频速率 (Hz/s)
        self.jsrs = []              # 干信比 (dB)
        self.snrs = []              # 信噪比 (dB)

        for rel_path in self.files:
            filename = os.path.basename(rel_path)
            parts = filename.replace('.pt', '').split('_')
            for p in parts:
                if p.startswith('type'):
                    self.type_labels.append(int(p[4:]))
                elif p.startswith('bw'):
                    self.bandwidths.append(float(p[2:]))
                elif p.startswith('cf'):
                    self.center_freqs.append(float(p[2:]))
                elif p.startswith('sr'):
                    self.sweep_rates.append(float(p[2:]))
                elif p.startswith('jsr'):
                    self.jsrs.append(float(p[3:]))
                elif p.startswith('snr'):
                    self.snrs.append(float(p[3:]))

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        rel_path = self.files[idx]
        filename = os.path.basename(rel_path)
        sample_id = int(filename.split('_')[1][6:])  # sample ID
        data_dict = torch.load(os.path.join(self.path, rel_path),
                               map_location='cpu', weights_only=True)

        iq_data = data_dict['x_iq']
        target_type = data_dict['y_type']
        target_bw = data_dict['bandwidth']
        target_cf = data_dict['center_freq']
        target_sr = data_dict['sweep_rate']
        target_jsr = data_dict['jsr']
        target_snr = data_dict['snr']

        # IQ → 频谱图变换
        if self.transform:
            if self.device:
                iq_data = iq_data.to(device=self.device)
            transformed = self.transform(iq_data)
        else:
            transformed = None

        return {
            'iq_data': iq_data,           # (2, N)
            'spec': transformed,          # (2, F, T) or None
            'type_label': target_type,    # int
            'bandwidth': target_bw,       # float
            'center_freq': target_cf,     # float
            'sweep_rate': target_sr,      # float
            'jsr': target_jsr,            # float
            'snr': target_snr,            # float
            'sample_id': sample_id,       # int
        }

    # === 访问器方法 (兼容现有项目模式) ===

    def get_type_labels(self):
        return self.type_labels

    def get_bandwidths(self):
        return self.bandwidths

    def get_center_freqs(self):
        return self.center_freqs

    def get_sweep_rates(self):
        return self.sweep_rates

    def get_snrs(self):
        return self.snrs

    def get_files(self):
        return self.files

    # === 类信息 ===

    @property
    def num_classes(self) -> int:
        return len(set(self.type_labels))

    @property
    def class_names(self) -> list:
        return [
            '多音干扰', '窄带干扰', '宽带干扰', '线性扫频干扰',
            '梳状谱干扰', '直接转发干扰', '调制转发干扰'
        ]


class TransformSpectrogram(torch.nn.Module):
    """
    IQ 复数信号 → 2D 频谱图变换

    优先使用 torchaudio.Spectrogram (GPU 加速),
    若不可用则 fallback 到 scipy STFT (CPU)
    """

    def __init__(self, device, n_fft=256, win_length=256, hop_length=64,
                 power=None, normalized=False, center=False, onesided=False,
                 spec_mode='log_std'):
        """
        spec_mode : 'raw' | 'log_std'
            'raw'      — 原始做法: 复数谱实部/虚部除以窗长。
                         数值量级仅 1e-3, 且各类样本动态范围相差 10 倍以上,
                         网络容易靠"信号整体幅度"走捷径, 训练也不稳定。
            'log_std'  — 幅度取 20log10 转成 dB, 再做逐样本标准化;
                         第二通道放相位/π。两个通道都落在 O(1),
                         动态范围被压平, 网络被迫去学时频结构。
        """
        super().__init__()
        self.device = device
        self.spec_mode = spec_mode
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.center = center
        self.onesided = onesided
        self.normalized = normalized

        self._use_torchaudio = False
        try:
            from torchaudio.transforms import Spectrogram
            self.spec = Spectrogram(
                n_fft=n_fft, win_length=win_length, hop_length=hop_length,
                power=power, normalized=normalized, center=center,
                onesided=onesided
            ).to(device=device)
            self._use_torchaudio = True
        except (ImportError, ModuleNotFoundError):
            pass

        if not self._use_torchaudio:
            # Scipy fallback
            import scipy.signal as _scipy_signal
            self._scipy_signal = _scipy_signal
            self._window = torch.hann_window(win_length)

    def forward(self, iq_signal: torch.Tensor) -> torch.Tensor:
        """
        IQ → Spectrogram

        Input:  (2, N)  — real and imag channels
        Output: (2, n_fft, T) — real and imag parts of complex spectrogram
        """
        if self._use_torchaudio:
            complex_sig = iq_signal[0, :] + 1j * iq_signal[1, :]
            spec = self.spec(complex_sig)
            spec = torch.view_as_real(spec)     # (F, T, 2)
            spec = torch.moveaxis(spec, 2, 0)   # (2, F, T)
            spec = spec / self.win_length
            return self._postprocess(spec)
        else:
            # Scipy fallback
            iq_np = iq_signal.cpu().numpy()
            complex_sig = iq_np[0, :] + 1j * iq_np[1, :]
            window = self._window.numpy()

            f, t, Zxx = self._scipy_signal.stft(
                complex_sig,
                nperseg=self.n_fft,
                noverlap=self.n_fft - self.hop_length,
                window=window,
                return_onesided=self.onesided,
                boundary=None,
            )
            # Zxx: (n_fft, T)
            spec = np.stack([Zxx.real, Zxx.imag], axis=0)  # (2, n_fft, T)
            spec = spec / self.win_length
            spec = torch.from_numpy(spec.astype(np.float32)).to(self.device)
            return self._postprocess(spec)

    def _postprocess(self, spec: torch.Tensor) -> torch.Tensor:
        """
        spec: (2, F, T) — [实部, 虚部]

        'raw'     : 原样返回
        'log_std' : 通道0 = 逐样本标准化的 dB 幅度, 通道1 = 相位/π
        """
        if self.spec_mode == 'raw':
            return spec
        if self.spec_mode != 'log_std':
            raise ValueError(f"Unknown spec_mode: {self.spec_mode}")

        re, im = spec[0], spec[1]
        mag = torch.sqrt(re * re + im * im)

        db = 20.0 * torch.log10(mag + 1e-8)
        db = (db - db.mean()) / (db.std() + 1e-8)

        phase = torch.atan2(im, re) / 3.141592653589793

        return torch.stack([db, phase], dim=0)
