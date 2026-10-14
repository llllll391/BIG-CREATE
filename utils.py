"""
可视化 & 工具函数
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import torch
from typing import Optional, List, Dict

# 中文字体: matplotlib 默认 DejaVu Sans 没有 CJK 字形,
# 不设置的话混淆矩阵等图上的中文标签会全部渲染成方块
matplotlib.rcParams['font.sans-serif'] = [
    'Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'DejaVu Sans'
]
matplotlib.rcParams['axes.unicode_minus'] = False


# 干扰类型中文名
JAMMING_NAMES = [
    '多音干扰', '窄带干扰', '宽带干扰', '线性扫频干扰',
    '梳状谱干扰', '直接转发干扰', '调制转发干扰'
]


def plot_spectrogram(spec_2d: np.ndarray, title: str = '',
                     figsize: tuple = (12, 5), save_path: Optional[str] = None):
    """
    绘制双通道频谱图 (Re + Im)

    Parameters
    ----------
    spec_2d : ndarray, shape (2, F, T)
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    re = axes[0].imshow(spec_2d[0, :, :], aspect='auto', origin='lower',
                         cmap='viridis')
    axes[0].set_title('Real')
    axes[0].set_xlabel('Time Frame')
    axes[0].set_ylabel('Frequency Bin')
    fig.colorbar(re, ax=axes[0], shrink=0.8)

    im = axes[1].imshow(spec_2d[1, :, :], aspect='auto', origin='lower',
                         cmap='viridis')
    axes[1].set_title('Imaginary')
    axes[1].set_xlabel('Time Frame')
    axes[1].set_ylabel('Frequency Bin')
    fig.colorbar(im, ax=axes[1], shrink=0.8)

    fig.suptitle(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_power_spectrum(spec_2d: np.ndarray, title: str = '',
                        figsize: tuple = (10, 5), save_path: Optional[str] = None):
    """
    绘制功率谱 (log magnitude)
    """
    power = np.log10(np.sqrt(spec_2d[0, :, :] ** 2 + spec_2d[1, :, :] ** 2) + 1e-10)

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    im = ax.imshow(power, aspect='auto', origin='lower', cmap='hot')
    ax.set_title(title)
    ax.set_xlabel('Time Frame')
    ax.set_ylabel('Frequency Bin')
    fig.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_iq_waveform(iq_2d: np.ndarray, title: str = '',
                     figsize: tuple = (12, 4), save_path: Optional[str] = None):
    """
    绘制 IQ 时域波形
    """
    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)

    axes[0].plot(iq_2d[0, :], linewidth=0.5)
    axes[0].set_ylabel('I (Real)')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(iq_2d[1, :], linewidth=0.5)
    axes[1].set_ylabel('Q (Imag)')
    axes[1].set_xlabel('Sample')
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    title: str = 'Confusion Matrix',
    normalize: bool = True,
    figsize: tuple = (10, 8),
    save_path: Optional[str] = None,
):
    """绘制混淆矩阵"""
    if normalize and cm.sum(axis=1)[0] > 0:
        cm_display = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    else:
        cm_display = cm

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm_display, cmap='Blues', vmin=0, vmax=1)

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.set_yticklabels(class_names)
    ax.set_xlabel('Prediction')
    ax.set_ylabel('Target')
    ax.set_title(title)

    # 在每个格子中标注数值
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            color = 'white' if cm_display[i, j] > 0.5 else 'black'
            ax.text(j, i, f'{cm_display[i, j]:.2f}',
                    ha='center', va='center', color=color, fontsize=8)

    fig.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_training_curves(
    history: Dict[str, list],
    save_dir: str,
):
    """绘制训练曲线"""
    epochs = range(1, len(history['train_loss']) + 1)

    # Loss
    plt.figure(figsize=(10, 4))
    plt.plot(epochs, history['train_loss'], label='Train Loss')
    plt.plot(epochs, history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{save_dir}/loss_curve.png', dpi=150, bbox_inches='tight')
    plt.close()

    # Classification Accuracy
    plt.figure(figsize=(10, 4))
    plt.plot(epochs, history['train_cls_acc'], label='Train Cls Acc')
    plt.plot(epochs, history['val_cls_acc'], label='Val Cls Acc')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Classification Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{save_dir}/cls_acc_curve.png', dpi=150, bbox_inches='tight')
    plt.close()

    # Regression MAE
    plt.figure(figsize=(10, 4))
    plt.plot(epochs, history['train_reg_mae'], label='Train MAE')
    plt.plot(epochs, history['val_reg_mae'], label='Val MAE')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.title('Regression MAE (Parameter Estimation Error)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{save_dir}/reg_mae_curve.png', dpi=150, bbox_inches='tight')
    plt.close()

    # Learning Rate
    if history.get('lr'):
        plt.figure(figsize=(10, 4))
        plt.plot(epochs, history['lr'])
        plt.xlabel('Epoch')
        plt.ylabel('Learning Rate')
        plt.title('Learning Rate Schedule')
        plt.grid(True, alpha=0.3)
        plt.savefig(f'{save_dir}/lr_curve.png', dpi=150, bbox_inches='tight')
        plt.close()


def generate_sample_visualization(
    gen, params, output_path: str = 'sample_vis.png'
):
    """
    生成单个干扰样本的完整可视化
    """
    sample = gen.generate_sample(params)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    # 干净信号频谱
    clean_spec = sample['x_iq_clean']
    power_clean = np.log10(np.sqrt(clean_spec[0, :] ** 2 + clean_spec[1, :] ** 2) + 1e-10)
    axes[0, 0].plot(clean_spec[0, ::10], clean_spec[1, ::10], '.', alpha=0.3, markersize=1)
    axes[0, 0].set_title('Clean Signal Constellation')
    axes[0, 0].set_xlabel('I')
    axes[0, 0].set_ylabel('Q')
    axes[0, 0].grid(True, alpha=0.3)

    # 含干扰+噪声信号星座图
    noisy = sample['x_iq']
    axes[0, 1].plot(noisy[0, ::10], noisy[1, ::10], '.', alpha=0.3, markersize=1, color='red')
    axes[0, 1].set_title('Signal + Interference + Noise')
    axes[0, 1].set_xlabel('I')
    axes[0, 1].set_ylabel('Q')
    axes[0, 1].grid(True, alpha=0.3)

    # 功率谱
    axes[1, 0].plot(power_clean, alpha=0.5, label='Clean')
    power_noisy = np.log10(np.sqrt(noisy[0, :] ** 2 + noisy[1, :] ** 2) + 1e-10)
    axes[1, 0].plot(power_noisy, alpha=0.5, label='+Interference')
    axes[1, 0].set_title('Power Spectrum (Time Domain)')
    axes[1, 0].set_xlabel('Sample')
    axes[1, 0].set_ylabel('log10 Power')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # FFT 频谱
    fft_clean = np.fft.fftshift(np.abs(np.fft.fft(sample['x_iq_clean'][0, :] +
                                                   1j * sample['x_iq_clean'][1, :])))
    fft_noisy = np.fft.fftshift(np.abs(np.fft.fft(noisy[0, :] + 1j * noisy[1, :])))
    axes[1, 1].plot(fft_clean, alpha=0.5, label='Clean')
    axes[1, 1].plot(fft_noisy, alpha=0.5, label='+Interference')
    axes[1, 1].set_title('Frequency Spectrum (FFT)')
    axes[1, 1].set_xlabel('Frequency Bin')
    axes[1, 1].set_ylabel('Magnitude')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    type_name = JAMMING_NAMES[params.jamming_type]
    fig.suptitle(
        f'{type_name}\n'
        f'BW={params.bandwidth/1e6:.1f}MHz, CF={params.center_freq/1e6:.1f}MHz, '
        f'SR={params.sweep_rate/1e9:.1f}GHz/s, JSR={params.jsr_db:.1f}dB, SNR={params.snr_db:.1f}dB'
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    return fig
