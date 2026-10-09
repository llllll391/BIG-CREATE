"""
一次性预计算 STFT 频谱图, 存成单个 tensor 文件。

为什么需要: 训练时每个样本每个 epoch 都要 torch.load + scipy STFT 现算,
        10500 个样本单线程串行读盘 + 算谱, 一个 epoch 要 4~8 分钟。
        这里把频谱图算一次存成 (N,2,256,61) 的大 tensor, 训练直接读内存,
        30 个 epoch 从 3 小时降到几分钟。

Usage:
    python precompute_spectrograms.py
"""
import os
import sys
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import InterferenceDataset, TransformSpectrogram


def main(data_dir='data/interference_dataset', out_path='data/interference_dataset/specs.pt',
         n_fft=256, hop_length=64, spec_mode='log_std'):
    transform = TransformSpectrogram(
        device=torch.device('cpu'), n_fft=n_fft, win_length=n_fft,
        hop_length=hop_length, spec_mode=spec_mode,
    )
    ds = InterferenceDataset(path=data_dir, transform=transform,
                             device=torch.device('cpu'))

    specs, types, bws, cfs, srs, jsrs, snrs, ids = [], [], [], [], [], [], [], []
    for i in tqdm(range(len(ds)), desc='Precompute STFT'):
        item = ds[i]
        specs.append(item['spec'])          # (2, F, T)
        types.append(int(item['type_label']))
        bws.append(float(item['bandwidth']))
        cfs.append(float(item['center_freq']))
        srs.append(float(item['sweep_rate']))
        jsrs.append(float(item['jsr']))
        snrs.append(float(item['snr']))
        ids.append(int(item['sample_id']))

    spec_t = torch.stack(specs)  # (N, 2, F, T)
    torch.save({
        'spec': spec_t,
        'type': torch.tensor(types, dtype=torch.long),
        'bandwidth': torch.tensor(bws, dtype=torch.float32),
        'center_freq': torch.tensor(cfs, dtype=torch.float32),
        'sweep_rate': torch.tensor(srs, dtype=torch.float32),
        'jsr': torch.tensor(jsrs, dtype=torch.float32),
        'snr': torch.tensor(snrs, dtype=torch.float32),
        'sample_id': torch.tensor(ids, dtype=torch.long),
    }, out_path)
    print(f'\nSaved {len(ds)} samples -> {out_path}  (spec shape {tuple(spec_t.shape)})')


if __name__ == '__main__':
    main()
