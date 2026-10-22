# -*- coding: utf-8 -*-
"""
给队长的拍板证据图 —— 方案 §2.2 的可视化版本。
================================================
图 1: 最强源识别率 vs 源间功率差 (gap)
      含 90% 识别门线 + 随机猜测基线 (0.5) + 各档样本数。
      依据: 首次破 90% 出现在 gap >= 25 dB (n=24, 点估计需谨慎)。
图 2: 三档门与源间功率差的对齐示意
      识别门 (gap>=20~25 dB) / 生效门 (次源低>=10 dB) / 物理上限线
      10*log10(n/(n-1)): 2源 3.0 dB, 3源 1.8 dB —— 只抑制最强源的硬上限。

用法:
    python cluster_sim/plot_gates_evidence.py [--ckpt m123_ce.pt] [--out figs/]
"""
import os
import sys
import argparse

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from torch.utils.data import random_split  # noqa: E402
from train_v2 import create_se_cnn  # noqa: E402

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

GAP_BINS = [(0, 2), (2, 4), (4, 6), (6, 8), (8, 10),
            (10, 13), (13, 16), (16, 20), (20, 25), (25, 99)]
GATE_ACC = 0.90


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--specs', default='data/multi_specs.pt')
    ap.add_argument('--seed', type=int, default=123)
    ap.add_argument('--ckpt', default='m123_ce.pt')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figs'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    data = torch.load(args.specs, map_location='cpu', weights_only=False)
    spec, y = data['spec'].float(), data['type'].long()
    ns, gap = data['n_sources'].long(), data['jsr_gap'].float()
    N = spec.shape[0]
    n_test, n_val = int(N * 0.2), int(N * 0.1)
    _, _, test_ds = random_split(torch.arange(N), [N - n_val - n_test, n_val, n_test],
                                 generator=torch.Generator().manual_seed(args.seed))
    idx = torch.tensor(test_ds.indices)
    yt, gt, st = y[idx], gap[idx], spec[idx]

    m = create_se_cnn(variant='small', use_sam=False)
    m.load_state_dict(torch.load(args.ckpt, map_location='cpu', weights_only=True))
    m.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(st), 64):
            preds.append(m(st[i:i + 64])['class_logits'].argmax(1))
    pred = torch.cat(preds)
    ok = (pred == yt).float()

    # ---------- 图 1: 识别率 vs gap ----------
    xs, ys, ns_, counts = [], [], [], []
    m_multi = (ns[idx] >= 2)
    for lo, hi in GAP_BINS:
        m_ = m_multi & (gt >= lo) & (gt < hi)
        n = int(m_.sum())
        if n > 20:
            xs.append((lo + min(hi, 30)) / 2)
            ys.append(float(ok[m_].mean()))
            ns_.append(f'{lo}-{min(hi, 30)}')
            counts.append(n)

    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    ax.plot(xs, ys, 'o-', color='#c0392b', lw=2, ms=7, zorder=3, label='m123_ce (CE主导源重训)')
    for x, y_, c in zip(xs, ys, counts):
        ax.annotate(f'{c}', (x, y_), textcoords='offset points', xytext=(0, -16),
                    ha='center', fontsize=8, color='gray')
    ax.axhline(GATE_ACC, ls='--', color='#2c3e50', lw=1.5, label=f'识别门 {GATE_ACC:.0%}')
    ax.axhline(0.5, ls=':', color='#7f8c8d', lw=1.2, label='随机猜测基线 (2选1 = 0.5)')
    ax.axvspan(25, 30, alpha=0.12, color='#27ae60')
    ax.text(26.9, 0.30, '首次破 90%\n(gap≥25dB, n=24)', ha='center', fontsize=9, color='#27ae60')
    ax.set_xlabel('源间功率差 gap (dB)')
    ax.set_ylabel('最强源识别率')
    ax.set_title('最强源识别率 vs 源间功率差 —— 识别门只有靠撑开功率差才能过')
    ax.set_ylim(0, 1.05)
    ax.legend(loc='lower right', fontsize=9)
    fig.tight_layout()
    p1 = os.path.join(args.out, 'gap_vs_acc.png')
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    # ---------- 图 2: 三档门统一被"源间功率差"支配 ----------
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    # 只抑制最强源的物理上限 10*log10(n/(n-1))
    for n_src, c, lbl in ((2, '#e67e22', '2源等功率上限 3.0 dB'),
                          (3, '#8e44ad', '3源等功率上限 1.8 dB')):
        ax.axhline(10 * np.log10(n_src / (n_src - 1)), ls=':', color=c, lw=2, label=lbl)
    ax.axhline(10, ls='--', color='#2c3e50', lw=1.5, label='生效门 10 dB')
    # oracle 实测
    ax.plot([1, 2, 3], [None, None, None])  # 占位
    ax.scatter([3], [3.89], marker='*', s=200, color='#c0392b', zorder=4,
               label='oracle 实测中位 3.89 dB (3源)')
    ax.text(3, 4.25, '识别全对也到不了门\n→ 不是识别的锅, 是物理', ha='center',
            fontsize=9, color='#c0392b')
    ax.set_xlabel('同时到达的干扰源数 (等功率情形)')
    ax.set_ylabel('只抑制最强源时的 SIR 改善 (dB)')
    ax.set_title('"只抑制最强源"的物理上限 vs 生效门 —— 定向波束是唯一解')
    ax.set_xticks([2, 3])
    ax.set_ylim(0, 12)
    ax.legend(loc='upper right', fontsize=9)
    fig.tight_layout()
    p2 = os.path.join(args.out, 'sir_limit_vs_gate.png')
    fig.savefig(p2, dpi=150)
    plt.close(fig)

    print(f'图1 {p1}')
    print(f'图2 {p2}')


if __name__ == '__main__':
    main()
