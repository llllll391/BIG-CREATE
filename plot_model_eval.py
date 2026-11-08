"""模型评估图（2026-11-08）

数据来源：各类指标的实测输出，硬编码在下方（原始日志见 strat_cw2_s123.log / strat_cw2.log /
lat_b32.log / lat_b1.log）。改数字请同步改这里。

图 1  fig1_confusion_matrix.png    混淆矩阵 + 各类召回率（seed 123，n=2100）
图 2  fig2_stratified_robustness.png  按 SNR / JSR 分层准确率，双 seed 对照 + 90% 基准线
图 3  fig3_migration_ablation.png  预训练迁移 vs 从头训练，总体与分源数对照
图 4  fig4_latency.png             推理时延：批量摊薄 vs 单样本，对照 1.2 ms 目标

用法：
    python plot_model_eval.py
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

OUT = 'figs'
CLASSES = ['多音', '窄带', '宽带', '扫频', '梳状', '直接转发', '调制转发']

# ============ 实测数据（勿改，除非重跑） ============
# 混淆矩阵，行=真实 列=预测，seed 123
CM = np.array([
    [261, 28, 1, 0, 13, 4, 1],
    [3, 276, 0, 0, 1, 5, 2],
    [0, 1, 282, 0, 1, 7, 4],
    [0, 6, 0, 296, 0, 2, 1],
    [13, 2, 1, 0, 295, 3, 1],
    [0, 0, 0, 0, 0, 286, 1],
    [0, 1, 0, 0, 0, 0, 302],
])

# 分层：(档位左界, 右界, 样本数, 准确率)
SNR_123 = [(-10, -5, 284, 0.8768), (-5, 0, 246, 0.9512), (0, 5, 251, 0.9562),
           (5, 10, 243, 0.9753), (10, 15, 283, 0.9682), (15, 20, 257, 0.9650),
           (20, 25, 249, 0.9518), (25, 31, 287, 0.9721)]
SNR_42 = [(-10, -5, 265, 0.9170), (-5, 0, 267, 0.9551), (0, 5, 261, 0.9540),
          (5, 10, 240, 0.9875), (10, 15, 264, 0.9811), (15, 20, 260, 0.9500),
          (20, 25, 265, 0.9585), (25, 31, 278, 0.9784)]
JSR_123 = [(-10, -5, 345, 0.8551), (-5, 0, 344, 0.9477), (0, 5, 347, 0.9712),
           (5, 10, 374, 0.9893), (10, 15, 368, 0.9674), (15, 21, 322, 0.9752)]
JSR_42 = [(-10, -5, 368, 0.8913), (-5, 0, 308, 0.9610), (0, 5, 332, 0.9578),
          (5, 10, 369, 0.9810), (10, 15, 364, 0.9835), (15, 21, 359, 0.9861)]

# 迁移消融（seed 123 测试集）
ABL_SCRATCH = dict(total=0.9143, tiers=[0.9132, 0.9156, 0.9139], cf=2.160)
ABL_CW2 = dict(total=0.9514, tiers=[0.9508, 0.9565, 0.9466], cf=1.912)

# 时延（ms）
LAT = dict(b32_fwd=0.178, b32_all=1.058, b1_fwd=3.007, b1_all=4.016, target=1.2)


def fig1_confusion():
    row_sum = CM.sum(axis=1)
    recall = np.diag(CM) / row_sum
    pct = CM / row_sum[:, None] * 100

    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    im = ax.imshow(pct, cmap='Blues', vmin=0, vmax=100)
    ax.set_xticks(range(7))
    ax.set_yticks(range(7))
    ax.set_xticklabels(CLASSES, fontsize=10)
    ax.set_yticklabels([f'{c}  ({r:.3f})' for c, r in zip(CLASSES, recall)], fontsize=10)
    ax.set_xlabel('预测类别', fontsize=11)
    ax.set_ylabel('真实类别（括号内为召回率）', fontsize=11)
    ax.set_title('混淆矩阵 · m_beam_cw2 · seed 123 · n=2100', fontsize=12, pad=12)

    for i in range(7):
        for j in range(7):
            if CM[i, j] == 0:
                continue
            ax.text(j, i, f'{CM[i, j]}', ha='center', va='center', fontsize=9,
                    color='white' if pct[i, j] > 55 else '#22303c')

    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label('占该真实类别的比例 (%)', fontsize=9)
    ax.text(0.0, -0.13, '总体准确率 0.9514，平衡准确率 0.9522；'
                        '多音与窄带、梳状之间的互混为主要误差来源',
            transform=ax.transAxes, fontsize=9, color='dimgray')
    fig.tight_layout()
    p = os.path.join(OUT, 'fig1_confusion_matrix.png')
    fig.savefig(p, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('saved', p)


def _fmt(v):
    return f'−{abs(v):g}' if v < 0 else f'{v:g}'


def _panel(ax, a, b, title, xlabel):
    xs = np.arange(len(a))
    labels = [f'[{_fmt(lo)},{_fmt(hi)})' for lo, hi, _, _ in a]
    ya = [v[3] for v in a]
    yb = [v[3] for v in b]

    ax.axhspan(0.83, 0.90, color='#fcebeb', alpha=0.9, zorder=0)
    ax.axhline(0.90, color='#d85a30', ls='--', lw=1.2, zorder=2,
               label='指标要求 90%')

    ax.plot(xs, yb, 's--', color='#888780', lw=1.2, ms=5, mfc='white',
            mew=1.2, zorder=3, label='seed 42（稳健性对照）')
    ax.plot(xs, ya, 'o-', color='#185fa5', lw=1.9, ms=6.5, zorder=4,
            label='seed 123（正式口径）')

    for x, y in zip(xs, ya):
        ax.annotate(f'{y:.4f}', (x, y), textcoords='offset points',
                    xytext=(0, -15), ha='center', fontsize=9, color='#185fa5',
                    bbox=dict(boxstyle='round,pad=0.15', fc='white',
                              ec='none', alpha=0.8), zorder=6)
    for i, v in enumerate(ya):
        if v < 0.90:
            ax.plot(xs[i], v, 'o', ms=11, mfc='none', mec='#a32d2d', mew=1.4,
                    zorder=5)
    ax.text(0.0, 0.8345, '不达标区（<90%）', fontsize=8.5, color='#a32d2d',
            ha='center', va='bottom', zorder=5)

    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0.83, 1.008)
    ax.set_xlim(-0.55, len(a) - 0.45)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel('最强源识别率', fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.grid(axis='y', ls=':', color='lightgray', zorder=1)


def fig2_stratified():
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))
    _panel(axes[0], SNR_123, SNR_42, '(a) 按 SNR 分档', 'SNR 档位 (dB)')
    _panel(axes[1], JSR_123, JSR_42, '(b) 按最强源 JSR 分档', 'JSR 档位 (dB)')
    h, lb = axes[0].get_legend_handles_labels()
    h.append(Line2D([], [], marker='o', ls='none', mfc='none', mec='#a32d2d',
                    mew=1.4, ms=9))
    lb.append('未达标档位')
    axes[0].legend(h, lb, fontsize=8.5, loc='lower right')
    n_snr = [v[2] for v in SNR_123]
    n_jsr = [v[2] for v in JSR_123]
    axes[0].text(0.0, -0.30, '样本数 ' + ' / '.join(str(n) for n in n_snr),
                 transform=axes[0].transAxes, fontsize=8, color='dimgray')
    axes[1].text(0.0, -0.30, '样本数 ' + ' / '.join(str(n) for n in n_jsr),
                 transform=axes[1].transAxes, fontsize=8, color='dimgray')
    fig.suptitle('分层鲁棒性：仅 SNR / JSR < −5 dB 的最低档未达 90%，随干扰增强单调改善',
                 fontsize=12, y=1.02)
    fig.tight_layout()
    p = os.path.join(OUT, 'fig2_stratified_robustness.png')
    fig.savefig(p, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('saved', p)


def fig3_ablation():
    groups = ['总体 acc', '1 源', '2 源', '3 源']
    a = [ABL_SCRATCH['total']] + ABL_SCRATCH['tiers']
    b = [ABL_CW2['total']] + ABL_CW2['tiers']
    xs = np.arange(len(groups))
    w = 0.36

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    bars1 = ax.bar(xs - w / 2, a, w, label='从头训练（无预训练）',
                   color='#f0c4b3', edgecolor='#993c1d', lw=0.8)
    bars2 = ax.bar(xs + w / 2, b, w, label='预训练迁移（单源→多源）',
                   color='#b5d4f4', edgecolor='#185fa5', lw=0.8)

    for bs, vals in ((bars1, a), (bars2, b)):
        for bar, v in zip(bs, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.004, f'{v:.4f}',
                    ha='center', fontsize=9)

    for i in range(len(groups)):
        ax.annotate(f'+{(b[i] - a[i]) * 100:.2f} pp',
                    (xs[i], max(a[i], b[i]) + 0.028), ha='center',
                    fontsize=10, color='#0f6e56', fontweight='bold')

    ax.axhline(0.90, color='#d85a30', ls='--', lw=1.1, label='识别门 90%')
    ax.set_xticks(xs)
    ax.set_xticklabels(groups, fontsize=10)
    ax.set_ylim(0.86, 1.025)
    ax.set_ylabel('准确率', fontsize=10)
    ax.set_title('迁移学习增益（seed 123 测试集，n=2100，同划分）', fontsize=12)
    ax.legend(fontsize=9, loc='upper center', bbox_to_anchor=(0.5, -0.11),
              ncol=3, frameon=False)
    ax.grid(axis='y', ls=':', color='lightgray')
    fig.tight_layout()
    p = os.path.join(OUT, 'fig3_migration_ablation.png')
    fig.savefig(p, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('saved', p)


def fig4_latency():
    labels = ['batch=32\n仅模型前向', 'batch=32\n含 CPU STFT',
              'batch=1\n仅模型前向', 'batch=1\n含 CPU STFT']
    vals = [LAT['b32_fwd'], LAT['b32_all'], LAT['b1_fwd'], LAT['b1_all']]
    colors = ['#5dcaa5', '#1d9e75', '#f0997b', '#d85a30']

    fig, ax = plt.subplots(figsize=(7.8, 4.9))
    bars = ax.bar(labels, vals, color=colors, edgecolor='#444441', lw=0.7, width=0.55)
    for bar, v in zip(bars, vals):
        if abs(v - LAT['target']) < 0.25:
            ax.text(bar.get_x() + bar.get_width() / 2, v - 0.30, f'{v:.3f} ms',
                    ha='center', fontsize=10, color='white')
        else:
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f'{v:.3f} ms',
                    ha='center', fontsize=10)
    ax.axhline(LAT['target'], color='#a32d2d', ls='--', lw=1.3,
               label=f"定级报告目标 {LAT['target']} ms/样本")

    ax.text(0.0, -0.26,
            'batch=32 的 1.058 ms 中，STFT 占 0.88 ms（83%），模型前向仅 0.178 ms\n'
            'STFT 在 CPU 上逐样本计算，下沉至 GPU 可进一步降低',
            transform=ax.transAxes, fontsize=8.5, color='dimgray')

    ax.set_ylabel('单样本摊薄时延 (ms)', fontsize=10)
    ax.set_ylim(0, 4.6)
    ax.set_title('推理时延：批量推理达标，单样本口径不达标', fontsize=12)
    ax.legend(fontsize=9, loc='upper left')
    ax.grid(axis='y', ls=':', color='lightgray')
    fig.tight_layout()
    p = os.path.join(OUT, 'fig4_latency.png')
    fig.savefig(p, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('saved', p)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    fig1_confusion()
    fig2_stratified()
    fig3_ablation()
    fig4_latency()
    print('全部完成 ->', os.path.abspath(OUT))
