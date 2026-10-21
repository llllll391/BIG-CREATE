# -*- coding: utf-8 -*-
"""
主指标诊断工具 —— 目标③ 验收门的核心评估脚本
================================================
队长 2026-10-21 拍板的口径:
    抗干扰成功 = 三档门, 其中识别门(前置)为
        "最强源识别率 >= 90%, 1源/2源/3源 三档分开报, 不许只报单源"
    主指标 = 最强源识别率, 不是 macro-F1。

本脚本回答一个前置问题: 主指标到底被什么卡住?
    - 假设 A: 最强源的绝对强度 (JNR = JSR + SNR) 太低, 淹没在噪声里
    - 假设 B: 源间功率差太小, 分不出谁是老大

实测结论 (seed 123, 10500 样本, 测试集 2100):
    假设 A 不成立 —— JNR 从 -inf 拉到 +20 dB, 准确率几乎是一条平线 (0.71 -> 0.71)。
    假设 B 成立 —— 源间功率差从 0 dB 拉到 15 dB, 准确率 0.45 -> 0.81 单调上升。
    即: 干扰再强也没用, 两个干扰源一样强就分不出谁是老大。
    这直接决定了 §二 场景改造必须做"定向波束干扰资源分配":
    用天线方向图把源间功率差撑开, 而不是靠堆训练量。

用法:
    python eval_main_metric.py --ckpt data/best_model_small_v2.pt m123_ce.pt
    python eval_main_metric.py --specs data/multi_specs.pt --seed 123 --ckpt m123_ce.pt
"""
import sys
import os
import argparse

import torch
from torch.utils.data import random_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_v2 import create_se_cnn  # noqa: E402


def main():
    ap = argparse.ArgumentParser(
        description='主指标(最强源识别率)诊断: 分源数 / JNR / 源间功率差三档')
    ap.add_argument('--specs', default='data/multi_specs.pt', help='多源数据集')
    ap.add_argument('--seed', type=int, default=123,
                    help='必须与训练时 --seed 一致, 否则测试集划分不同, 数字不可比')
    ap.add_argument('--ckpt', nargs='+', required=True, help='一个或多个权重文件')
    ap.add_argument('--batch', type=int, default=64)
    args = ap.parse_args()

    data = torch.load(args.specs, map_location='cpu', weights_only=False)
    spec, y = data['spec'].float(), data['type'].long()
    jsr, snr = data['jsr'].float(), data['snr'].float()
    ns = data['n_sources'].long()
    gap = data['jsr_gap'].float()
    N = spec.shape[0]

    # 复现 train_v2.py 的测试集划分 (0.7 / 0.1 / 0.2, 同一 generator seed)
    n_test, n_val = int(N * 0.2), int(N * 0.1)
    _, _, test_ds = random_split(
        torch.arange(N), [N - n_val - n_test, n_val, n_test],
        generator=torch.Generator().manual_seed(args.seed))
    idx = torch.tensor(test_ds.indices)

    jnr = jsr + snr                      # 最强源绝对干噪比 JNR = JSR + SNR
    jsr, snr, jnr, gap, ns, yt = [t[idx] for t in (jsr, snr, jnr, gap, ns, y)]
    S = spec[idx]
    print(f'测试集 {len(idx)} 个样本 (seed={args.seed})')

    def run(ckpt):
        m = create_se_cnn(variant='small', use_sam=False)
        m.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
        m.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(S), args.batch):
                preds.append(m(S[i:i + args.batch])['class_logits'].argmax(1))
        return torch.cat(preds)

    def report(name, pred):
        ok = (pred == yt)
        print(f'\n=== {name} ===  总体 {ok.float().mean():.4f}')
        for k in (1, 2, 3):
            m_ = ns == k
            if m_.sum():
                print(f'  {k}源 {ok[m_].float().mean():.4f} (n={int(m_.sum())})')
        print('  -- 按最强源 JNR 分档 (全部样本) --')
        for lo, hi in [(-99, 0), (0, 5), (5, 10), (10, 15), (15, 20), (20, 99)]:
            m_ = (jnr >= lo) & (jnr < hi)
            if m_.sum() > 20:
                print(f'    JNR {lo:>3}-{hi:<3} dB: '
                      f'{ok[m_].float().mean():.4f} (n={int(m_.sum())})')
        print('  -- 2源/3源 内 按源间功率差 --')
        m2 = ns >= 2
        for lo, hi in [(0, 3), (3, 6), (6, 10), (10, 15), (15, 99)]:
            m_ = m2 & (gap >= lo) & (gap < hi)
            if m_.sum() > 20:
                print(f'    gap {lo:>2}-{hi:<3} dB: '
                      f'{ok[m_].float().mean():.4f} (n={int(m_.sum())})')

    for c in args.ckpt:
        report(os.path.basename(c), run(c))


if __name__ == '__main__':
    main()
