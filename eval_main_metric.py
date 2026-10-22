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
    ap.add_argument('--confusion', action='store_true',
                    help='额外输出多源混淆矩阵 + "错认成共存源"比例 + 每类召回率')
    ap.add_argument('--oracle', action='store_true',
                    help='上界实验: 假设源集合已知(oracle), 只在真值集合内 argmax, '
                         '看主导源判定的天花板。用于判断"两阶段方案"值不值得做')
    args = ap.parse_args()

    data = torch.load(args.specs, map_location='cpu', weights_only=False)
    spec, y = data['spec'].float(), data['type'].long()
    jsr, snr = data['jsr'].float(), data['snr'].float()
    ns = data['n_sources'].long()
    gap = data['jsr_gap'].float()
    ml = (data['multi_label'].float() if 'multi_label' in data
          else torch.nn.functional.one_hot(y, num_classes=7).float())
    N = spec.shape[0]

    # 复现 train_v2.py 的测试集划分 (0.7 / 0.1 / 0.2, 同一 generator seed)
    n_test, n_val = int(N * 0.2), int(N * 0.1)
    _, _, test_ds = random_split(
        torch.arange(N), [N - n_val - n_test, n_val, n_test],
        generator=torch.Generator().manual_seed(args.seed))
    idx = torch.tensor(test_ds.indices)

    jnr = jsr + snr                      # 最强源绝对干噪比 JNR = JSR + SNR
    jsr, snr, jnr, gap, ns, yt = [t[idx] for t in (jsr, snr, jnr, gap, ns, y)]
    ml = ml[idx]
    S = spec[idx]
    print(f'测试集 {len(idx)} 个样本 (seed={args.seed})')

    def run(ckpt):
        m = create_se_cnn(variant='small', use_sam=False)
        m.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
        m.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, len(S), args.batch):
                outs.append(m(S[i:i + args.batch])['class_logits'])
        return torch.cat(outs)          # (n, 7) logits, 方便做 oracle / 阈值实验

    def report(name, logits):
        pred = logits.argmax(1)
        ok = (pred == yt)
        print(f'\n=== {name} ===  总体 {ok.float().mean():.4f}')
        for k in (1, 2, 3):
            m_ = ns == k
            if m_.sum():
                print(f'  {k}源 {ok[m_].float().mean():.4f} (n={int(m_.sum())})')

        if args.oracle:
            # 上界: 把 logits 限制在真值集合内再 argmax
            lg_o = logits.masked_fill(ml <= 0.5, float('-inf'))
            ok_o = (lg_o.argmax(1) == yt)
            print(f'  【oracle 上界】源集合已知时: 总体 {ok_o.float().mean():.4f}')
            for k in (1, 2, 3):
                m_ = ns == k
                if m_.sum():
                    print(f'    {k}源 {ok_o[m_].float().mean():.4f} '
                          f'(实测 {ok[m_].float().mean():.4f}, '
                          f'差距 {ok_o[m_].float().mean() - ok[m_].float().mean():+.4f})')
            print('    -> 这个数是"两阶段方案(先定集合再判主导)"的天花板;')
            print('       若 2/3 源上界 >=0.90, 则该方案值得做, 主指标有望达标。')

        print('  -- 按最强源 JNR 分档 (全部样本) --')
        for lo, hi in [(-99, 0), (0, 5), (5, 10), (10, 15), (15, 20), (20, 99)]:
            m_ = (jnr >= lo) & (jnr < hi)
            if m_.sum() > 20:
                print(f'    JNR {lo:>3}-{hi:<3} dB: '
                      f'{ok[m_].float().mean():.4f} (n={int(m_.sum())})')
        print('  -- 2源/3源 内 按源间功率差 --')
        m2 = ns >= 2
        for lo, hi in [(0, 2), (2, 4), (4, 6), (6, 8), (8, 10),
                       (10, 13), (13, 16), (16, 20), (20, 25), (25, 99)]:
            m_ = m2 & (gap >= lo) & (gap < hi)
            if m_.sum() > 20:
                print(f'    gap {lo:>2}-{hi:<3} dB: '
                      f'{ok[m_].float().mean():.4f} (n={int(m_.sum())})')
        # 单独看 2 源: 2 选 1 的随机基线是 0.5, 用来判断"gap 多小才算退化"
        m_ = ns == 2
        if m_.sum() > 20:
            print(f'    [仅2源] 随机基线 0.5000, 实测 {ok[m_].float().mean():.4f}')

        if not args.confusion:
            return

        # ===== 多源混淆分析: 到底是哪几类在互相认错 =====
        TYPE_NAMES = ['多音', '窄带', '宽带', '线性扫频', '梳状谱', '直接转发', '调制转发']
        m2 = ns >= 2
        ok2, yt2, pr2, ml2 = ok[m2], yt[m2], pred[m2], ml[m2]
        print(f'\n  -- 多源(2/3源)混淆分析, n={len(yt2)}, 总体 {ok2.float().mean():.4f} --')

        # 判据: 预测错的样本里, 有多少"预测成了本样本里确实存在的另一个源"
        wrong = ~ok2
        n_wrong = int(wrong.sum())
        if n_wrong:
            in_set = ml2[wrong].gather(1, pr2[wrong].unsqueeze(1)).squeeze(1) > 0.5
            frac = in_set.float().mean()
            print(f'    判错 {n_wrong} 个; 其中预测值属于"本样本共存的源": '
                  f'{frac:.4f} ({int(in_set.sum())}/{n_wrong})')
            print('      -> 该比例高 = 认出了有哪些源, 只是分不清谁最强 (比功率能力差)')
            print('      -> 该比例低 = 连类型都认错了 (特征没学好)')

        print('    每类召回率 (由弱到强):')
        recs = []
        for c in range(7):
            m_ = yt2 == c
            if m_.sum() > 0:
                recs.append((float(ok2[m_].float().mean()), c, int(m_.sum())))
        for r, c, n in sorted(recs):
            print(f'      {TYPE_NAMES[c]:<5} {r:.4f} (n={n})')

        print('    最严重的混淆对 (真实 -> 预测):')
        pairs = []
        for c in range(7):
            m_ = yt2 == c
            if m_.sum() == 0:
                continue
            pr_c = pr2[m_]
            for p in range(7):
                if p != c:
                    cnt = int((pr_c == p).sum())
                    if cnt > 0:
                        pairs.append((cnt, c, p))
        for cnt, c, p in sorted(pairs, reverse=True)[:8]:
            print(f'      {TYPE_NAMES[c]:<5} -> {TYPE_NAMES[p]:<5} {cnt}')

    for c in args.ckpt:
        report(os.path.basename(c), run(c))


if __name__ == '__main__':
    main()
