# -*- coding: utf-8 -*-
"""
实测"有效功率差分布" —— 回答队长 10-22 点名的问题
==================================================
队长原文：识别门需要 ≥25 dB 源间功率差才破 90%（§2.2c 图1实测），
但 −20 dB 旁瓣只给 20 dB。他倾向"−20 dB 旁瓣 + 几何距离差"把有效功率差补到 ≥25 dB，
**但这要实测验证，不能拍脑袋**。

本脚本对三种配置各跑一遍，输出：
  - 活跃源数分布（1 源 / 2 源 / 3 源占比）
  - 多源链路的"最强 − 次强"功率差分布（中位数 / P10 / P90）
  - **功率差 ≥25 dB 的链路占比** ← 决定要不要改 −25 dB 或放宽识别门

用法:
    python cluster_sim/analyze_power_gap.py [--seed 0] [--sidelobe -20 -25] [--plot]
"""
import os
import sys
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cluster_sim.topology import build_topology          # noqa: E402
from cluster_sim.channel import build_links, active_jammers  # noqa: E402
from cluster_sim.jammer_allocation import (              # noqa: E402
    assign_jammer_targets, beam_gain_db,
    assign_beam_coverage, beam_gain_db_by_owner, assign_by_strongest)

GATE_GAP = 25.0     # 队长口径: 识别门需要 >=25 dB


def collect_gaps(topo, links, gain=None, floor=-10.0):
    """返回 (活跃源数数组, 多源链路的功率差数组)。

    floor: JSR 底噪 (dB)。低于此值的源不算"活跃"。
    这是一个**被忽略的关键参数**: 旁瓣电平越大, 越多旁瓣源掉到 floor 之下,
    多源场景会消失 (实测 −25 dB 时 3 源占比掉到 0%)。降低 floor 可在
    保持大功率差的同时留住多源场景。
    """
    ns_list, gap_list = [], []
    for L in links:
        jsr = np.asarray(L['jsr_db'], dtype=float)
        if gain is not None:
            jsr = jsr + gain[L['node_idx']]
        act = active_jammers(jsr, floor=floor)
        ns_list.append(len(act))
        if len(act) >= 2:
            gap_list.append(jsr[act[0]] - jsr[act[1]])
    return np.asarray(ns_list), np.asarray(gap_list)


def report(name, ns, gaps):
    n = len(ns)
    print(f'\n=== {name} ===  (共 {n} 条链路)')
    dist = [int((ns == k).sum()) for k in (1, 2, 3)]
    print('  活跃源数分布: '
          + '  '.join(f'{k}源 {c} ({c / n:.1%})' for k, c in zip((1, 2, 3), dist)))
    if len(gaps) == 0:
        print('  无多源链路')
        return
    print(f'  多源链路 {len(gaps)} 条, 源间功率差:')
    print(f'    中位 {np.median(gaps):6.2f} dB   均值 {gaps.mean():6.2f} dB'
          f'   P10 {np.percentile(gaps, 10):6.2f}   P90 {np.percentile(gaps, 90):6.2f}')
    for thr in (10.0, 15.0, 20.0, GATE_GAP):
        frac = float(np.mean(gaps >= thr))
        print(f'    >= {thr:4.1f} dB 的链路占比: {frac:6.2%}')
    frac = float(np.mean(gaps >= GATE_GAP))
    verdict = '够（闭环）' if frac >= 0.5 else '不够（需改 −25dB 或放宽门）'
    print(f'  -> 队长口径 >= {GATE_GAP:.0f} dB: {frac:.2%}, 判定: {verdict}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0, help='拓扑 seed')
    ap.add_argument('--sidelobe', type=float, nargs='+', default=[-20.0, -25.0],
                    help='要对比的旁瓣电平 (dB)')
    ap.add_argument('--plot', action='store_true', help='画功率差分布直方图')
    args = ap.parse_args()

    topo = build_topology(seed=args.seed)
    links = build_links(topo, seed=args.seed + 1)
    target = assign_jammer_targets(topo)
    cid = topo['cluster_id']

    print(f'拓扑: {len(topo["nodes"])} 节点, {len(topo["jammers_pos"])} 干扰机, '
          f'{len(topo["heads"])} 簇')
    print(f'干扰机目标簇分配: {target.tolist()}  '
          f'(每簇机数 {np.bincount(target, minlength=len(topo["heads"])).tolist()})')

    # ① 无分配（现状 = 全连接压力测试）
    ns0, g0 = collect_gaps(topo, links)
    report('① 无分配（现状，全连接压力测试）', ns0, g0)

    # ② 各旁瓣电平
    results = {}
    for sl in args.sidelobe:
        gain = beam_gain_db(cid, target, sidelobe_db=sl)
        ns, gaps = collect_gaps(topo, links, gain=gain)
        report(f'② 定向波束 + 旁瓣 {sl:.0f} dB', ns, gaps)
        results[sl] = gaps

    # ③ 节点级主瓣覆盖（每节点恰好 1 个主瓣源，修正同簇多机重叠）
    owner = assign_beam_coverage(topo)
    for sl in args.sidelobe:
        gain = beam_gain_db_by_owner(owner, len(topo['jammers_pos']), sidelobe_db=sl)
        ns, gaps = collect_gaps(topo, links, gain=gain)
        report(f'③ 节点级主瓣覆盖 + 旁瓣 {sl:.0f} dB', ns, gaps)
        results[sl] = gaps

    # ④ 主瓣 = 到达功率最强的源（保证主瓣即最强源）
    jsr_all = np.stack([np.asarray(L['jsr_db'], dtype=float) for L in links])
    owner_s = assign_by_strongest(jsr_all)
    for sl in args.sidelobe:
        gain = beam_gain_db_by_owner(owner_s, len(topo['jammers_pos']), sidelobe_db=sl)
        ns, gaps = collect_gaps(topo, links, gain=gain)
        report(f'④ 主瓣=最强源 + 旁瓣 {sl:.0f} dB', ns, gaps)
        results[sl] = gaps

    # ⑤ 组合扫描: 主瓣=最强源 × 旁瓣 × JSR floor
    #    目标: 既让 gap 中位 >=25 dB, 又保住 2/3 源场景(否则多源验证没得做)
    print('\n' + '=' * 68)
    print('组合扫描 (模式④ 主瓣=最强源): 旁瓣 × JSR floor')
    print('=' * 68)
    print(f'{"旁瓣":>6} {"floor":>6} {"1源":>5} {"2源":>5} {"3源":>5} '
          f'{"gap中位":>8} {">=25dB占比":>10}  判定')
    best = None
    for sl in (-20.0, -22.0, -25.0, -30.0):
        gain = beam_gain_db_by_owner(owner_s, len(topo['jammers_pos']), sidelobe_db=sl)
        for fl in (-10.0, -15.0, -20.0, -25.0):
            ns, gaps = collect_gaps(topo, links, gain=gain, floor=fl)
            if len(gaps) == 0:
                continue
            d = [int((ns == k).sum()) for k in (1, 2, 3)]
            med = float(np.median(gaps))
            frac = float(np.mean(gaps >= GATE_GAP))
            n_multi = int((ns >= 2).sum())
            ok = med >= GATE_GAP and n_multi >= 8
            print(f'{sl:>6.0f} {fl:>6.0f} {d[0]:>5} {d[1]:>5} {d[2]:>5} '
                  f'{med:>8.2f} {frac:>9.0%}  {"★ 达标" if ok else ""}')
            if ok and (best is None or med > best[0]):
                best = (med, sl, fl, n_multi)
    if best:
        print(f'\n推荐: 旁瓣 {best[1]:.0f} dB + floor {best[2]:.0f} dB '
              f'(gap 中位 {best[0]:.2f} dB, 多源链路 {best[3]} 条)')
    else:
        print('\n扫描内无同时满足"gap>=25dB 且多源链路>=8条"的组合, 需放宽识别门或另想办法')

    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
        plt.rcParams['axes.unicode_minus'] = False
        outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figs')
        os.makedirs(outdir, exist_ok=True)

        fig, ax = plt.subplots(figsize=(7.0, 4.4))
        bins = np.arange(0, 45, 2.5)
        ax.hist(g0, bins=bins, alpha=0.45, color='#888780',
                label=f'无分配（现状，中位 {np.median(g0):.1f} dB）')
        colors = ['#185FA5', '#0F6E56']
        for (sl, gaps), c in zip(results.items(), colors):
            ax.hist(gaps, bins=bins, alpha=0.6, color=c,
                    label=f'旁瓣 {sl:.0f} dB（中位 {np.median(gaps):.1f} dB）')
        ax.axvline(GATE_GAP, ls='--', color='#A32D2D', lw=1.6,
                   label=f'识别门所需 {GATE_GAP:.0f} dB')
        ax.set_xlabel('源间功率差 (最强 − 次强, dB)')
        ax.set_ylabel('链路数')
        ax.set_title('有效功率差分布 —— 定向波束能否补到 25 dB')
        ax.legend(fontsize=9)
        fig.tight_layout()
        p = os.path.join(outdir, 'power_gap_dist.png')
        fig.savefig(p, dpi=150)
        plt.close(fig)
        print(f'\n图已保存: {p}')


if __name__ == '__main__':
    main()
