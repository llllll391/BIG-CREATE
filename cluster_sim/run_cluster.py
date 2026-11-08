"""目标③ 主入口: 30 机集群复杂场景仿真。

用法:
    python cluster_sim/run_cluster.py --scheme L1 --router model --slots 10 --seed 0

scheme: L1 单源基线 / L2 串行干扰消除 / L3 邻居共识 (L2/L3 见 sic.py/consensus.py)
router: model 用模型预测类型(真实闭环) / oracle 用真实主干扰类型(策略上界)
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_generation.interference_generator import InterferenceGenerator
from dataset import TransformSpectrogram
from anti_jamming.demo_closed_loop import load_model, predict
from anti_jamming.strategy_router import mitigate
from anti_jamming.freq_hopping import freq_hopping_apply
from anti_jamming.ber_eval import ofdm_demod, compute_ber, adc_saturate

from cluster_sim.topology import build_topology
from cluster_sim.channel import build_links
from cluster_sim.scene import gen_one_link
from cluster_sim.metrics import ClusterMetrics
from cluster_sim.sic import sic_cancel


def apply_mitigation(sample, route_type, cf_use, bw_use, sr_use, fs, t):
    """按路由类型应用抗干扰手段 (type2 宽带走跳频, 其余走 strategy_router)。"""
    if route_type == 2:
        # 宽带 → 频率跳变(传输策略): 发射端上变频到干净子带, 接收端下变频+带选滤波
        rx_after, _, _ = freq_hopping_apply(
            sample['comm'], sample['jam'], sample['noise'], cf_use, bw_use, fs, t)
        return rx_after
    rx = sample['rx'][0] + 1j * sample['rx'][1]
    return mitigate(rx, fs, route_type, cf_use, bw_use, sr_use)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scheme', choices=['L1', 'L2', 'L3'], default='L1')
    ap.add_argument('--router', choices=['model', 'oracle'], default='model')
    ap.add_argument('--model', default='best_model_small_v2.pt',
                    help='识别模型权重; 多源场景建议 m123_ce.pt (CE 主导源重训)')
    ap.add_argument('--slots', type=int, default=10, help='时隙数')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--fullscale', type=float, default=3.0, help='ADC 满量程(<=0 关饱和)')
    ap.add_argument('--plot', action='store_true', help='生成拓扑热图/识别率曲线图')
    ap.add_argument('--max_sources', type=int, default=None,
                    help='每链路最多叠加的干扰源数(覆盖场景自然结果)')
    ap.add_argument('--no_allocation', action='store_true',
                    help='关闭定向波束分配, 回到旧的全连接场景(3源压力测试对照)')
    ap.add_argument('--sidelobe', type=float, default=None,
                    help='旁瓣电平 (dB), 默认 -25 (实测标定; 国标 -20 实测不够)')
    ap.add_argument('--fail_report', action='store_true',
                    help='打印抗干扰后仍中断链路(BER>1e-3)的归因明细: '
                         '类型/源数/JSR/参数误差/SIR, 定位失败机制')
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    fs, N = 100e6, 4096
    gen = InterferenceGenerator(sample_rate=fs, signal_length=N)
    t = gen.t
    model = load_model(args.model)
    # STFT 参数跟随权重训练时的窗长 (由 load_model 从 checkpoint 反推)
    n_fft = getattr(model, 'cf_n_fft', 256)
    transform = TransformSpectrogram(
        device=torch.device('cpu'), n_fft=n_fft, win_length=n_fft,
        hop_length=n_fft // 4, spec_mode='log_std')

    topo = build_topology(seed=args.seed)
    links = build_links(topo, seed=args.seed + 1,
                        use_allocation=not args.no_allocation,
                        sidelobe_db=args.sidelobe)

    print(f'方案 = {args.scheme}, 路由 = {args.router}, 时隙 = {args.slots}, '
          f'节点 = {len(topo["nodes"])}, 干扰源 = {len(topo["jammer_types"])}')

    # 源数由场景自然决定 (定向波束下名义 1~2 源、少量 3 源), 不再人为限死单源
    max_sources = args.max_sources
    metrics = ClusterMetrics()
    node_jsr = {}   # node_idx -> 最强源 JSR (拓扑热图用)
    fail_recs = []  # --fail_report 用: 抗干扰后仍中断的链路明细

    for slot in range(args.slots):
        for link in links:
            s = gen_one_link(gen, link, topo,
                             seed=args.seed * 100000 + slot * 1000 + link['node_idx'],
                             max_sources=max_sources)

            # ① 识别 (模型预测类型 + 回归参数)
            type_pred, cf_pred, bw_pred, sr_pred = predict(model, transform, s['rx'])
            bw_pred = float(np.clip(bw_pred, 0.5e6, 80e6))

            # ② 路由: 类型用 oracle 真值 或 模型预测; 参数用对应口径
            if args.router == 'oracle':
                route_type = s['dominant_type']
                cf_use, bw_use, sr_use = s['dominant_cf'], s['dominant_bw'], s['dominant_sr']
            else:
                route_type = type_pred
                cf_use, bw_use, sr_use = cf_pred, bw_pred, sr_pred

            if args.scheme == 'L2':
                # 串行干扰消除 (模型迭代识别+减源); oracle 的"按真值顺序减"暂未实现
                rx_complex = s['rx'][0] + 1j * s['rx'][1]
                rx_after, _ = sic_cancel(rx_complex, model, transform, fs)
            else:
                rx_after = apply_mitigation(s, route_type, cf_use, bw_use, sr_use, fs, t)

            # ③ 解调 + BER
            rx = s['rx'][0] + 1j * s['rx'][1]
            comm = s['comm']
            act_idx, n_syms = s['ofdm_active_idx'], s['n_symbols']

            ber_no = compute_ber(s['tx_syms'],
                                 ofdm_demod(adc_saturate(rx, args.fullscale), gen, act_idx, n_syms))[0]
            ber_anti = compute_ber(s['tx_syms'],
                                   ofdm_demod(adc_saturate(rx_after, args.fullscale), gen, act_idx, n_syms))[0]
            ber_clean = compute_ber(s['tx_syms'],
                                    ofdm_demod(adc_saturate(comm + s['noise'], args.fullscale), gen, act_idx, n_syms))[0]
            total = s['tx_syms'].size * 2

            # ④ SIR 改善
            p_before = np.mean(np.abs(rx - comm) ** 2)
            p_after = np.mean(np.abs(rx_after - comm) ** 2)
            sir = 10 * np.log10(p_before / max(p_after, 1e-12))

            jsr_strong = float(s['jsr_db'][s['active_idx'][0]]) if len(s['active_idx']) > 0 else -99.0
            n_sources = len(s['active_idx'])
            node_jsr[link['node_idx']] = jsr_strong
            metrics.record(type_pred, s['dominant_type'], link['node_idx'],
                           jsr_strong, n_sources,
                           ber_no / total, ber_anti / total, ber_clean / total, sir)
            if args.fail_report and ber_anti / total > 1e-3:
                fail_recs.append(dict(
                    slot=slot, node=link['node_idx'],
                    true_type=int(s['dominant_type']), pred_type=int(type_pred),
                    mismatch=int(type_pred != s['dominant_type']),
                    n_sources=n_sources, jsr=jsr_strong, sir=sir,
                    ber_no=ber_no / total, ber_anti=ber_anti / total,
                    cf_err_MHz=abs(cf_use - s['dominant_cf']) / 1e6,
                    bw_relerr=abs(bw_use - s['dominant_bw']) / max(s['dominant_bw'], 1e3),
                    sr_relerr=abs(sr_use - s['dominant_sr']) / max(abs(s['dominant_sr']), 1.0),
                ))

    print()
    for k, v in metrics.summary().items():
        if isinstance(v, float):
            print(f'  {k:<20} {v:>12.4f}' if 'BER' in k or '率' in k or '准确' in k
                  else f'  {k:<20} {v:>12.2f}')
        else:
            print(f'  {k:<20} {v:>12}')

    # 三档门验收 (方案 §1.2): 识别门 / 生效门 / 可用门
    overall, rep = metrics.gates_report()
    metrics.print_gates(rep, overall)

    if args.fail_report:
        print_fail_report(fail_recs, len(metrics.ber_anti))

    if args.plot:
        plot_figures(topo, node_jsr, metrics)


def print_fail_report(fail_recs, n_total):
    """归因失败链路: 类型错配 / 参数误差 / 残余次强源 / 高 JSR, 哪个占大头。"""
    if not fail_recs:
        print('\n没有失败链路, 全部达标。')
        return
    n_f = len(fail_recs)
    names = ['多音', '窄带', '宽带', '扫频', '梳状', '直接转发', '调制转发']
    mis = sum(r['mismatch'] for r in fail_recs)
    print(f'\n===== 失败链路归因 (抗干扰后 BER>1e-3: {n_f}/{n_total}) =====')
    print(f'类型错配: {mis}/{n_f} ({mis / n_f:.0%})  —— 错配以外才是策略/物理问题')
    by_src = {}
    for r in fail_recs:
        by_src[r['n_sources']] = by_src.get(r['n_sources'], 0) + 1
    print('按源数:', {f'{k}源': f'{v}条' for k, v in sorted(by_src.items())})
    by_type = {}
    for r in fail_recs:
        by_type[r['true_type']] = by_type.get(r['true_type'], 0) + 1
    print('按真实类型:', {names[k]: f'{v}条' for k, v in sorted(by_type.items())})
    sir = [r['sir'] for r in fail_recs]
    print(f'SIR 改善 (失败链路): 中位 {np.median(sir):.1f} dB (达标链路一般 >20 dB)')
    cf = [r['cf_err_MHz'] for r in fail_recs]
    print(f'中心频率误差: 中位 {np.median(cf):.2f} MHz (全链路中位约 2 MHz, '
          f'若明显更大说明参数是死因)')
    jsr = [r['jsr'] for r in fail_recs]
    print(f'最强源 JSR: 中位 {np.median(jsr):.1f} dB')
    print('明细 (前 20 条):')
    print('  slot node 真类型  预测  错配 源数  JSR   SIR    BER_no   BER_anti  cf_err')
    for r in fail_recs[:20]:
        print(f"  {r['slot']:>4} {r['node']:>4}  {names[r['true_type']]:>4}"
              f"  {names[r['pred_type']]:>4}  {'错' if r['mismatch'] else '对'}"
              f"  {r['n_sources']}源  {r['jsr']:>5.1f} {r['sir']:>6.1f}"
              f"  {r['ber_no']:.4f}   {r['ber_anti']:.4f}   {r['cf_err_MHz']:.2f}M")


def plot_figures(topo, node_jsr, metrics):
    """生成方案 §十 的三张图: 拓扑热图 / 识别率 vs JSR / 识别率 vs 源数。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figs')
    os.makedirs(outdir, exist_ok=True)

    # 图1: 30 机拓扑 + 干扰场热图 (颜色 = 该节点最强源 JSR)
    nodes = topo['nodes']
    jsr_vals = [node_jsr.get(i, -99.0) for i in range(len(nodes))]
    plt.figure(figsize=(6.2, 5))
    sc = plt.scatter(nodes[:, 0], nodes[:, 1], c=jsr_vals, cmap='Reds',
                     s=90, edgecolors='k', vmin=-10, vmax=30)
    for h in topo['heads']:
        plt.scatter(nodes[h, 0], nodes[h, 1], marker='*', c='blue', s=260,
                    zorder=3, label='簇首' if h == topo['heads'][0] else '')
    plt.colorbar(sc, label='最强源 JSR (dB)')
    plt.xlabel('x (m)'); plt.ylabel('y (m)')
    plt.title('30 机拓扑 + 干扰场 (颜色=节点 JSR, ★=簇首)')
    plt.legend()
    plt.savefig(os.path.join(outdir, 'topology_jsr.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # 图2: 识别准确率 vs JSR
    c, a, _ = metrics.accuracy_by_jsr()
    plt.figure(figsize=(6.2, 4.2))
    plt.plot(c, a, 'o-', label='识别准确率')
    plt.axhline(0.9, ls='--', c='gray', label='90% 线')
    plt.xlabel('最强源 JSR (dB)'); plt.ylabel('识别准确率')
    plt.title('识别准确率 vs JSR')
    plt.ylim(0, 1.05); plt.legend()
    plt.savefig(os.path.join(outdir, 'acc_vs_jsr.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # 图3: 识别准确率 vs 活跃源数
    ns, a2, _ = metrics.accuracy_by_nsources()
    plt.figure(figsize=(5.2, 4.2))
    plt.bar([str(int(x)) for x in ns], a2, color='steelblue')
    plt.xlabel('活跃干扰源数'); plt.ylabel('识别准确率')
    plt.title('识别准确率 vs 干扰源数')
    plt.ylim(0, 1.05)
    for i, v in enumerate(a2):
        plt.text(i, v + 0.02, f'{v:.2f}', ha='center')
    plt.savefig(os.path.join(outdir, 'acc_vs_nsources.png'), dpi=150, bbox_inches='tight')
    plt.close()

    print(f'图已保存到 {outdir}/')


if __name__ == '__main__':
    main()
