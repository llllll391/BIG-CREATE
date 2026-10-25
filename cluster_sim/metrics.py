"""目标③ 评估层: 集群级指标计算 (方案 §九)。

识别侧:  平均准确率 / 策略错配率 / 最差节点准确率 / 识别率 vs JSR / vs 源数
抗干扰侧: 平均 BER / 链路中断率(BER>1e-3) / 平均 SIR 改善
"""
import numpy as np

OUTAGE_BER = 1e-3   # 链路中断判据: BER > 1e-3
JSR_BINS = [-10, -5, 0, 5, 10, 15, 20, 25, 30]   # 识别率 vs JSR 分档

# 三档门参数 (方案 §1.2, 队长 10-22 拍板 v3; 生效门/可用门 10-25 改 v4 可达口径)
GATE_ACC = 0.90      # 识别门: 最强源识别率 >= 90%, 1/2/3 源每档分别判定
# ---- 可达口径基准 (2026-10-25 本机实测, m_beam_cw2, 300 样本, --router oracle) ----
# oracle = 干扰类型+回归参数全对的理论极限。实测:
#   生效门 oracle 达标率 76.33% / 可用门 oracle 中断率 23.67%。
# 绝对 100%(v3) 已被 oracle 证伪: 失败链路 98.6% 是"带内同频干扰"
# (窄带/扫频落进 ±5.08MHz 通信保护带), 接收端陷波/FRFT 主动放弃
# (宁可不压、不毁通信), 与识别/参数无关。详见方案 §1.5 / 今日总结归因。
ORACLE_REACH = 0.7633    # 生效门可达上界 (oracle 真值路由实测)
ORACLE_OUTAGE = 0.2367   # 可用门可达下界 (oracle 真值路由实测)
GATE_MARGIN = 0.04       # 测量余量 (300 样本二项分布 std ≈ 2.5pp, 4pp ≈ 1.6σ)
# ---- v4 可达口径判定 ----
# 生效门: 压掉最强源后 BER<=1e-3 的链路占比 >= oracle上界 - 余量
GATE_REACH_MIN = ORACLE_REACH - GATE_MARGIN
# 可用门: 抗干扰后链路中断率 <= oracle下界 + 余量
GATE_OUTAGE = ORACLE_OUTAGE + GATE_MARGIN


class ClusterMetrics:
    """累积 30 链路 × 多时隙的结果, 输出集群级汇总指标与分层曲线数据。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.pred = []          # (type_pred, dominant_type) 每样本
        self.node_idx = []      # 每样本节点号
        self.jsr = []           # 最强源 JSR (dB)
        self.n_sources = []     # 活跃源数
        self.ber_no = []        # 无抗干扰 BER
        self.ber_anti = []      # 闭环抗干扰 BER
        self.ber_clean = []     # 无干扰上界 BER
        self.sir_db = []        # SIR 改善 (dB)

    def record(self, type_pred, dominant_type, node_idx, jsr, n_sources,
               ber_no, ber_anti, ber_clean, sir_db):
        self.pred.append((int(type_pred), int(dominant_type)))
        self.node_idx.append(int(node_idx))
        self.jsr.append(float(jsr))
        self.n_sources.append(int(n_sources))
        self.ber_no.append(float(ber_no))
        self.ber_anti.append(float(ber_anti))
        self.ber_clean.append(float(ber_clean))
        self.sir_db.append(float(sir_db))

    def summary(self):
        pred = np.asarray(self.pred)
        n = len(pred)
        if n == 0:
            return {}

        acc = float(np.mean(pred[:, 0] == pred[:, 1]))
        mismatch = float(np.mean(pred[:, 0] != pred[:, 1]))

        node_acc = {}
        for (tp, dt), ni in zip(pred, self.node_idx):
            node_acc.setdefault(ni, []).append(tp == dt)
        worst_node = float(min(np.mean(v) for v in node_acc.values()))

        ber_anti = np.asarray(self.ber_anti)
        return {
            '样本数': n,
            '识别准确率': acc,
            '策略错配率': mismatch,
            '最差节点准确率': worst_node,
            '平均BER': float(np.mean(ber_anti)),
            '链路中断率(BER>1e-3)': float(np.mean(ber_anti > OUTAGE_BER)),
            '平均SIR改善(dB)': float(np.mean(self.sir_db)) if self.sir_db else 0.0,
            '无抗干扰平均BER': float(np.mean(self.ber_no)),
            '无干扰上界平均BER': float(np.mean(self.ber_clean)),
        }

    def accuracy_by_jsr(self, bins=JSR_BINS):
        """按 JSR 分档的识别准确率, 返回 (bin_centers, accuracies, counts)。"""
        jsr = np.asarray(self.jsr)
        pred = np.asarray(self.pred)
        correct = pred[:, 0] == pred[:, 1]
        centers, accs, counts = [], [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (jsr >= lo) & (jsr < hi)
            if m.sum() == 0:
                continue
            centers.append((lo + hi) / 2)
            accs.append(float(np.mean(correct[m])))
            counts.append(int(m.sum()))
        return np.asarray(centers), np.asarray(accs), np.asarray(counts)

    def accuracy_by_nsources(self):
        """按活跃源数分组的识别准确率, 返回 (n_sources, accuracies, counts)。"""
        ns = np.asarray(self.n_sources)
        pred = np.asarray(self.pred)
        correct = pred[:, 0] == pred[:, 1]
        uniq = sorted(set(int(x) for x in ns))
        accs = [float(np.mean(correct[ns == k])) for k in uniq]
        counts = [int(np.sum(ns == k)) for k in uniq]
        return np.asarray(uniq), np.asarray(accs), np.asarray(counts)

    # ---------------- 三档门验收 (方案 §1.2) ----------------

    def gates_report(self):
        """三档门验收。三档同时过才算"抗干扰成功"。

        识别门: 最强源识别率 >= 90%, 1/2/3 源分档报、每档都要过
                (队长原话: 不许只报单源 0.9933)。
        生效门 (v4 可达口径): 对最强源施加手段后, 该链路 BER <= 1e-3,
                与同场景"无抗干扰"基线比。判定 = 抗干扰后达标链路占比
                达到 GATE_REACH_MIN (= oracle 上界 - 余量)。
                同时报"救活率"(基线中断链路里被恢复的比例)与 SIR (辅助记录)。
        可用门 (v4 可达口径): 抗干扰后链路中断率 (BER>1e-3) <=
                GATE_OUTAGE (= oracle 下界 + 余量)。

        返回 (overall_pass: bool, report: dict)。样本数为 0 时返回 (False, {})。
        """
        pred = np.asarray(self.pred)
        n = len(pred)
        if n == 0:
            return False, {}
        ns = np.asarray(self.n_sources)
        correct = pred[:, 0] == pred[:, 1]
        sir = np.asarray(self.sir_db, dtype=float)
        ber_anti = np.asarray(self.ber_anti, dtype=float)
        ber_no = np.asarray(self.ber_no, dtype=float)

        # 识别门: 按源数分档, 每档 >= 90%
        tiers = {}
        gate1 = True
        for k in sorted(set(int(x) for x in ns)):
            m = ns == k
            acc = float(np.mean(correct[m]))
            ok = acc >= GATE_ACC
            tiers[k] = {'acc': acc, 'n': int(m.sum()), 'pass': ok}
            if not ok:
                gate1 = False

        # 生效门 (v3 绝对口径): 抗干扰后 BER<=1e-3, 对比无抗干扰基线
        ber_ok = ber_anti <= OUTAGE_BER              # 抗干扰后该链路达标
        base_out = ber_no > OUTAGE_BER               # 基线中断的链路
        reach = float(np.mean(ber_ok))               # 抗干扰后达标率
        n_base = int(base_out.sum())
        revive = float(np.mean(ber_ok[base_out])) if n_base else 1.0
        gate2 = reach >= GATE_REACH_MIN

        # 可用门: 抗干扰后中断率 <= 20%
        outage_anti = float(np.mean(ber_anti > OUTAGE_BER))
        outage_no = float(np.mean(ber_no > OUTAGE_BER))
        gate3 = outage_anti <= GATE_OUTAGE

        overall = bool(gate1 and gate2 and gate3)
        report = {
            'tiers': tiers, 'gate1': gate1,
            'gate2_stats': {'reach': reach, 'revive': revive, 'n_base': n_base},
            'gate2': gate2,
            'sir': {'median': float(np.median(sir)),
                    'mean': float(np.mean(sir))},   # 辅助记录, 不判门
            'outage': {'anti': outage_anti, 'no': outage_no},
            'gate3': gate3,
            'n': n,
        }
        return overall, report

    @staticmethod
    def print_gates(report, overall):
        """按方案 §1.2 的报告纪律打印三档门结果。"""
        if not report:
            return
        W = 56
        print('\n' + '=' * W)
        print('三档门验收 (方案 §1.2: 三档同时过才算成功)')
        print('=' * W)
        print(f"[识别门] 最强源识别率 >= {GATE_ACC:.0%}, 按源数分档 (每档都要过):")
        for k, v in report['tiers'].items():
            print(f"    {k}源: {v['acc']:.4f} (n={v['n']})"
                  f"   {'过' if v['pass'] else '不过'}")
        print(f"    -> 识别门: {'过' if report['gate1'] else '未过'}")
        g = report['gate2_stats']
        s = report['sir']
        print(f"[生效门] 压掉最强源后链路 BER<={OUTAGE_BER:g} (可达口径 v4):")
        print(f"    抗干扰后达标率 {g['reach']:.2%}"
              f" / 基线中断链路救活率 {g['revive']:.2%} (基线中断 {g['n_base']} 条)")
        print(f"    SIR 改善 (辅助记录): 中位 {s['median']:6.2f} dB / 平均 {s['mean']:6.2f} dB")
        print(f"    (判定口径 = 达标率 >= {GATE_REACH_MIN:.1%} = oracle上界{ORACLE_REACH:.1%}"
              f"-{GATE_MARGIN:.0%}; 绝对100%已被oracle证伪)")
        print(f"    -> 生效门: {'过' if report['gate2'] else '未过'}")
        g3 = report['outage']
        print(f"[可用门] 抗干扰后中断率 (BER>{OUTAGE_BER:g}) <= {GATE_OUTAGE:.0%} (可达口径 v4):")
        print(f"    抗干扰后 {g3['anti']:.2%} / 无抗干扰基线 {g3['no']:.2%}")
        print(f"    (判定口径 = 中断率 <= {GATE_OUTAGE:.1%} = oracle下界{ORACLE_OUTAGE:.1%}"
              f"+{GATE_MARGIN:.0%})")
        print(f"    -> 可用门: {'过' if report['gate3'] else '未过'}")
        print('-' * W)
        print(f"总判定: {'过 —— 抗干扰成功' if overall else '未过'}"
              f" (n={report['n']})")
