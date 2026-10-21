"""目标③ 评估层: 集群级指标计算 (方案 §九)。

识别侧:  平均准确率 / 策略错配率 / 最差节点准确率 / 识别率 vs JSR / vs 源数
抗干扰侧: 平均 BER / 链路中断率(BER>1e-3) / 平均 SIR 改善
"""
import numpy as np

OUTAGE_BER = 1e-3   # 链路中断判据: BER > 1e-3
JSR_BINS = [-10, -5, 0, 5, 10, 15, 20, 25, 30]   # 识别率 vs JSR 分档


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
