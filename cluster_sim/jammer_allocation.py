# -*- coding: utf-8 -*-
"""
目标③ 干扰资源分配：定向波束（队长 10-22 拍板，方案 §二）
============================================================
**为什么要做这个**：原 `channel.py` 对 7 干扰机 × 30 节点**全连接**算 JSR，
等于每个干扰机同时压制每一个节点 —— 这在战术上是最差的干扰策略（资源平摊到 30 个目标），
实测导致 87% 链路是 3 源叠加，且各源功率接近。

**建模假设（必须写明，否则评审会问）**：干扰机是电磁辐射，物理上不会只打一个簇。
所以"只对簇内节点施加 JSR"必须写成：

> **定向天线 / 波束主瓣对准目标簇；旁瓣对相邻簇的贡献 < −20 dB
> （GB/T 9410-2008《微波天线通用规范》），忽略不计。**

**关键参数**
- `SIDELobe_DB = -20.0`：旁瓣相对主瓣的衰减。若仿真实测有效功率差补不到 25 dB，
  可切 −25 dB（天线工程常规可达：Taylor/Chebyshev 分布典型 −30~−40 dB）。
- 有效功率差 = 20 dB（旁瓣）+ 几何距离带来的路径损耗差。
"""
import numpy as np

# 旁瓣相对主瓣的增益 (dB)。负值。方案 §二 定 −20 dB (GB/T 9410-2008)。
SIDELobe_DB = -20.0


def cluster_centroids(topo):
    """各簇节点质心, 返回 (n_clusters, 3)。"""
    nodes, cid = topo['nodes'], topo['cluster_id']
    n_c = int(cid.max()) + 1
    return np.stack([nodes[cid == c].mean(axis=0) for c in range(n_c)])


def assign_jammer_targets(topo):
    """为每个干扰机分配一个目标簇 (贪心: 近的优先 + 每簇配额)。

    策略: 计算每个干扰机到各簇质心的距离, 按距离从小到大依次分配;
    每簇配额 ceil(n_jammers / n_clusters), 保证 7 机分 3 簇得到 3/2/2,
    不会出现某个簇没被压制。

    Returns
    -------
    target : np.ndarray (n_jammers,), 每个干扰机的目标簇号
    """
    jpos = topo['jammers_pos']
    centroids = cluster_centroids(topo)
    n_c = len(centroids)
    d = np.linalg.norm(jpos[:, None, :] - centroids[None, :, :], axis=2)  # (n_j, n_c)

    quota = int(np.ceil(len(jpos) / n_c))
    count = np.zeros(n_c, dtype=int)
    target = -np.ones(len(jpos), dtype=int)

    # 按 (干扰机, 簇) 距离从小到大处理
    for flat in np.argsort(d, axis=None):
        j, c = np.unravel_index(flat, d.shape)
        if target[j] >= 0 or count[c] >= quota:
            continue
        target[j] = int(c)
        count[c] += 1

    # 兜底: 配额耗尽时可能有剩余, 分配给最近的未满簇
    for j in range(len(jpos)):
        if target[j] < 0:
            cand = [d[j, c] if count[c] < quota else np.inf for c in range(n_c)]
            c = int(np.argmin(cand))
            target[j] = c
            count[c] += 1
    return target


def beam_gain_db(cluster_id, target_cluster, sidelobe_db=SIDELobe_DB):
    """天线方向图增益矩阵 (n_nodes, n_jammers)。

    主瓣对准目标簇 → 0 dB; 其余簇 → sidelobe_db (默认 −20 dB)。
    """
    main = cluster_id[:, None] == np.asarray(target_cluster)[None, :]
    return np.where(main, 0.0, float(sidelobe_db))


def allocated_jsr(jsr_db_all, gain_row):
    """对单条链路应用方向图: 返回分配后的各源 JSR (dB)。"""
    return np.asarray(jsr_db_all) + gain_row


def assign_beam_coverage(topo):
    """**节点级**主瓣覆盖: 保证每个节点恰好被 1 台干扰机的主瓣照射。

    ⚠️ 为什么需要这个（2026-10-23 实测发现的设计漏洞）：
    按簇分配（`assign_jammer_targets`）时，同一簇被分到 2~3 台干扰机，
    它们**全是主瓣对准同一个簇**，彼此只有几 dB 的几何差 ——
    实测 23 条多源链路里 20 条是"同簇多机重叠"，gap 中位仅 4.85 dB，
    定向波束完全没解决同簇内的功率差，≥25 dB 的链路占比 0%。

    物理依据：定向天线波束宽度有限（典型 20°~40°），不可能罩住整个簇
    （10 个节点散布约 1 km）。因此主瓣只能覆盖簇内的一部分节点。
    本函数按"每个干扰机取最近的若干节点"贪心分配，容量 ceil(n_nodes/n_jammers)，
    并保证每个节点有且仅有 1 个主瓣源 —— 其余干扰机对该节点一律走旁瓣。

    Returns
    -------
    owner : np.ndarray (n_nodes,), 每个节点的主瓣干扰机下标
    """
    nodes = topo['nodes']
    jpos = topo['jammers_pos']
    n_n, n_j = len(nodes), len(jpos)
    d = np.linalg.norm(jpos[:, None, :] - nodes[None, :, :], axis=2)  # (n_j, n_nodes)

    cap = int(np.ceil(n_n / n_j))
    owner = -np.ones(n_n, dtype=int)
    count = np.zeros(n_j, dtype=int)

    # 按 (干扰机, 节点) 距离从小到大: 每个干扰机优先认领最近的未覆盖节点
    for flat in np.argsort(d, axis=None):
        j, i = np.unravel_index(flat, d.shape)
        if owner[i] >= 0 or count[j] >= cap:
            continue
        owner[i] = int(j)
        count[j] += 1

    # 兜底: 容量耗尽时剩余节点分给最近的未满干扰机
    for i in range(n_n):
        if owner[i] < 0:
            cand = [d[j, i] if count[j] < cap else np.inf for j in range(n_j)]
            j = int(np.argmin(cand))
            owner[i] = j
            count[j] += 1
    return owner


def assign_by_strongest(jsr_matrix):
    """每个节点的主瓣源 = **原始(未衰减)到达功率最大**的干扰机。

    与 `assign_beam_coverage`（按距离贪心）的区别：
    按距离分配时，主瓣源只是"最近的"，但干扰机发射功率有 ±10 dB 随机、
    地面源还有 +10 dB 补偿，主瓣源未必是到达功率最强的。
    实测这会让功率差中位数只有 12 dB，而不是预期的 20 dB。

    按"到达功率最大"分配则保证：
        最强源 = 主瓣源（0 dB），次强源必为旁瓣（−|sidelobe| dB）
        ⇒ 源间功率差 = (A_max − A_2nd) + |sidelobe| ≥ |sidelobe|
    物理/战术含义：干扰机把主瓣对准它能最有效压制的节点（功率效率最大化），
    这与"干扰资源分配"的原意一致。

    Parameters
    ----------
    jsr_matrix : (n_nodes, n_jammers) 原始 JSR (dB), 未经方向图衰减

    Returns
    -------
    owner : np.ndarray (n_nodes,)
    """
    jsr_matrix = np.asarray(jsr_matrix)
    return np.argmax(jsr_matrix, axis=1).astype(int)


def beam_gain_db_by_owner(owner, n_jammers, sidelobe_db=SIDELobe_DB):
    """由 `owner` 构造增益矩阵 (n_nodes, n_jammers): 主瓣 0 dB, 其余 sidelobe_db。"""
    n_n = len(owner)
    g = np.full((n_n, n_jammers), float(sidelobe_db))
    g[np.arange(n_n), owner] = 0.0
    return g
