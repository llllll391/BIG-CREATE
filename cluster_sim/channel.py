"""目标③ 信道层: 自由空间路径损耗 → 每链路的 SNR / JSR + 多源功率叠加。

与方案 §五一致:
  PL(d) = 20·log10(d_km) + 20·log10(f_MHz) + 32.45
  S_i   = P_uav − PL(d_ih)                     # 节点 i → 簇首 h 的有用信号
  J_i   = Σ_j (P_jam,j − PL(d_ij))             # 各干扰源到节点 i 的功率和(功率域)
  JSR_i = J_i − S_i  (dB)
  SNR_i = S_i − N_0   (dB)

注: 干扰功率按"干扰源 → 节点 i"距离计算(而非干扰源→接收端), 这是方案 §五的
建模约定, 目的是让 30 个节点各自 JSR 不同(几何自然铺开)。
"""
import numpy as np

from .topology import CARRIER_FREQ

# === 功率参数 (可调, 目标是把 JSR 铺到 -10~+20 dB, 覆盖模型训练域) ===
P_UAV_DBM = 15.0      # 无人机发射功率 (dBm)
P_JAM_DBM = 10.0      # 干扰源发射功率 (dBm), 可加 ±10 dB 随机
N0_DBM = -95.0        # 噪声功率 (dBm, 10 MHz 带宽 + 噪声系数)

# 干扰源贡献低于此 JSR (dB) 视为可忽略, 不进入叠加
JSR_FLOOR_DB = -10.0
MAX_ACTIVE_JAMMERS = 3   # 每链路最多保留的干扰源数 (方案 D2: 1~3)


def path_loss_db(dist_km):
    """自由空间路径损耗 (dB)。dist_km: 距离 (km)。"""
    return 20 * np.log10(dist_km) + 20 * np.log10(CARRIER_FREQ / 1e6) + 32.45


def _dist_km(a, b):
    """3D 欧氏距离, 单位 km。"""
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / 1000.0)


def compute_link(node_pos, head_pos, jammer_pos, jammer_power_dbm,
                 p_uav=P_UAV_DBM, n0=N0_DBM):
    """计算单条链路 (节点 → 簇首) 的 SNR 与各干扰源的 JSR。

    Returns
    -------
    snr_db : float
        节点到簇首的信噪比 (dB)
    jsr_db : np.ndarray (n_jammers,)
        各干扰源对该节点的干信比 (dB), 顺序与 jammer_pos 一致
    """
    s = p_uav - path_loss_db(_dist_km(node_pos, head_pos))       # 信号收功率 (dBm)
    snr_db = s - n0
    jsr_db = np.array([jp - path_loss_db(_dist_km(node_pos, jp_pos)) - s
                       for jp, jp_pos in zip(jammer_power_dbm, jammer_pos)])
    return snr_db, jsr_db


def active_jammers(jsr_db, floor=JSR_FLOOR_DB, max_k=MAX_ACTIVE_JAMMERS):
    """选出该链路实际叠加的干扰源: 贡献 > floor dB 的, 最多保留 max_k 个最强的。

    Returns
    -------
    idx : np.ndarray (int)
        活跃干扰源下标 (按 JSR 从大到小)
    """
    order = np.argsort(jsr_db)[::-1]              # 从强到弱
    keep = [j for j in order if jsr_db[j] > floor]
    return np.asarray(keep[:max_k], dtype=int)


def build_links(topo, jammer_power_dbm=None, seed=0):
    """为拓扑里的每个节点 → 簇首链路算 SNR 与各源 JSR, 并选出活跃源。

    Returns
    -------
    list[dict], 每节点一条链路:
        node_idx / head_idx / snr_db / jsr_db(全源) / active_idx(活跃源下标)
    """
    rng = np.random.default_rng(seed)
    n_j = len(topo['jammer_types'])
    if jammer_power_dbm is None:
        # 地面源(z=0)离 300~500m 高的节点有垂直距离, 补 +10dB 功率平衡空中源
        boost = np.where(topo['jammer_airborne'], 0.0, 10.0)
        jammer_power_dbm = P_JAM_DBM + boost + rng.uniform(-10, 10, n_j)
    elif np.isscalar(jammer_power_dbm):
        jammer_power_dbm = np.full(n_j, jammer_power_dbm)

    head_pos = topo['nodes'][topo['heads']]
    heads_set = set(topo['heads'].tolist())
    links = []
    for i, node_pos in enumerate(topo['nodes']):
        cid = topo['cluster_id'][i]
        if i in heads_set:
            # 簇首自身: 链路是 簇首 → 地面站 (避免算到自己距离 0)
            receiver = topo['ground']
            head_idx = i
        else:
            receiver = head_pos[cid]                      # 节点 i 所属簇首位置
            head_idx = int(topo['heads'][cid])
        snr_db, jsr_db = compute_link(
            node_pos, receiver, topo['jammers_pos'], jammer_power_dbm)
        act = active_jammers(jsr_db)
        links.append({
            'node_idx': i,
            'head_idx': head_idx,
            'snr_db': float(snr_db),
            'jsr_db': jsr_db,             # 全源
            'active_idx': act,            # 活跃源下标
        })
    return links
