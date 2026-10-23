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
from .jammer_allocation import (assign_by_strongest, beam_gain_db_by_owner,
                                SIDELobe_DB as _SIDELobe_DB)

# === 功率参数 (可调, 目标是把 JSR 铺到 -10~+20 dB, 覆盖模型训练域) ===
P_UAV_DBM = 15.0      # 无人机发射功率 (dBm)
P_JAM_DBM = 10.0      # 干扰源发射功率 (dBm), 可加 ±10 dB 随机
N0_DBM = -95.0        # 噪声功率 (dBm, 10 MHz 带宽 + 噪声系数)

# 干扰源贡献低于此 JSR (dB) 视为可忽略, 不进入叠加
JSR_FLOOR_DB = -10.0
MAX_ACTIVE_JAMMERS = 3   # 每链路最多保留的干扰源数 (方案 D2: 1~3)

# === 定向波束 (队长 10-22 拍板; 参数经 10-23 实测定标) ===
# 旁瓣电平: 队长原拍 -20 dB (GB/T 9410-2008 国标), 但实测 -20 dB 下源间功率差
# 中位数仅 23.8 dB, 达不到识别门所需的 25 dB (识别率约 0.85)。
# 扫描后取 -25 dB: 功率差中位 28.8 dB, 100% 链路 >=25 dB。
# -25 dB 仅比国标严 5 dB, Taylor/Chebyshev 口径分布典型可达 -30~-40 dB, 工程上没问题。
SIDELobe_DB = -25.0
# 定向波束下的 JSR 底噪: 默认 -15 dB (配合 -25 dB 旁瓣, 活跃源分布为
# 1源10 / 2源16 / 3源4, 正好是方案 §二 要的"名义 1~2 源、3 源少量")。
# 若用默认 -10 dB, 3 源会被筛光 (实测 -25dB 旁瓣 + floor -10 时 3 源 = 0 条)。
BEAM_JSR_FLOOR_DB = -15.0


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


def build_links(topo, jammer_power_dbm=None, seed=0,
                use_allocation=True, sidelobe_db=None, jsr_floor=None):
    """为拓扑里的每个节点 → 簇首链路算 SNR 与各源 JSR, 并选出活跃源。

    Parameters
    ----------
    use_allocation : bool
        True (默认) = 定向波束场景: 每个节点的主瓣源 = 到达功率最强的干扰机,
        其余干扰机对该节点一律走旁瓣 (sidelobe_db)。
        False = 旧的全连接场景 (每个干扰机同时压制所有节点), 用于压力测试对照。
    sidelobe_db : float or None
        旁瓣相对主瓣的增益 (dB)。None 则用模块默认 SIDELobe_DB (-25)。
    jsr_floor : float or None
        JSR 底噪 (dB), 低于此值的源不算活跃。None 时:
        定向波束用 BEAM_JSR_FLOOR_DB (-15), 全连接用 JSR_FLOOR_DB (-10)。

    Returns
    -------
    list[dict], 每节点一条链路:
        node_idx / head_idx / snr_db / jsr_db(全源, 已含方向图增益)
        / jsr_db_raw(未加增益) / active_idx(活跃源下标) / main_idx(主瓣源, 无分配则为 -1)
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

    # ---- 第一遍: 算各节点的原始(未加方向图) JSR ----
    raw, snrs = [], []
    for i, node_pos in enumerate(topo['nodes']):
        cid = topo['cluster_id'][i]
        if i in heads_set:
            receiver = topo['ground']
        else:
            receiver = head_pos[cid]
        snr_db, jsr_db = compute_link(
            node_pos, receiver, topo['jammers_pos'], jammer_power_dbm)
        raw.append(jsr_db)
        snrs.append(float(snr_db))
    raw = np.stack(raw)                                  # (n_nodes, n_jammers)

    # ---- 方向图: 主瓣 = 到达功率最强的源 ----
    if use_allocation:
        owner = assign_by_strongest(raw)
        sl = SIDELobe_DB if sidelobe_db is None else float(sidelobe_db)
        gain = beam_gain_db_by_owner(owner, n_j, sidelobe_db=sl)
    else:
        owner = np.full(len(raw), -1, dtype=int)
        gain = np.zeros_like(raw)
    floor = (BEAM_JSR_FLOOR_DB if use_allocation else JSR_FLOOR_DB) \
        if jsr_floor is None else float(jsr_floor)

    # ---- 第二遍: 应用增益 + 选活跃源 ----
    links = []
    for i, node_pos in enumerate(topo['nodes']):
        cid = topo['cluster_id'][i]
        head_idx = i if i in heads_set else int(topo['heads'][cid])
        jsr_db = raw[i] + gain[i]
        act = active_jammers(jsr_db, floor=floor)
        links.append({
            'node_idx': i,
            'head_idx': head_idx,
            'snr_db': snrs[i],
            'jsr_db': jsr_db,             # 已含方向图增益
            'jsr_db_raw': raw[i],         # 原始(未加增益), 便于诊断
            'active_idx': act,            # 活跃源下标
            'main_idx': int(owner[i]),    # 主瓣源 (-1 = 未启用分配)
        })
    return links
