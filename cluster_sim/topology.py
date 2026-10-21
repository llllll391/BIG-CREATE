"""目标③ 拓扑层: 30 节点部署、分簇、邻居图、干扰源部署。

与方案 §四 一致:
  - 30 节点, 6×5 栅格两层 (15 + 15), 空域 2 km × 2 km, 高度 300 / 500 m
  - 3 个簇首, 每簇 10 节点; 簇首 → 地面站
  - 邻居定义: 欧氏距离 < r_nb (默认 400 m)
  - 干扰源 3~8 个 (地面固定 + 机载移动混合)
"""
import numpy as np

# === 场景几何参数 (方案 §四) ===
AREA_SIZE = 2000.0            # 空域边长 (m), 2 km × 2 km
ALT_LAYERS = (300.0, 500.0)   # 两层高度 (m)
N_NODES = 30                  # 节点数 (题目硬要求)
N_HEADS = 3                   # 簇首数
NEIGHBOR_RADIUS = 400.0       # 邻域半径 r_nb (m)
CARRIER_FREQ = 2.4e9          # 载频 2.4 GHz (只用于算路径损耗)

# 干扰源类型 (方案 §五): 地面固定多音/窄带/梳状 + 宽带/扫频 + 机载直接/调制转发
# 默认 7 个源, 覆盖全部 7 类, 每种一类
DEFAULT_JAMMER_TYPES = [0, 1, 2, 3, 4, 5, 6]


def deploy_nodes(seed=0, n_nodes=N_NODES, alt_layers=ALT_LAYERS,
                 area=AREA_SIZE):
    """部署 n_nodes 个节点, 返回 (n_nodes, 3) 坐标 [x, y, z] (m)。

    两层栅格: 每层 n_nodes/2 个, 用 5 列 × 3 行铺满 2km×2km (5×3=15)。
    上层加 ±30m 的 xy 抖动, 避免与下层垂直完全对齐。
    """
    rng = np.random.default_rng(seed)
    per_layer = n_nodes // len(alt_layers)          # 每层 15 个
    n_cols, n_rows = 5, 3                           # 5×3=15
    xs = np.linspace(area * 0.1, area * 0.9, n_cols)
    ys = np.linspace(area * 0.1, area * 0.9, n_rows)

    nodes = []
    for li, z in enumerate(alt_layers):
        for y in ys:
            for x in xs:
                jx = rng.uniform(-30, 30) if li > 0 else 0.0
                jy = rng.uniform(-30, 30) if li > 0 else 0.0
                nodes.append([x + jx, y + jy, z])
    # 若 n_nodes 不是每层数的整数倍, 截断或补齐
    return np.asarray(nodes[:n_nodes], dtype=np.float64)


def pick_heads(node_pos, n_heads=N_HEADS, seed=0):
    """选 n_heads 个几何上尽量分散的节点作簇首 (kmeans++ 式贪心最远点)。"""
    rng = np.random.default_rng(seed)
    idx = [int(rng.integers(len(node_pos)))]
    for _ in range(1, n_heads):
        # 每个节点到已选簇首的最近距离
        dmin = np.min(np.linalg.norm(
            node_pos[:, None, :] - node_pos[idx][None, :, :], axis=2), axis=1)
        idx.append(int(np.argmax(dmin)))
    return np.asarray(idx)


def assign_clusters(node_pos, head_idx):
    """每节点归到最近的簇首。返回 (cluster_id[n], head_idx)。cluster_id ∈ 0..n_heads-1。"""
    head_pos = node_pos[head_idx]
    d = np.linalg.norm(node_pos[:, None, :] - head_pos[None, :, :], axis=2)  # (n, n_heads)
    cluster_id = np.argmin(d, axis=1)
    return cluster_id, np.asarray(head_idx)


def neighbor_graph(node_pos, radius=NEIGHBOR_RADIUS):
    """返回邻接表 list[list[int]]: 欧氏距离 < radius 的节点互为邻居。"""
    d = np.linalg.norm(node_pos[:, None, :] - node_pos[None, :, :], axis=2)
    adj = np.where((d < radius) & (np.eye(len(node_pos)) == 0))
    nb = [[] for _ in range(len(node_pos))]
    for i, j in zip(*adj):
        nb[i].append(j)
    return nb


def deploy_jammers(seed=0, n_jammers=len(DEFAULT_JAMMER_TYPES),
                   types=None, area=AREA_SIZE):
    """部署干扰源, 返回 (positions[n,3], types[n], airborne[n])。

    均匀环绕在空域中心周围 (半径 ~0.35·area), 保证每个源覆盖一个角度扇区、
    各自有被它主导的节点 —— 避免随机摆放导致某些类型从不冒头。
    前 5 个地面固定 (z=0), 其余机载 (z=200~500m)。
    """
    rng = np.random.default_rng(seed)
    if types is None:
        types = DEFAULT_JAMMER_TYPES[:n_jammers]

    cx = cy = area / 2
    pos, airborne = [], []
    for k in range(n_jammers):
        # 上半圆放置 (0~π): 干扰源集中在上半区, 下半区节点离源远 → JSR 压低,
        # 让"识别率 vs JSR"曲线跨正负、有真实退化
        angle = np.pi * k / max(1, n_jammers - 1) + rng.uniform(-0.1, 0.1)
        r = area * 0.40 + rng.uniform(-80, 80)          # 半径 ~800m
        x = np.clip(cx + r * np.cos(angle), 0, area)
        y = np.clip(cy + r * np.sin(angle), 0, area)
        if k < 5:                                        # 地面固定
            pos.append([x, y, 0.0])
            airborne.append(False)
        else:                                            # 机载移动
            pos.append([x, y, rng.uniform(200, 500)])
            airborne.append(True)
    return np.asarray(pos, dtype=np.float64), np.asarray(types, dtype=int), np.asarray(airborne)


def ground_station(area=AREA_SIZE):
    """地面站位置: 空域中心地面。"""
    return np.array([area / 2, area / 2, 0.0], dtype=np.float64)


def build_topology(seed=0, n_nodes=N_NODES, n_heads=N_HEADS, n_jammers=None,
                   jammer_types=None):
    """一键构建拓扑, 返回 dict: nodes / heads / cluster_id / neighbors /
    jammers_pos / jammer_types / ground。"""
    node_pos = deploy_nodes(seed=seed, n_nodes=n_nodes)
    head_idx = pick_heads(node_pos, n_heads, seed=seed + 1)
    cluster_id, head_idx = assign_clusters(node_pos, head_idx)
    nb = neighbor_graph(node_pos)
    if n_jammers is None:
        n_jammers = len(DEFAULT_JAMMER_TYPES) if jammer_types is None else len(jammer_types)
    jam_pos, jam_types, jam_airborne = deploy_jammers(
        seed=seed + 2, n_jammers=n_jammers, types=jammer_types)
    return {
        'nodes': node_pos,           # (30, 3)
        'heads': head_idx,           # (3,)
        'cluster_id': cluster_id,    # (30,)
        'neighbors': nb,             # list[list[int]]
        'jammers_pos': jam_pos,      # (n_j, 3)
        'jammer_types': jam_types,   # (n_j,)
        'jammer_airborne': jam_airborne,  # (n_j,) bool
        'ground': ground_station(),
    }
