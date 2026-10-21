"""策略决策层（目标②）：按识别出的干扰类型选择抗干扰手段。

为什么独立成模块
----------------
原先这段路由逻辑写在 `ber_eval.py` 里，`demo_closed_loop.py`（交互式闭环演示）
只 import 了 `frequency_notch`，7 类一律走陷波 —— 于是**演示脚本跑的路径和主
评估跑的路径不一致**：直接转发(type5) 和扫频(type3) 在演示里用的是对它们无效的
手段，打印出来的抑制量是假的。

本模块把路由逻辑抽出来，让 `ber_eval.py` 与 `demo_closed_loop.py` 共用同一套
分发，保证"演示看到的 = 论文报的"。
（对应 `抗干扰方案设计_20261010.md` 的 P2 项：策略选择层独立成 strategy_router.py）

7 类 → 手段映射
---------------
=====  ============================  ==========================
type   干扰                          手段
=====  ============================  ==========================
0      多音       带外离散谱线        频域陷波
1      窄带       带外小块            频域陷波
2      宽带       横跨通信带           频率跳变（选干净子带，传输策略，见 freq_hopping.py）
3      扫频       扫过通信频段         FRFT 域窄陷波
4      梳状       带外等间隔谱线       频域陷波
5      直接转发    与通信同频重叠       二径信道均衡抵消（ICS）
6      调制转发    带外搬移            频域陷波
=====  ============================  ==========================
"""
from anti_jamming.notch_filter import frequency_notch
from anti_jamming.ics_canceller import repeater_mitigate
from anti_jamming.frft_mitigate import frft_mitigate

JAMMING_NAMES = ['多音', '窄带', '宽带', '扫频', '梳状', '直接转发', '调制转发']

# 干扰类型 → 抗干扰手段
#   默认手段 = 频域陷波; type 5 直接转发同频重叠 → 转发信道均衡抵消;
#   type 3 线性扫频扫过通信频段 → FRFT 域窄陷波
REPEATER_TYPES = {5}
SWEEP_TYPES = {3}

STRATEGY_NAMES = {
    0: '陷波', 1: '陷波', 2: '跳频',
    3: 'FRFT', 4: '陷波',
    5: 'ICS',  6: '陷波',
}


def strategy_name(type_id):
    """返回该类型对应的抗干扰手段名（供日志/演示打印用）。"""
    return STRATEGY_NAMES.get(int(type_id), '陷波')


def mitigate(rx, fs, type_id, cf_pred, bw_pred, sr_pred):
    """按识别出的干扰类型选择抗干扰手段（策略决策层的核心）。

    Parameters
    ----------
    rx : np.ndarray (complex), shape (N,)
        接收信号（通信 + 干扰 + 噪声）
    fs : float
        采样率 (Hz)
    type_id : int
        干扰类型 0~6（模型预测值，或 oracle 真值）
    cf_pred, bw_pred, sr_pred : float
        模型回归出的中心频率 (Hz) / 带宽 (Hz) / 扫频速率 (Hz/s)

    Returns
    -------
    out : np.ndarray (complex64), shape (N,)
        抗干扰后的信号，与输入等长对齐
    """
    if type_id in REPEATER_TYPES:
        # 直接转发: 同频, 频域不可分 → 二径信道估计 + 稳定逆滤波抵消
        # (RF 域多抽头延迟线结构, 置于 ADC 之前, 同时保护动态范围)
        return repeater_mitigate(rx, fs)
    if type_id in SWEEP_TYPES:
        # 线性扫频: 扫过通信频段, 固定陷波压不住 → 匹配啁啾率的 FRFT 域窄陷波
        return frft_mitigate(rx, fs, sr_pred, cf_pred, bw_pred)
    # type 2 宽带: 陷波无效(物理边界)。其真正手段是频率跳变(传输策略),
    # 收发双方在干净子带跳变, 无法在"接收端后处理"这一层完成 ——
    # 由 anti_jamming/freq_hopping.py 在 ber_eval.py 的链路层实现(见那里),
    # 这里对 type 2 仍回落到陷波, 仅作接口兜底。
    return frequency_notch(rx, fs, cf_pred, bw_pred)
