"""目标③ L2 串行干扰消除 (SIC): 多源叠加下迭代"识别最强源 → 重构 → 减去"。

与方案 §七 L2 一致。模型只在单干扰上训练过, 多源叠加会污染第一次识别;
SIC 依次减掉最强源, 让后续识别看得更清。

宽带(type2)是横跨全带的噪声地板, 无法在接收端"减去"(陷波会连通信一起挖),
遇到即停止迭代, 交给 freq_hopping 在链路层处理。
"""
import numpy as np

from anti_jamming.strategy_router import mitigate
from anti_jamming.demo_closed_loop import predict


def sic_cancel(rx, model, transform, fs, K=3, stop_ratio=0.02):
    """串行干扰消除, 返回 (净化信号, 依次消除的类型列表)。"""
    r = rx.astype(np.complex128)
    removed = []
    for _ in range(K):
        x_iq = np.stack([r.real, r.imag]).astype(np.float32)
        t_k, cf_k, bw_k, sr_k = predict(model, transform, x_iq)
        bw_k = float(np.clip(bw_k, 0.5e6, 80e6))
        if t_k == 2:                      # 宽带 → 交给跳频, 停止
            break
        r_clean = mitigate(r, fs, t_k, cf_k, bw_k, sr_k)
        jam_est = r - r_clean             # 重构出的干扰 = 原信号 − 净化信号
        # 减掉的能量占比太小 → 已收敛, 停止
        if np.mean(np.abs(jam_est) ** 2) < stop_ratio * np.mean(np.abs(r) ** 2):
            break
        r = r - jam_est
        removed.append(int(t_k))
    return r.astype(np.complex64), removed
