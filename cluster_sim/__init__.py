"""目标③ 30 机集群复杂场景仿真 (cluster_sim)。

三层架构 (见 目标3_30机集群仿真方案设计_20261017.md §三):
  层1 场景与信道  topology.py / channel.py / scene.py
  层2 识别       复用 best_model_small_v2.pt (0.9814)
  层3 抗干扰决策 复用 strategy_router.mitigate() + sic.py / consensus.py
  层4 评估        metrics.py

全程推理不训练, 不改动任何已封版文件。
"""
