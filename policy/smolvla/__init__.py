"""policy.smolvla — SmolVLA 策略推理 (manip: smolvla 步骤)。

主进程侧 ``SmolVLARunner`` (policy.py) spawn venv 推理子进程
(process.py), 订阅三路图像、组装观测、执行动作队列; 完成判定为
动作收敛 + 时长兜底。顶层不 import lerobot/torch。
"""
