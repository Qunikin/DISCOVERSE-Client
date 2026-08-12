"""policy/act — ACT 推理策略 (抱取/放下)。

与 policy/smolvla 同架构 (子进程 venv python 推理)。
差异 (对齐 DISCOVERSE/demo/task_act/act_infer.py):
  - 无语言指令 / 无 VLM (模型由 ckpt 区分)
  - 图像 640×480 不裁剪 (smolvla 中心裁剪 480×480)
  - chunk_size 从权重 config 读取, 推理一次填满整 chunk
  - 完成判定 = 双臂动作收敛 (early-stop)
"""
