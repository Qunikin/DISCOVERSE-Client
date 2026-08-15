"""全局常量与 19 维控制向量 ``tc`` 索引布局。

布局 (与 MMK2 关节一一对应)::

    [0] vx  [1] wz  [2] slide  [3] head_yaw  [4] head_pitch
    [5:11] 左臂 6 关节  [11] grip_l  [12:18] 右臂 6 关节  [18] grip_r
"""
import os
from enum import IntEnum

USE_AGENT = True                   #: 控制模式
USE_WEBUI = True                   #: WebUI 控制台 (frontend/webui, 内嵌 uvicorn)

#: WebUI 监听地址/端口 (host 网络直通宿主; 端口可用环境变量 WEBUI_PORT 覆盖)
WEBUI_HOST = "0.0.0.0"
WEBUI_PORT = int(os.environ.get("WEBUI_PORT", "7860"))

TASK_TIMEOUT = 30.0                 #: 单状态超时 (秒), 防止状态卡死
SPEED = 2.5                         #: 全局动作速度系数
#: 任务步骤序列文件
SEQUENCE = ("state_sequence_agent.yaml" if USE_AGENT
            else "state_sequence.yaml")
PRELOAD_POLICY = True               #: 策略权重异步预加载


class TCIndex(IntEnum):
    """控制向量 ``tc`` 索引布局 (19 维), 由公式推导自动平移。"""

    VX = 0                  # 底盘线速度
    WZ = 1                  # 底盘角速度
    SLIDE = 2               # 躯干滑台
    HEAD_YAW = 3            # 头部偏航
    HEAD_PITCH = 4          # 头部俯仰
    LEFT_ARM = 5            # 左臂 6 关节起始 [5:11]
    GRIP_L = LEFT_ARM + 6   # 左夹爪
    RIGHT_ARM = GRIP_L + 1  # 右臂 6 关节起始 [12:18]
    GRIP_R = RIGHT_ARM + 6  # 右夹爪


#: 控制向量总维度
CTRL_DIM = int(TCIndex.GRIP_R) + 1

IDX_VX = TCIndex.VX
IDX_WZ = TCIndex.WZ
IDX_SLIDE = TCIndex.SLIDE
IDX_HEAD_YAW = TCIndex.HEAD_YAW
IDX_HEAD_PITCH = TCIndex.HEAD_PITCH
IDX_LEFT_ARM = TCIndex.LEFT_ARM
IDX_RIGHT_ARM = TCIndex.RIGHT_ARM
IDX_GRIP_L = TCIndex.GRIP_L
IDX_GRIP_R = TCIndex.GRIP_R
