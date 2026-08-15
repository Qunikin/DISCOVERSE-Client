"""全局常量与 19 维控制向量 ``tc`` 索引布局。

可调运行参数 (控制模式/WebUI/超时/序列文件) 在 ``core/core.yaml``,
本模块启动时加载; 缺失键用默认值兜底。

布局 (与 MMK2 关节一一对应)::

    [0] vx  [1] wz  [2] slide  [3] head_yaw  [4] head_pitch
    [5:11] 左臂 6 关节  [11] grip_l  [12:18] 右臂 6 关节  [18] grip_r
"""
from enum import IntEnum
from pathlib import Path

import yaml

_CONFIG_PATH = Path(__file__).resolve().parent / "core.yaml"


def _load_config() -> dict:
    """加载 core/core.yaml; 缺失/损坏时回退空表 (键级默认值兜底)。"""
    try:
        with open(_CONFIG_PATH, "r", encoding="utf-8") as fp:
            data = yaml.safe_load(fp)
        return data if isinstance(data, dict) else {}
    except OSError:
        return {}


_CFG = _load_config()
_get = lambda key, default: _CFG.get(key, default)  # noqa: E731 - 加载器小工具

USE_AGENT = bool(_get("use_agent", False))          #: 控制模式
USE_WEBUI = bool(_get("use_webui", False))          #: WebUI 控制台

#: WebUI 监听地址/端口 (仅由 core/core.yaml 控制)
WEBUI_HOST = str(_get("webui_host", "0.0.0.0"))
WEBUI_PORT = int(_get("webui_port", 7860))

TASK_TIMEOUT = float(_get("task_timeout", 30.0))    #: 单状态超时 (秒)
SPEED = float(_get("speed", 2.5))                   #: 全局动作速度系数
PRELOAD_POLICY = bool(_get("preload_policy", True))  #: 策略权重异步预加载
#: 任务步骤序列文件: use_agent=true 时固定用 agent 渲染生成的文件
#: (不受 sequence 键影响); 状态机模式用配置的 sequence (缺省 state_sequence.yaml)
SEQUENCE = ("state_sequence_agent.yaml" if USE_AGENT
            else str(_get("sequence", "state_sequence.yaml")))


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
