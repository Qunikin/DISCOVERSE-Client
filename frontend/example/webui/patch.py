"""运行时猴补丁层(遵守约束: 不修改 smolAgent 目录下任何文件)。

原理:
- 包装 `mujoco_env.y_env2_pro.SimpleEnv2.grab_image` 类方法:
  专家推理循环 `SmolVLAExpertRunner._run_once` 每一步都会调用 `env.grab_image()`,
  包装器在推理线程内拿到两路原始图像,按约 10Hz 节流推给帧接收者(UI 前端)。
  这避免了在另一线程直接访问 MuJoCo 数据的风险。
- 取消机制: 设置 CANCEL_EVENT 后,下一次 grab_image 抛出 UiStopRequested。
  该异常从 `_run_once` -> `run` -> `run_capability`(_RUN_LOCK 随 with 自动释放)
  -> `execution_node` -> UI worker 之间没有任何 try/except 会拦截,worker 捕获后
  将本次运行标记为「用户停止」。

补丁只存在于本进程内,不落盘、不影响 CLI 独立运行。
"""
from __future__ import annotations

import os
import threading
import time
from io import BytesIO

# 与 policy_runners.py 保持一致: 必须早于任何 mujoco 导入设置 EGL 后端,
# 否则默认 glx 在本机新驱动(595.84+X11)下创建窗口会段错误(SIGSEGV)。
os.environ.setdefault("MUJOCO_GL", "egl")

# 全局取消事件: UI 请求停止当前能力执行
CANCEL_EVENT = threading.Event()


class UiStopRequested(Exception):
    """用户通过 UI 请求中断当前能力执行。"""


_FRAME_HZ = 10.0
_FRAME_SINK = None          # fn(channel:int, jpeg:bytes) -> None, 无订阅时为 None
_SINK_LOCK = threading.Lock()
_PATCHED = False
_ORIG_GRAB = None
_LAST_PUSH = 0.0


def set_frame_sink(fn) -> None:
    """注册/清除帧接收回调(UI 有浏览器连接时注册,断开时置 None 省 CPU)。"""
    global _FRAME_SINK
    with _SINK_LOCK:
        _FRAME_SINK = fn


def has_sink() -> bool:
    """是否有浏览器连接在接收画面(用于空闲预览判断是否抓帧)。"""
    with _SINK_LOCK:
        return _FRAME_SINK is not None


def _enc_jpeg(img) -> bytes:
    import numpy as np
    from PIL import Image
    buf = BytesIO()
    Image.fromarray(np.ascontiguousarray(img)).save(buf, format="JPEG", quality=70)
    return buf.getvalue()


def _push_frame(agent, side=None) -> None:
    """编码并投递画面(0=agentview, 2=sideview;腕部画面已按要求移除);
    编码失败静默忽略(不干扰推理)。"""
    global _LAST_PUSH
    now = time.monotonic()
    if now - _LAST_PUSH < 1.0 / _FRAME_HZ:
        return
    _LAST_PUSH = now
    with _SINK_LOCK:
        sink = _FRAME_SINK
    if sink is None:
        return
    try:
        sink(0, _enc_jpeg(agent))
        if side is not None:
            sink(2, _enc_jpeg(side))
    except Exception:
        pass


def patch_grab_image(frame_hz: float = 10.0) -> bool:
    """包装 y_env2_pro.SimpleEnv2.grab_image(类方法,对懒加载的共享单例同样生效)。

    returns: 是否本次实际执行了补丁(幂等,重复调用返回 False)。
    """
    global _PATCHED, _ORIG_GRAB, _FRAME_HZ
    if _PATCHED:
        return False
    _FRAME_HZ = max(1.0, float(frame_hz))

    import mujoco_env.y_env2_pro as ypro
    _ORIG_GRAB = ypro.SimpleEnv2.grab_image

    def _wrapped(self):
        agent, wrist = _ORIG_GRAB(self)
        if CANCEL_EVENT.is_set():
            raise UiStopRequested("用户停止执行")
        # 原方法内部已采集 sideview 存到 self.rgb_side, 一并推给 UI;
        # 腕部画面已按需求移除, 不再推送(策略推理仍正常使用 wrist 图)。
        _push_frame(agent, getattr(self, "rgb_side", None))
        # 原样返回,保证 render() 依赖的 self.rgb_agent/rgb_ego 属性行为不变
        return agent, wrist

    ypro.SimpleEnv2.grab_image = _wrapped
    _PATCHED = True
    return True


def unpatch() -> None:
    """恢复原始方法(进程退出前调用;正常无需)。"""
    global _PATCHED
    if not _PATCHED:
        return
    try:
        import mujoco_env.y_env2_pro as ypro
        ypro.SimpleEnv2.grab_image = _ORIG_GRAB
    except Exception:
        pass
    _PATCHED = False


# ---------------------------------------------------------------------------
# VLM 路径运行时覆盖: checkpoint 的 config.json 里写死了训练机
# (/root/autodl-tmp/...) 的 SmolVLM2-500M 绝对路径, 换机器后无法解析,
# 导致专家加载报 "Repo id must be in the form..." 错误。
# 注意: SmolVLAConfig.from_pretrained 直接加载会因训练期字段报 DecodingError,
# 所以不能自己加载配置; 改为包装 SmolVLAPolicy.__init__ —— 原始 from_pretrained
# 用基类 PreTrainedConfig 成功加载出 config 对象后, 在构建模型前把
# vlm_model_name 改成本地路径(仅内存, 不落盘)。
# ---------------------------------------------------------------------------
_VLM_PATCHED = False


def patch_vlm_model_path() -> None:
    """包装 SmolVLAPolicy.__init__, 构建模型前修正写死的 VLM 路径。幂等。"""
    global _VLM_PATCHED
    if _VLM_PATCHED:
        return
    _VLM_PATCHED = True
    try:
        from lerobot.common.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    except Exception:
        return

    _orig_init = SmolVLAPolicy.__init__

    def _patched_init(self, config, *args, **kwargs):
        vlm = str(getattr(config, "vlm_model_name", "") or "")
        local = os.environ.get(
            "VLM_MODEL_PATH", "/home/wjw/SmolVLM2-500M-Video-Instruct")
        if vlm and not os.path.isdir(vlm):
            if os.path.isdir(local):
                print(f"[webui] 覆盖 VLM 路径: {vlm} -> {local}", flush=True)
                config.vlm_model_name = local
            else:
                print(f"[webui] 警告: VLM 路径 {vlm} 不存在, "
                      f"本地候选 {local} 也不存在", flush=True)
        return _orig_init(self, config, *args, **kwargs)

    SmolVLAPolicy.__init__ = _patched_init
    print("[webui] VLM 路径覆盖补丁已安装", flush=True)
