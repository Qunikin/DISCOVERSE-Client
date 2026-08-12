"""utils.py — 操控辅助层 (纯函数 + 模块级日志, 零 robot 依赖)。

从 manipulation.py 拆出的辅助层; 经 ``from control.utils import *``
(__all__ 白名单) 汇入 manipulation 命名空间。

分组: 日志 / body_pos / EVAL_REGISTRY / 笛卡尔数学 (_rot_angle …
_cart_pose) / 轨迹规划 (_solve_arm … update_cartesian, 含 CART_*/WP_*)。
"""
from __future__ import annotations

import math
import os as _os
import time as _time
from typing import Optional

import numpy as np

from core.constants import IDX_LEFT_ARM, IDX_RIGHT_ARM, IDX_SLIDE, SPEED

# ═══════════════════════════════════════════════════════════════════════════════
# ── 日志 (文件全量 manip.log + 终端事件 _tlog) ─────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

_DEBUG = _os.environ.get("DISC_DEBUG", "0") == "1"
_log_fp = None
_policy_fp = None


def _log(*args, **kwargs):
    """动作日志 → 日志文件夹内 manip.log (全量细节, 终端不输出)。

    保留 [MaNip] 前缀; 由 setup_log_file 打开文件后生效。
    """
    if not _DEBUG or _log_fp is None:
        return
    try:
        _log_fp.write("[MaNip] " + " ".join(str(a) for a in args) + "\n")
        _log_fp.flush()
    except Exception:
        pass


def _plog(*args, **kwargs):
    """策略推理日志 → 日志文件夹内 policy.log (全量细节)。

    保留 [Policy] 前缀; 由 setup_policy_log_file 打开文件后生效。
    smolvla 推理的详细状态/时序/判定信息写这里, 不污染 manip.log。
    """
    if not _DEBUG or _policy_fp is None:
        return
    try:
        _policy_fp.write("[Policy] " + " ".join(str(a) for a in args) + "\n")
        _policy_fp.flush()
    except Exception:
        pass


def _tlog(*args, **kwargs):
    """终端事件日志: 每类事件一行 (缩进 2 空格), 信息简洁。

    与 _log (文件全量) 互补 — 终端只呈现事件级摘要:
      - 步骤进入/完成/超时由 sequence 输出 (顶格)
      - 本函数输出动作事件 (nav/ik/traj/slide/rotate 等, 缩进行)
    """
    if not _DEBUG:
        return
    print("  " + " ".join(str(a) for a in args), flush=True)


def set_debug(enabled: bool):
    """外部控制调试日志开关 (终端事件 + 文件日志)。"""
    global _DEBUG
    _DEBUG = enabled


def setup_log_file(log_dir: str):
    """设置动作日志文件: {log_dir}/manip.log。

    robot.py 启动时调用一次 (MANIP_LOG_DIR 环境变量 = client_<time> 文件夹);
    未调用时 _log 静默丢弃。
    """
    global _log_fp
    if _log_fp is not None:
        try:
            _log_fp.close()
        except Exception:
            pass
        _log_fp = None
    _os.makedirs(log_dir, exist_ok=True)
    fname = _os.path.join(log_dir, "manip.log")
    _log_fp = open(fname, "w")
    _log_fp.write(f"# manip log\n# started: {_time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    _log_fp.flush()


def setup_policy_log_file(log_dir: str):
    """设置策略推理日志文件: {log_dir}/policy.log。

    smolvla 推理的详细状态/时序/判定日志 (与 manip.log 平行)。
    未调用时 _plog 静默丢弃。
    """
    global _policy_fp
    if _policy_fp is not None:
        try:
            _policy_fp.close()
        except Exception:
            pass
        _policy_fp = None
    _os.makedirs(log_dir, exist_ok=True)
    fname = _os.path.join(log_dir, "policy.log")
    _policy_fp = open(fname, "w")
    _policy_fp.write(f"# policy log\n# started: {_time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    _policy_fp.flush()


# ═══════════════════════════════════════════════════════════════════════════════
# ── 工具 ──────────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def body_pos(robot, target) -> Optional[np.ndarray]:
    """target 解析 → 世界坐标 (3,)。支持:

    - ``str``   : 感知缓存 ``robot._targets[name]`` (perceive 写入)
    - 数字序列  : 直接作为世界坐标
    - ``None``  : 返回 None (由调用方解释)
    """
    if target is None:
        return None
    if isinstance(target, str):
        tgt = getattr(robot, "_targets", {}).get(target)
        if tgt is None:
            raise KeyError(f"body_pos: unknown target '{target}' "
                           f"(perceive 步骤未锁定或未定义)")
        return np.asarray(tgt, float)
    return np.asarray(target, float)


#: yaml 表达式可调用的动态函数注册表 (由 pathfinding.register 注册)
EVAL_REGISTRY: dict = {}


def register_eval_func(name: str, fn):
    """注册 yaml 表达式可调用的函数 (如 target_body)。"""
    EVAL_REGISTRY[name] = fn


# ═══════════════════════════════════════════════════════════════════════════════
# ── 笛卡尔插值轨迹 (夹爪指向单调对准) ──────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

#: 笛卡尔插值轨迹参数 (move_arm 求解成功后启用), 时长在 _plan_arm 中
#: 整体除以全局速度系数 SPEED (含最短时长 CART_MIN_T):
#: 位置直线 + 姿态 slerp → 夹爪指向单调对准, 消除关节空间直线插值
#: 的"腕部先内收再到达"问题。
CART_VEL = 0.15    # 臂端位置速度 (m/s)
CART_OMEGA = 1.2   # 姿态角速度 (rad/s), 对齐 MAX_VEL
CART_MIN_T = 0.8   # 最短轨迹时长 (s)

#: 稀疏笛卡尔路点规划参数 (move_arm 重构):
#: 只解 K 个路点 (每臂 ≤WP_MAX 次 IK), 由发布器线程内零 IK 的路点状态机
#: 在线逼近 — 不依赖墙钟帧序, 顺应服务器"最新值采样保持"语义。
WP_SPACING = 0.07    # 路点间端部位移间距 (m), 间距内关节线性插值指向偏差可忽略
WP_MIN = 4           # 最少路点数 (含起点/终点)
WP_MAX = 16          # 最多路点数 (含起点/终点)


def _rot_angle(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """两旋转矩阵夹角 (rad)。"""
    M = Ra.T @ Rb
    cos_a = float(np.clip((np.trace(M) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.arccos(cos_a))


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    """旋转矩阵 → 单位四元数 [w, x, y, z] (纯 numpy, 无 scipy 依赖)。"""
    m = np.asarray(R, float)
    t = np.trace(m)
    if t > 0.0:
        s = np.sqrt(t + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, \
            (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, \
            (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, \
            0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, \
            (m[1, 2] + m[2, 1]) / s, 0.25 * s
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    """单位四元数 [w, x, y, z] → 旋转矩阵。"""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _slerp_mat(Ra: np.ndarray, Rb: np.ndarray, t: float) -> np.ndarray:
    """旋转矩阵最短路径 slerp (纯 numpy)。"""
    qa = _mat_to_quat(Ra)
    qb = _mat_to_quat(Rb)
    dot = float(np.dot(qa, qb))
    if dot < 0.0:
        qb = -qb
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        q = qa + t * (qb - qa)
    else:
        theta = float(np.arccos(dot))
        q = (np.sin((1 - t) * theta) * qa + np.sin(t * theta) * qb) \
            / np.sin(theta)
    return _quat_to_mat(q / np.linalg.norm(q))


def _cart_pose(Ta: np.ndarray, Tg: np.ndarray, alpha: float) -> np.ndarray:
    """轨迹插值位姿: 位置线性 + 姿态 slerp (base_link 系)。"""
    T = np.eye(4)
    T[:3, 3] = Ta[:3, 3] * (1 - alpha) + Tg[:3, 3] * alpha
    T[:3, :3] = _slerp_mat(Ta[:3, :3], Tg[:3, :3], alpha)
    return T


# ═══════════════════════════════════════════════════════════════════════════════
# ── 轨迹规划 ──────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def _solve_arm(robot, side: str, pos: np.ndarray, off_world: list,
               rot: np.ndarray) -> Optional[np.ndarray]:
    """单臂纯求解 (不写 tc)。返回 6 维关节角或 None。

    与 move_arm / move_dualarm 共享: 求解参考 = 实时实测
    (sensor_*_qpos 语义), 目标 = 世界 pos + off_world 经 to_base 变换。
    """
    q_meas = robot.larm_meas if side == "l" else robot.rarm_meas
    target = robot.arms.to_base(pos + np.array(off_world), robot.base_xy,
                                float(robot.base_yaw))
    return robot.arms.ik_arm(target, side, rot, q_meas)


def _setup_cart(robot, arm_carts: dict) -> None:
    """设置笛卡尔轨迹 (move_arm 首次求解成功后调用一次)。

    arm_carts: {side: {"pos": base_link 目标位置, "rot": base_link 目标姿态,
    "sol": 最终关节角解}}。起点 = 当前实测关节角 FK。

    稀疏路点规划: 每臂 IK 次数 ≤ WP_MAX, 由 ActionPublisher 路点状态机
    在线逼近 — 不依赖墙钟帧序 (服务器物理不按墙钟跑, 位置伺服低通滤波)。

    robot 无 cart_traj 属性 (测试桩) 时跳过 → 旧路径 (仅写 tc)。
    """
    if not hasattr(robot, "cart_traj"):
        return
    _plan_arm(robot, arm_carts)


def _plan_arm(robot, arm_carts: dict) -> None:
    """稀疏笛卡尔路点规划 (move_arm 核心)。

    只解 K 个 α 采样点 (端部位移间距 WP_SPACING, K∈[WP_MIN, WP_MAX]),
    每个路点一次 ik_arm (参考 = 上一路点解, 分支延续): 臂端路径为
    位置直线 + 姿态 slerp; 路点间由发布器线程内零 IK 的插值状态机
    在线逼近。失败降采样: 任一路点无解 → 删中间路点重试; 只剩首尾
    仍失败 → 直连目标单路点兜底。

    轨迹结构:
      waypoints: {side: (K,6) 关节序列, 首=起点解(α=0), 末=最终解}
      play:      "pub" (publisher 播放) / "manual" (测试桩)
    """
    kdl = robot.arms.kdl
    slide = float(robot.tc[IDX_SLIDE])
    arms: dict = {}
    for side, ac in arm_carts.items():
        q_meas = robot.larm_meas if side == "l" else robot.rarm_meas
        T_start = kdl.forward_kinematics(
            np.append(slide, q_meas),
            index="left" if side == "l" else "right")
        T_start = T_start[0] if side == "l" else T_start[1]
        T_goal = np.eye(4)
        T_goal[:3, 3] = np.asarray(ac["pos"], float)
        T_goal[:3, :3] = np.asarray(ac["rot"], float)
        dist = float(np.linalg.norm(T_goal[:3, 3] - T_start[:3, 3]))
        ang = _rot_angle(T_start[:3, :3], T_goal[:3, :3])
        # 全程时长: 除以 SPEED 统一缩放 (含 CART_MIN_T 最短时长, 否则
        # 短距离轨迹被下限主导, 速度系数失效)
        t_dur = max(dist / CART_VEL, ang / CART_OMEGA, CART_MIN_T) / SPEED
        sol_final = np.asarray(ac["sol"], float)

        # 路点数: 按端部位移间距取整, 限制在 [WP_MIN, WP_MAX]
        k = max(WP_MIN, min(WP_MAX, int(round(dist / WP_SPACING)) + 1))
        if k < 2:
            k = 2
        wp = None
        # 失败降采样: 每次删一半中间路点, 直至只剩首尾
        while k >= 2:
            wp = _solve_waypoints(robot, side, T_start, T_goal, k, q_meas,
                                  sol_final)
            if wp is not None:
                break
            k = (k + 1) // 2
        if wp is None:
            # 兜底: 直连目标单路点 (起=起点解, 终=最终解)
            wp = np.zeros((2, 6))
            wp[0] = _solve_ik_or(robot, side, T_start, q_meas)
            wp[1] = sol_final
            _log(f"[cart] {side} waypoint IK fail → direct fallback")
        arms[side] = {"T_start": T_start, "T_goal": T_goal, "wp": wp,
                      "sol": sol_final, "t_dur": t_dur}
        _log(f"[cart] {side} wp={len(wp)} dist={dist:.3f} ang={ang:.3f} "
             f"t={t_dur:.2f}s")
    # 每臂段时长 = 全程时长 / 路点数 (端部匀速, 段间连续);
    # 总时长取各臂 max (完成判定用)
    for side, a in arms.items():
        a["seg_t"] = a["t_dur"] / (len(a["wp"]) - 1)
    t_total = max(a["t_dur"] for a in arms.values()) if arms else CART_MIN_T
    robot.cart_traj = {
        "dt": 0.01,                              # 兼容字段 (路点模式仅记录)
        "waypoints": {s: a["wp"] for s, a in arms.items()},
        "arms": {s: {"sol": a["sol"]} for s, a in arms.items()},
        "seg_t": {s: a["seg_t"] for s, a in arms.items()},
        "t_dur": t_total,                        # 全程时长 (s)
        "t0": None,                              # publisher 开始播放时设置
        "done": False,
        "written": False,                        # 完成落盘 tc 标志
    }
    # 播放模式: publisher 支持则路点状态机播放 (真机); 否则 manual (测试桩)
    if hasattr(robot, "pub") and hasattr(robot.pub, "set_traj"):
        robot.cart_traj["play"] = "pub"
        robot.pub.set_traj(robot.cart_traj)
    else:
        robot.cart_traj["play"] = "manual"
        robot.cart_traj["t0"] = _time.monotonic()
    n_total = sum(len(a["wp"]) for a in arms.values())
    _log(f"[cart] armed waypoints t_dur={t_total:.2f}s play="
         f"{robot.cart_traj['play']} arms={list(arms)} wp={n_total}")
    _tlog(f"traj armed wp={n_total} t={t_total:.2f}s")


def _solve_waypoints(robot, side: str, T_start: np.ndarray, T_goal: np.ndarray,
                     k: int, q_meas: np.ndarray,
                     sol_final: np.ndarray) -> Optional[np.ndarray]:
    """求解 k 个路点 (含首尾), 任一失败返回 None (调用方降采样重试)。"""
    wp = np.zeros((k, 6))
    prev = None
    for i in range(k):
        alpha = i / (k - 1)
        T = _cart_pose(T_start, T_goal, alpha)
        q_ref = prev if prev is not None else q_meas
        sol = robot.arms.ik_arm(T[:3, 3], side, T[:3, :3], q_ref)
        if sol is None:
            return None
        wp[i] = sol
        prev = sol
    wp[-1] = sol_final                       # 末路点强制到位精度
    return wp


def _solve_ik_or(robot, side: str, T: np.ndarray,
                 q_meas: np.ndarray) -> np.ndarray:
    """兜底: 求解起点位姿 (失败用实测关节角)。"""
    sol = robot.arms.ik_arm(T[:3, 3], side, T[:3, :3], q_meas)
    return sol if sol is not None else np.asarray(q_meas, float)


def _cart_write_final(robot, cart) -> None:
    """轨迹完成落盘: 最终解写回 tc (一次性)。"""
    if cart.get("written"):
        return
    for side, ac in cart["arms"].items():
        if side == "l":
            robot.tc[IDX_LEFT_ARM:IDX_LEFT_ARM + 6] = ac["sol"]
        else:
            robot.tc[IDX_RIGHT_ARM:IDX_RIGHT_ARM + 6] = ac["sol"]
    cart["written"] = True
    _log(f"[cart] written tc (done)")
    _tlog("traj done")


def update_cartesian(robot) -> None:
    """每帧推进 move_arm 笛卡尔轨迹 (sequence.update 调用)。

    - play="pub" (真机): 轨迹由 ActionPublisher 线程推进 (路点状态机,
      零 IK), 本函数只在轨迹完成后把最终解落盘 tc — 否则目标回落旧值
      手臂弹回。
    - play="manual" (测试桩): 本函数按 seg_t 时间插值推进写 tc。
    """
    cart = getattr(robot, "cart_traj", None)
    if cart is None:
        return
    if cart.get("done"):
        _cart_write_final(robot, cart)
        return
    if cart.get("play") == "pub":
        return                                    # publisher 播放中
    # ── manual 模式 (测试/无 publisher): 路点时间插值推进 ──
    wps = cart["waypoints"]
    now = _time.monotonic()
    elapsed = now - cart["t0"]
    seg_ts = cart.get("seg_t", {}) or {}
    any_active = False
    for side, frames in wps.items():
        seg_t = float(seg_ts.get(side, 0.1))
        n_wp = len(frames)
        k = int(elapsed / seg_t) if seg_t > 0 else n_wp - 1
        k = min(max(k, 0), n_wp - 2)
        alpha = min(max(elapsed / seg_t - k, 0.0), 1.0) if seg_t > 0 \
            else 1.0
        wp = frames[k] * (1.0 - alpha) + frames[k + 1] * alpha
        if side == "l":
            robot.tc[IDX_LEFT_ARM:IDX_LEFT_ARM + 6] = wp
        else:
            robot.tc[IDX_RIGHT_ARM:IDX_RIGHT_ARM + 6] = wp
        if k < n_wp - 2 or alpha < 1.0:
            any_active = True
    if not any_active:
        cart["done"] = True
        _cart_write_final(robot, cart)


# ═══════════════════════════════════════════════════════════════════════════════
# ── 导出 (from control.utils import * 白名单) ───────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

__all__ = [
    # 日志
    "_log", "_tlog", "_plog", "set_debug", "setup_log_file",
    "setup_policy_log_file",
    # 工具
    "body_pos", "EVAL_REGISTRY", "register_eval_func",
    # 笛卡尔数学
    "_rot_angle", "_mat_to_quat", "_quat_to_mat", "_slerp_mat", "_cart_pose",
    # 轨迹规划
    "_solve_arm", "_setup_cart", "_plan_arm", "_solve_waypoints",
    "_solve_ik_or", "_cart_write_final", "update_cartesian",
    # 常量
    "CART_VEL", "CART_OMEGA", "CART_MIN_T",
    "WP_SPACING", "WP_MIN", "WP_MAX",
]
