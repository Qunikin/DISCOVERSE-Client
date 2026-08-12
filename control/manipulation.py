"""manipulation.py — client 操控层 (MaNip)。

调用模式::

    MaNip.move_arm(robot, target, raw_off, raw_grip, raw_rot, side)
    MaNip.move_dualarm(robot, target, raw_off, raw_grip, raw_rot)
    MaNip.hoist / lower / raise_head_slide / arm_reset
    MaNip.rotate / move_forward / reverse
    MaNip.perceive(robot, target_name, color="")
    MaNip.step_action(robot)      # 主循环每帧调用
    MaNip.actions_done(robot)     # 完成判定 (arms + nav)

坐标系: 目标位置世界系 → ``arms.to_base`` 转 base_link; 姿态为
base_link 系旋转矩阵, ``raw_rot`` 为 arm_base 系 zyx euler (不受
base_yaw 影响): ``R = R_spine @ R_spine2arm @ Rzyx(euler)``。
本模块不 import rclpy / discoverse — 纯 numpy + duck-typed robot。
"""
from __future__ import annotations

import math
import time as _time
from typing import Optional

import numpy as np

from core.constants import (
    IDX_GRIP_L,
    IDX_GRIP_R,
    IDX_HEAD_PITCH,
    IDX_LEFT_ARM,
    IDX_RIGHT_ARM,
    IDX_SLIDE,
    SPEED,
)
from control import pathfinding as _pf
from control.utils import *  # noqa: F401,F403 — 日志/工具/笛卡尔/轨迹 (__all__ 白名单)
from control.nav_controller import KD_YAW
from control.transforms import (
    ROT_FIXED,
    _mirror_lateral,
    _mirror_rot,
    _rot_from_raw,
    _wrap,
    _xform_offset,
)

# ═══════════════════════════════════════════════════════════════════════════════
# ── 常量 (参数归宿: 真机标定参数回归本文件) ──────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

#: 非 perceive 步骤的检测触发节流 (s): 低频保活, 保持检测新鲜
WARM_TRIGGER_PERIOD = 1.0

# ═══════════════════════════════════════════════════════════════════════════════
# ── 机械臂 ────────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def move_arm(robot, target, raw_off=None, raw_grip: Optional[float] = None,
             raw_rot=None, side: str = "r"):
    """控制机械臂移动到 target 上方。

    side="both" = 右臂 + 左臂镜像两次求解 (offset/rot 内部镜像)。

    Args:
        target:   body 名称 / 世界坐标。
        raw_off:  相对目标的 [前, 左, 上] 偏移 (机器人系, 按 base_yaw 变换)。
        raw_grip: 夹爪开度 (0=闭合, 1=全开)。None → 保持当前 (不写)。
        raw_rot:  arm_base 系 zyx euler (rad), 与朝向无关。None → 真机标定固定姿态。
        side:     "r" / "l" / "both" (both=双臂镜像)。

    Returns:
        bool: IK 是否全部求解成功 (False 时调用方应稍后重试)。
    """
    yaw = float(robot.base_yaw)
    _enable_hold(robot)   # 抱取时锁定底盘, 抗反作用力漂移

    if side == "both":
        return move_dualarm(robot, target, raw_off, raw_grip, raw_rot)

    pos = body_pos(robot, target)
    if pos is None:
        raise ValueError("move_arm: target 不能为 None")

    off = _xform_offset(raw_off, yaw) if raw_off is not None else [0.0, 0.0, 0.0]
    rot = _rot_from_raw(raw_rot, side) if raw_rot is not None else ROT_FIXED[side]

    sol = _solve_arm(robot, side, pos, off, rot)
    if sol is None:
        _log(f"[move_arm] {side.upper()} IK FAIL off={off} rot={raw_rot}")
        _tlog(f"ik fail ({side})")
        return False

    # 笛卡尔轨迹: 夹爪指向单调对准; 有 cart 时关节解不写 tc (由 publisher
    # 按路点轨迹播放), 避免"先写最终解再拉回起点"的目标跳变
    use_cart = hasattr(robot, "cart_traj")
    if side == "l":
        if raw_grip is not None:
            robot.tc[IDX_GRIP_L] = raw_grip
        if not use_cart:
            robot.tc[IDX_LEFT_ARM:IDX_LEFT_ARM + 6] = sol
    else:
        if raw_grip is not None:
            robot.tc[IDX_GRIP_R] = raw_grip
        if not use_cart:
            robot.tc[IDX_RIGHT_ARM:IDX_RIGHT_ARM + 6] = sol
    if use_cart:
        target_base = robot.arms.to_base(pos + np.array(off), robot.base_xy, yaw)
        _setup_cart(robot, {side: {"pos": target_base, "rot": rot, "sol": sol}})
    _log(f"[move_arm] side={side} target=({pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f}) "
         f"off={[round(x, 3) for x in off]} grip={raw_grip} rot={raw_rot} ok=True")
    _tlog(f"ik ok q5={sol[4]:+.2f} ({side})")
    return True


def move_dualarm(robot, target, raw_off=None,
                 raw_grip: Optional[float] = None, raw_rot=None):
    """双臂镜像操作 (move_arm side="both" 的实现)。

    全原子写入: 左右臂各自求解, 全部成功才一次性写入 tc, 任一失败
    tc 完全不动 (避免半原子写入 → 目标跳变 → 手臂抽动)。
    左臂 offset/rot 镜像: raw_rot 机器人系基准, 直接 [-r0, r1, -r2]。
    """
    pos = body_pos(robot, target)
    if pos is None:
        raise ValueError("move_dualarm: target 不能为 None")
    yaw = float(robot.base_yaw)

    # 两臂求解对称: 右臂直接参数, 左臂 offset/rot 镜像
    off_r = _xform_offset(raw_off, yaw) if raw_off is not None \
        else [0.0, 0.0, 0.0]
    rot_r = _rot_from_raw(raw_rot, "r") if raw_rot is not None \
        else ROT_FIXED["r"]
    sol_r = _solve_arm(robot, "r", pos, off_r, rot_r)
    if sol_r is None:
        _log(f"[move_dualarm] R IK FAIL off={off_r}")
        _tlog("ik fail (r)")
        return False

    off_l = _mirror_lateral(off_r, yaw) if raw_off is not None \
        else [0.0, 0.0, 0.0]
    rot_l = _rot_from_raw(_mirror_rot(raw_rot), "l") if raw_rot is not None \
        else ROT_FIXED["l"]
    sol_l = _solve_arm(robot, "l", pos, off_l, rot_l)
    if sol_l is None:
        _log(f"[move_dualarm] L IK FAIL off={off_l}")
        _tlog("ik fail (l)")
        return False

    # 全部成功: 一次性写入 (原子) — 有 cart 时关节解不写 tc (由轨迹播放
    # 接管, 避免"先写最终解再拉回起点"的目标跳变)。夹爪照写。
    use_cart = hasattr(robot, "cart_traj")
    if raw_grip is not None:
        robot.tc[IDX_GRIP_R] = raw_grip
        robot.tc[IDX_GRIP_L] = raw_grip
    if not use_cart:
        robot.tc[IDX_RIGHT_ARM:IDX_RIGHT_ARM + 6] = sol_r
        robot.tc[IDX_LEFT_ARM:IDX_LEFT_ARM + 6] = sol_l
    if use_cart:
        # 笛卡尔轨迹 (双臂同步, 共用时长)
        target_r = robot.arms.to_base(pos + np.array(off_r), robot.base_xy, yaw)
        target_l = robot.arms.to_base(pos + np.array(off_l), robot.base_xy, yaw)
        _setup_cart(robot, {
            "r": {"pos": target_r, "rot": rot_r, "sol": sol_r},
            "l": {"pos": target_l, "rot": rot_l, "sol": sol_l},
        })
    _log(f"[move_dualarm] both ok off_r={[round(x, 3) for x in off_r]} "
         f"off_l={[round(x, 3) for x in off_l]} grip={raw_grip}")
    _tlog(f"ik ok q5_r={sol_r[4]:+.2f} q5_l={sol_l[4]:+.2f} (both)")
    return True


def hoist(robot, target=None, offset_z: float = 0.0,
          head_pitch: Optional[float] = None):
    """升降滑台到目标高度 (world_z = target_z + offset_z)。

    head_pitch None → 自动: 与采集脚本一致, pitch 是目标 slide 的绝对
    函数 ``-0.4 + 0.15*clip((0.12 - target_slide)/0.5)`` (正=上升);
    显式传值 → 固定该角度。
    """
    SLIDE_RANGE = (-0.04, 0.87)
    SLIDE_REF = 0.12                       # 训练基准 slide (采集脚本硬编码)
    Z0 = 1.322                       # slide = z0 - world_z
    HEAD_PITCH_RANGE = (-1.18, 0.16)

    cur_slide = float(robot.tc[IDX_SLIDE])
    if target is None:
        target_slide = cur_slide - offset_z          # 相对升降: 正 offset_z = 上升
    else:
        pos = body_pos(robot, target)
        world_z = float(pos[2]) + offset_z
        target_slide = Z0 - world_z
    target_slide = float(np.clip(target_slide, *SLIDE_RANGE))

    if head_pitch is None:
        # 对齐训练: pitch 是目标 slide 的绝对函数 (基准 0.12), 与当前
        # slide 无关 — 连续多次 hoist 时仍与采集数据一致
        delta_height = SLIDE_REF - target_slide       # 正=上升
        head_pitch = -0.4 + 0.15 * float(np.clip(delta_height / 0.5, -1.0, 1.0))
    head_pitch = float(np.clip(head_pitch, *HEAD_PITCH_RANGE))

    held = getattr(robot, "held_center", None)
    robot.arms.move_slide(target_slide, None, None, held)
    robot.tc[IDX_HEAD_PITCH] = head_pitch
    _enable_hold(robot)   # 滑台升降的反作用力会推底盘
    _log(f"[hoist] target={target} offset_z={offset_z:.3f} "
         f"slide={cur_slide:.3f}->{target_slide:.3f} pitch={head_pitch:.3f}")
    _tlog(f"slide {cur_slide:.2f}->{target_slide:.2f} pitch={head_pitch:.2f}")


def lower(robot):
    """降低头部和滑台到默认抓取高度 (slide=0.12, pitch=-0.4)。"""
    SLIDE_LOW = 0.12
    HEAD_PITCH_DOWN = -0.4
    robot.tc[IDX_SLIDE] = SLIDE_LOW
    robot.tc[IDX_HEAD_PITCH] = HEAD_PITCH_DOWN
    _enable_hold(robot)
    _log(f"[lower] slide={SLIDE_LOW} pitch={HEAD_PITCH_DOWN}")
    _tlog(f"slide {SLIDE_LOW} pitch={HEAD_PITCH_DOWN}")


def raise_head_slide(robot):
    """升高头部和滑台到顶部平视 (slide=0.0, pitch=0.0)。"""
    SLIDE_HIGH = 0.0
    HEAD_PITCH_LEVEL = 0.0
    robot.tc[IDX_SLIDE] = SLIDE_HIGH
    robot.tc[IDX_HEAD_PITCH] = HEAD_PITCH_LEVEL
    _enable_hold(robot)
    _log(f"[raise] slide={SLIDE_HIGH} pitch={HEAD_PITCH_LEVEL}")
    _tlog(f"slide {SLIDE_HIGH} pitch={HEAD_PITCH_LEVEL}")


def arm_reset(robot):
    """复位机械臂到初始零位 (双臂关节 + 夹爪)。

    直接写 tc 目标, 由发布器插值平滑过渡; 进行中的笛卡尔轨迹先终止
    (置 done 停 publisher, 清引用防旧解写回)。
    """
    cart = getattr(robot, "cart_traj", None)
    if cart is not None:
        cart["done"] = True
        robot.cart_traj = None
    robot.tc[IDX_LEFT_ARM:IDX_LEFT_ARM + 6] = 0.0
    robot.tc[IDX_RIGHT_ARM:IDX_RIGHT_ARM + 6] = 0.0
    robot.tc[IDX_GRIP_L] = 0.0
    robot.tc[IDX_GRIP_R] = 0.0
    _enable_hold(robot)
    _log("[arm_reset] 双臂复位零位 (q=0, grip=0)")
    _tlog("arm reset")


def _enable_hold(robot):
    """启用底盘位置保持 (目标=当前位置), 用于抱取/升降抗反作用力。"""
    if getattr(robot, "hold_base_position", False):
        return
    if robot.base_xy is None:
        return
    robot.base_hold_target = np.asarray(robot.base_xy, float).copy()
    robot.hold_base_position = True
    _log(f"[hold] enabled, target=({robot.base_hold_target[0]:.3f},"
         f"{robot.base_hold_target[1]:.3f})")
    _tlog(f"hold ({robot.base_hold_target[0]:.2f},{robot.base_hold_target[1]:.2f})")


# ═══════════════════════════════════════════════════════════════════════════════
# ── 底盘 ──────────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def _target_xy(robot, target, offset):
    """目标世界 (x, y): target 位置 + offset (或 offset 即世界坐标)。"""
    if target is None:
        return float(offset[0]), float(offset[1])
    pos = body_pos(robot, target)
    return float(pos[0]) + float(offset[0]), float(pos[1]) + float(offset[1])


def rotate(robot, target=None, offset=(0.0, 0.0), speed: float = 15.0):
    """原地旋转使底盘面向目标点 (target + offset); target=None 时 offset 即世界方向。

    复用 move_forward 同款机制 (NavController.drive_to 纯旋转分支):
    nav_target = (当前位置, desired_yaw) → 距离=0 → 只纠 yaw。
    到位后 step_action 自动清空 nav_target 并锁定 yaw, 不残留目标。
    """
    robot.hold_base_position = False     # 导航时关闭位置保持
    tx, ty = _target_xy(robot, target, offset)
    dx = tx - robot.base_xy[0]
    dy = ty - robot.base_xy[1]
    desired_yaw = float(math.atan2(dy, dx))
    robot.nav_target = (float(robot.base_xy[0]), float(robot.base_xy[1]),
                        desired_yaw)
    robot.nav_done = False
    # rotate 仍需到位段 yaw 精调 (完成判定 <0.005), 保持小死区
    robot.nav_correct_yaw = True
    robot._lock_tol = 0.005
    _log(f"[rotate] target=({tx:.3f},{ty:.3f}) yaw={desired_yaw:.3f}")
    _tlog(f"rotate yaw={desired_yaw:.2f}")


def move_forward(robot, target=None, offset=(0.0, 0.0),
                 speed: float = 5.0, yaw: Optional[float] = None):
    """闭环导航到目标点 (target + offset); target=None 时 offset 即世界坐标。

    yaw=None → 前进指向目标点方向; 指定 yaw → 前进预修正朝该朝向。
    到位段不做 yaw 修正 (nav_correct_yaw=False): 位置到位即判完成,
    到位后锁当前朝向, 朝向由后续 rotate/move_arm 接管。过冲完成时
    锁目标朝向 (避免刹停在转身中间态)。
    """
    robot.hold_base_position = False     # 导航时关闭位置保持
    tx, ty = _target_xy(robot, target, offset)
    if yaw is None:
        yaw = float(math.atan2(ty - robot.base_xy[1], tx - robot.base_xy[0]))
    robot.nav_target = (tx, ty, float(yaw))
    robot.nav_pos_tol = getattr(robot, "nav_pos_tol", 0.06)
    robot.nav_done = False
    # 到位段不做 yaw 修正 (drive_to correct_yaw=False → 到位即停);
    # 锁当前朝向 (非目标 yaw), idle 不持续偏转修复
    robot.nav_correct_yaw = False
    robot._lock_tol = 0.03
    _log(f"[nav] target=({tx:.3f},{ty:.3f}) yaw={float(yaw):.3f} speed={speed}")
    _tlog(f"nav ({tx:.2f},{ty:.2f}) yaw={float(yaw):.2f}")


def reverse(robot, yaw: Optional[float] = None, dist: float = 0.3):
    """真倒车: 保持当前朝向直线后退 dist 米 (里程计闭环)。

    倒车请求存入 ``robot.reverse_req``, 由 step_action 分发到
    NavController.drive_reverse 每帧闭环 (直退 + 朝向纠偏, 走满即停)。
    不经 drive_to 正向导航: 目标在正后方时会先转 180° 再前进,
    货架旁转身有碰撞风险。yaw 缺省 = 当前朝向 (直退不转向)。
    """
    if yaw is None:
        yaw = float(robot.base_yaw)
    robot.hold_base_position = False     # 导航时关闭位置保持
    robot.reverse_req = {
        "start": np.asarray(robot.base_xy, float).copy(),
        "dist": float(dist),
        "yaw": float(yaw),
    }
    robot.nav_done = False
    # 同 move_forward: 到位即达标
    robot._lock_tol = 0.03
    _log(f"[reverse] dist={dist:.2f}"
         f" start=({robot.reverse_req['start'][0]:.3f},"
         f"{robot.reverse_req['start'][1]:.3f}) yaw={yaw:.3f}")


# ═══════════════════════════════════════════════════════════════════════════════
# ── 每帧管线 / 完成判定 ──────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def step_action(robot) -> bool:
    """主循环每帧调用: 底盘闭环分发 + 加速度斜坡 + 平滑发布。

    分发顺序: reverse → nav.drive_reverse; nav_target → nav.drive_to
    (rotate/move_forward 共用); 空闲 → _lock_yaw 纠偏 + _apply_hold。
    导航到位后立即清空目标并锁定 yaw (抗反作用力漂移)。
    返回 nav_done (底盘是否已到位)。
    """
    omega = getattr(robot, "base_omega", 0.0)   # PD 阻尼反馈 (测试桩缺省 0)
    rev = getattr(robot, "reverse_req", None)
    if rev is not None:
        # 新倒车请求 (目标变化) → 重置迟滞/滤波状态, 防跨步骤串扰
        if getattr(robot, "_last_nav_key", None) != ("rev", id(rev)):
            robot.nav.reset_heading_state()
        robot._last_nav_key = ("rev", id(rev))
        _, _, robot.nav_done = robot.nav.drive_reverse(
            rev["start"], rev["dist"], rev["yaw"],
            robot.base_xy, robot.base_yaw, omega)
        if robot.nav_done:
            robot.reverse_req = None
            robot._lock_yaw = float(rev["yaw"])
            _log(f"[reverse done] ye="
                 f"{_wrap(robot._lock_yaw - robot.base_yaw):.3f}"
                 f" omega={omega:.2f} tol={robot._lock_tol}")
    elif robot.nav_target is not None:
        # 新导航目标 (rotate/move_forward 切换) → 重置迟滞/滤波状态
        if getattr(robot, "_last_nav_key", None) != ("nav", robot.nav_target):
            robot.nav.reset_heading_state()
        robot._last_nav_key = ("nav", robot.nav_target)
        correct_yaw = getattr(robot, "nav_correct_yaw", True)
        _, _, robot.nav_done = robot.nav.drive_to(
            robot.nav_target, robot.base_xy, robot.base_yaw,
            getattr(robot, "nav_pos_tol", 0.06), omega,
            correct_yaw=correct_yaw)
        if robot.nav_done:
            # rotate: 锁目标 yaw (精调到位后保持); move_forward: 锁当前
            # 朝向, 但过冲完成时锁目标朝向 (面向目标, 避免刹停在转身中间态)
            overshot = getattr(robot.nav, "_overshot", False)
            robot._lock_yaw = float(robot.nav_target[2]) \
                if (correct_yaw or overshot) else float(robot.base_yaw)
            robot.nav_target = None
            _log(f"[nav done] ye="
                 f"{_wrap(robot._lock_yaw - robot.base_yaw):.3f}"
                 f" omega={omega:.2f} tol={robot._lock_tol}")
    else:
        # 无任务: 锁定朝向则纠 yaw, 否则零速
        lin, ang = 0.0, 0.0
        lock = getattr(robot, "_lock_yaw", None)
        if lock is not None:
            lock_tol = getattr(robot, "_lock_tol", 0.005)
            ye = _wrap(lock - robot.base_yaw)
            # 死区: odom yaw 噪声 ~±0.003 rad; omega 死区对齐 OMEGA_TOL
            # (旋转刚停 omega 仍 ~0.1-0.3, 需等衰减避免停止后微摆)
            if abs(ye) < lock_tol:
                ye = 0.0
            ang = float(np.clip(1.6 * SPEED * ye - KD_YAW * math.sqrt(SPEED) * omega,
                                -robot.nav.max_ang, robot.nav.max_ang))
            if abs(ye) < lock_tol and abs(omega) < 0.15:
                ang = 0.0
        hold = getattr(robot, "hold_base_position", False)
        if hold:
            h_lin, h_ang = _apply_hold(robot)
            lin += h_lin
            ang += h_ang
        robot.nav.set_target(float(np.clip(lin, -robot.nav.max_lin, robot.nav.max_lin)),
                             float(np.clip(ang, -robot.nav.max_ang, robot.nav.max_ang)))
        robot.nav_done = True

    robot.tc[0], robot.tc[1] = robot.nav.ramp()
    # 高频发布: 主循环 24 Hz 只更新目标, ActionPublisher 内部 100 Hz
    # 线程插值发布 (避免 kp=1000 PD 饱和冲击振荡)
    robot.pub.set_target(robot.tc)
    return robot.nav_done


def _apply_hold(robot) -> tuple:
    """底盘位置保持: 高增益 PD 把底盘钉在 base_hold_target。

    机械臂抱取/滑台升降时反作用力推底盘漂移, 用轮速闭环抵消。
    差速底盘无法横向平移, 横向误差只能转为角速度微调。
    返回 (lin, ang) 增量, 由 step_action 与 yaw 纠偏合并。
    """
    tgt = getattr(robot, "base_hold_target", None)
    if tgt is None:
        return 0.0, 0.0
    cur = np.asarray(robot.base_xy, float)
    yaw = float(robot.base_yaw)
    pos_err = np.asarray(tgt, float) - cur
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    fwd_err = pos_err[0] * cos_y + pos_err[1] * sin_y    # 前向误差 (正=需前进)
    lat_err = -pos_err[0] * sin_y + pos_err[1] * cos_y   # 横向误差 (正=需左移)
    # 死区: odom 噪声量级 (~mm), 避免 PD 追逐噪声微转
    DEADBAND = 0.003     # 3 mm
    if abs(fwd_err) < DEADBAND:
        fwd_err = 0.0
    if abs(lat_err) < DEADBAND:
        lat_err = 0.0
    vel = getattr(robot, "base_vel", None)
    fwd_vel_v = 0.0
    if vel is not None:
        fwd_vel_v = float(vel[0] * cos_y + vel[1] * sin_y)
        if abs(fwd_vel_v) < 0.005:        # 5 mm/s 以下视为静止
            fwd_vel_v = 0.0
    # Kp_fwd=300, Kd_fwd=50, Kp_lat=50
    Kp_fwd, Kd_fwd, Kp_lat = 300.0, 50.0, 50.0
    fwd_torque = Kp_fwd * fwd_err - Kd_fwd * fwd_vel_v
    lat_torque = Kp_lat * lat_err
    # 扭矩 → 轮速映射
    lin = float(np.clip(fwd_torque * 0.001, -0.45, 0.45))
    ang = float(np.clip(lat_torque * 0.001, -0.8, 0.8))
    return lin, ang


# ═══════════════════════════════════════════════════════════════════════════════
# ── 感知 ──────────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def perceive(robot, target_name: str, color: str = ""):
    """YOLO 锁定目标盒子, 结果缓存到 robot._targets[target_name]。

    纯感知原语 — 不执行任何机器人动作。每帧调用直到锁定成功;
    重复 perceive 会重新锁定并覆盖旧坐标 (刷新失败时沿用旧缓存,
    不阻塞推进)。color 为空时从 target_name 自动推导 (box_pink → pink)。
    """
    targets = getattr(robot, "_targets", None)
    if targets is None:
        targets = {}
        robot._targets = targets
    cached = targets.get(target_name)

    if not color:
        color = _pf.BODY_COLOR.get(str(target_name), "")   # box_pink → pink
    robot._perceive_color = color          # _on_detection 据此过滤摄入

    # 尝试锁定 (抓取高度/z 偏移由 move_arm raw_off / hoist offset_z 控制)
    if robot.percep.lock(0.85, "front", 0.05, robot.base_xy):
        bw = robot.percep.box_world.copy()
        targets[target_name] = bw          # 重复 perceive → 覆盖旧坐标
        if cached is None:
            _log(f"[perceive] locked '{target_name}' -> {np.round(bw, 3)}")
            _tlog(f"locked {target_name} ({bw[0]:.2f},{bw[1]:.2f},{bw[2]:.2f})")
        elif np.max(np.abs(np.asarray(cached, dtype=float) - bw)) > 0.01:
            _log(f"[perceive] refresh '{target_name}' -> {np.round(bw, 3)}"
                 f" (was {np.round(cached, 3)})")
        return True
    # 锁定失败 (检测样本不足): 已有缓存则沿用旧值, 不阻塞步骤推进
    return cached is not None


def perceive_reset(robot):
    """perceive 步骤进入时重置感知状态 (检测缓冲)。

    任务间机器人已移动, 旧检测样本过期 → 清空缓冲让新步骤锁定新鲜样本。
    """
    robot._perceive_color = ""
    percep = getattr(robot, "percep", None)
    if percep is not None and hasattr(percep, "reset"):
        percep.reset()


def detect_tick(robot, high_rate: bool = False, period: Optional[float] = None):
    """每帧驱动 YOLO 检测触发 (话题 /material/detect_trigger)。

    high_rate=True (perceive 步骤) 每帧发布 "perceive"; 否则按 period
    (缺省 WARM_TRIGGER_PERIOD) 节流发布 "warm"。smolvla 步骤 0.25s 节流
    (避免与推理子进程抢 GPU)。无 detect_trig_pub 时跳过。
    """
    pub = getattr(robot, "detect_trig_pub", None)
    if pub is None:
        return
    now = _time.monotonic()
    interval = period if period is not None else WARM_TRIGGER_PERIOD
    if high_rate:
        _publish_trigger(pub, "perceive")
        robot._last_detect_trig = now
    elif now - getattr(robot, "_last_detect_trig", 0.0) >= interval:
        _publish_trigger(pub, "warm")
        robot._last_detect_trig = now


def _publish_trigger(pub, data: str):
    """发布触发消息 (测试桩纯 str publish 时直接透传)。"""
    try:
        from std_msgs.msg import String
        pub.publish(String(data=data))
    except ImportError:
        pub.publish(data)


def actions_done(robot) -> bool:
    """完成判定: 轨迹完成 + 机械臂/滑台/头部收敛 + 底盘到位。"""
    cart = getattr(robot, "cart_traj", None)
    if cart is not None and not cart.get("done", True):
        return False
    return bool(robot.nav_done and robot.pub.arms_done(robot.tc, robot))


# ═══════════════════════════════════════════════════════════════════════════════
# ── 导出 ──────────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

__all__ = [
    "move_arm",
    "move_dualarm",
    "hoist",
    "lower",
    "raise_head_slide",
    "rotate",
    "move_forward",
    "reverse",
    "perceive",
    "perceive_reset",
    "detect_tick",
    "step_action",
    "actions_done",
]
