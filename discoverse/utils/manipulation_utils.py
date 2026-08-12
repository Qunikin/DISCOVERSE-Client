"""MMK2 机械臂操作工具层

── utils ──
move_arm(node, body, offset, gripper, rot_euler, side='r')   # 机械臂移动到 body 上方
move_arm_aligned(node, body, offset, gripper, side='r')      # 同上，姿态自动对齐物体
move_dualarm(node, body, offset, gripper, rot_euler)        # 双臂镜像操作 (套用 move_arm)
lower(node)                                                   # 降低头部和滑台
raise_head_slide(node)                                        # 抬头升滑台
hoist(node, body=None, z_offset=0.0)                          # 升降滑台
rotate(node, body=None, offset=(0,-0.3), speed=15.0)          # 原地旋转底盘
move_forward(node, body=None, offset=(0,-0.3), speed=5.0)     # 闭环导航前进
step_action(action, node, obs, move_speed)                    # 每帧动作管线
"""

import numpy as np
from scipy.spatial.transform import Rotation

from discoverse.utils import get_body_tmat, step_func
from discoverse.task_base import MMK2TaskBase


# ═══════════════════════════════════════════════════════════════════════════════
# ── 调试开关 ──────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

import os as _os
import time as _time
_DEBUG = _os.environ.get("DISC_DEBUG", "0") == "1"

# ── 统一日志文件 (所有 _log 消息同时写入此文件) ──
_log_fp = None

def _log(*args, **kwargs):
    if not _DEBUG:
        return
    msg = "[Manip] " + " ".join(str(a) for a in args)
    print(msg)
    global _log_fp
    if _log_fp is not None:
        try:
            _log_fp.write(msg + "\n")
            _log_fp.flush()
        except Exception:
            pass


def setup_log_file(log_dir: str):
    """设置统一日志输出文件 (所有 _log 消息将同时写入此文件)。

    在 debug 模式下调用一次即可，例如:
        MaNip.setup_log_file("../tmp")
    日志文件命名: manip_log_YYYYMMDD_HHMMSS.txt
    """
    global _log_fp
    if _log_fp is not None:
        try:
            _log_fp.close()
        except Exception:
            pass
        _log_fp = None
    if not _DEBUG:
        return
    _os.makedirs(log_dir, exist_ok=True)
    ts = _time.strftime("%Y%m%d_%H%M%S")
    fname = _os.path.join(log_dir, f"manip_log_{ts}.txt")
    try:
        _log_fp = open(fname, "w")
        print(f"[Manip] log file: {fname}")
        _log_fp.write(f"# Manipulation Utils Debug Log\n# Started: {ts}\n\n")
        _log_fp.flush()
    except Exception as e:
        print(f"[Manip] WARN: cannot open log file '{fname}': {e}")
        _log_fp = None


def _close_log_file():
    """关闭统一日志文件。"""
    global _log_fp
    if _log_fp is not None:
        try:
            _log_fp.close()
        except Exception:
            pass
        _log_fp = None


# ═══════════════════════════════════════════════════════════════════════════════
# ── 内部辅助 ──────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def _resolve_arm_target(node: MMK2TaskBase, target_posi, side: str,
                        rot_euler: list, gripper: float,
                        arm_action=None):
    """内部：设置单臂 IK 目标和夹爪开度。

    arm_action: "pick"/"carry"/"look" 或直接传 3×3 旋转矩阵。
    None 时默认使用 node.arm_action (向后兼容)。
    """
    action = arm_action if arm_action is not None else node.arm_action
    a_rot = Rotation.from_euler('zyx', rot_euler).as_matrix()
    if side == "l":
        node.lft_arm_target_pose[:] = node.get_tmat_wrt_mmk2base(target_posi)
        node.setArmEndTarget(
            node.lft_arm_target_pose, action, "l",
            node.sensor_lft_arm_qpos, a_rot,
        )
        node.tctr_lft_gripper[:] = gripper
    else:
        node.rgt_arm_target_pose[:] = node.get_tmat_wrt_mmk2base(target_posi)
        node.setArmEndTarget(
            node.rgt_arm_target_pose, action, "r",
            node.sensor_rgt_arm_qpos, a_rot,
        )
        node.tctr_rgt_gripper[:] = gripper


def _smooth_joints(action: np.ndarray, node: MMK2TaskBase, move_speed: float):
    """逐关节平滑插值 (跳过 index 0,1 底盘轮)。

    支持逐关节速度修饰器 (_joint_speed_mod)，由 lower() 等函数设置。
    """
    speed_mod = getattr(node, '_joint_speed_mod', None) or {}
    for i in range(2, node.njctrl):
        step = move_speed * node.joint_move_ratio[i] * node.delta_t
        step *= speed_mod.get(i, 1.0)
        action[i] = step_func(action[i], node.target_control[i], step)


def _mirror_lateral(node: MMK2TaskBase, offset):
    """基于机器人朝向，返回侧向取反的 (x,y,z) offset。

    前进分量不变，侧向分量取反。用于双臂镜像合拢。
    """
    q = np.array(node.sensor_base_orientation)[[1, 2, 3, 0]]
    yaw = Rotation.from_quat(q).as_euler("xyz")[2]
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    fwd = offset[0] * c + offset[1] * s
    lat = -offset[0] * s + offset[1] * c
    return [fwd * c - (-lat) * s, fwd * s + (-lat) * c, offset[2]]


def _mirror_rot_wrt_robot(node: MMK2TaskBase, rot_euler):
    """基于机器人朝向，返回矢状面(Y)镜像的 zyx Euler 角。

    世界系 Euler → 机器人局部旋转矩阵 → 局部 Y 取反 → 世界系 Euler。
    用于双臂镜像姿态。
    """
    q = np.array(node.sensor_base_orientation)[[1, 2, 3, 0]]
    yaw = Rotation.from_quat(q).as_euler("xyz")[2]
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    R_robot_to_world = np.array([
        [c, -s, 0],
        [s,  c, 0],
        [0,  0, 1],
    ])
    R_world = Rotation.from_euler('zyx', rot_euler).as_matrix()
    R_local = R_robot_to_world.T @ R_world
    M = np.diag([1.0, -1.0, 1.0])
    R_local_mirrored = M @ R_local @ M
    R_world_mirrored = R_robot_to_world @ R_local_mirrored
    return list(Rotation.from_matrix(R_world_mirrored).as_euler('zyx', degrees=False))


def _apply_hoist(action: np.ndarray, node: MMK2TaskBase):
    """hoist 渐进升降：每帧将 tctr_slide 推进 15mm 至 _hoist_target。"""
    _hoist_tgt = getattr(node, '_hoist_target', None)
    if _hoist_tgt is None:
        return
    cur = float(node.sensor_slide_qpos[0])
    step_slow = 0.015
    next_slide = step_func(cur, _hoist_tgt, step_slow)
    node.tctr_slide[0] = next_slide
    action[2] = next_slide
    if abs(next_slide - _hoist_tgt) < 1e-4:
        node._hoist_target = None


def _apply_nav(action: np.ndarray, node: MMK2TaskBase, obs: dict):
    """闭环导航：P-控制器驱动底盘到 nav_target，到位后刹停。"""
    cur = np.array(obs["base_position"][:2])
    err = node.nav_target - cur
    dist = float(np.linalg.norm(err))

    if dist < 0.08:
        # 到位 — 刹车，保持 disable_yaw_stabilization=True，用速度阻尼主动刹停
        # 不启用 hold，避免 lat_torque 叠加到 action[1] 导致左偏漂移
        action[0] = 0.0
        action[1] = 0.0
        _nav_dest = node.nav_target.copy()
        node.nav_target = None
        # disable_yaw_stabilization 保持 True → elif 分支 → _nav_braking 子分支施加主动速度阻尼
        # hold_base_position 保持 False → 不产生横向修正扭矩
        cur_quat_arr = np.array(obs["base_orientation"])[[1, 2, 3, 0]]
        node.target_base_yaw = Rotation.from_quat(cur_quat_arr).as_euler("xyz")[2]
        # 锁定当前朝向和行进方向，供刹停阶段速度阻尼使用
        node._nav_braking = True
        node._nav_brake_yaw = node.target_base_yaw
        # 稳定延迟: 1.0s (checkActionDone 依赖 delay_cnt)
        node.delay_cnt = int(1.0 / node.delta_t)
        _log(f"[nav] arrived at ({_nav_dest[0]:.3f},{_nav_dest[1]:.3f})  "
             f"braking, lock_yaw={node.target_base_yaw:.3f}, stable_delay={node.delay_cnt}")
    else:
        # 巡航 → 线性减速 → 线性+下限 (防卡死)
        err_dir = err / (dist + 1e-8)
        node.target_base_yaw = float(np.arctan2(err_dir[1], err_dir[0]))
        base_creep = 0.3                           # 最小前进扭矩 (防卡死)
        if dist > 0.3:                             # 巡航
            fwd = node.nav_speed
        elif dist > 0.15:                          # 线性减速
            fwd = base_creep + (node.nav_speed - base_creep) * (dist - 0.15) / 0.15
        else:                                      # dist≤0.15: 线性降至 base_creep
            fwd = max(base_creep * dist / 0.15, base_creep * 0.5)
        action[0] = float(fwd)
        action[1] = float(fwd)
        if dist < 0.3 and int(node.delay_cnt) % 30 == 0:
            base_vel = node.sensor_base_linear_vel
            cos_y = float(np.cos(node.target_base_yaw))
            sin_y = float(np.sin(node.target_base_yaw))
            fwd_vel = base_vel[0] * cos_y + base_vel[1] * sin_y
            _log(f"[nav] dist={dist:.3f} fwd={fwd:.3f} speed={fwd_vel:.3f}")


def _apply_rotate(action: np.ndarray, node: MMK2TaskBase, obs: dict):
    """闭环原地旋转：方向锁定的多阶段制动曲线 + 到位延迟刹停。

    阶段:
      0. kick (3帧)  — 满扭矩克服静摩擦
      1. cruise       — 匀速旋转
      2. decel        — 线性减速
      3. brake        — 低速刹车 + 角速度阻尼
      4. holdoff      — 到位后延迟刹停 (角速度阻尼 + 偏航稳定接管)
    """
    cur_quat = np.array(obs["base_orientation"])[[1, 2, 3, 0]]
    cur_yaw = Rotation.from_quat(cur_quat).as_euler("xyz")[2]
    ang_dist = (node.rotate_target_yaw - cur_yaw + np.pi) % (2 * np.pi) - np.pi
    gyro_z = float(node.sensor_base_gyro[2])  # 世界系 Z 轴角速度 (rad/s)
    ang_deg = float(np.degrees(ang_dist))

    # 首帧: 强制清除 hold 残留 (清零 action + 禁 hold)
    _rot_dbg = getattr(node, '_rot_dbg_cnt', 0)
    node._rot_dbg_cnt = _rot_dbg + 1
    if _rot_dbg == 0:
        action[0] = 0.0
        action[1] = 0.0
        node.hold_base_position = False

    # ── debug 日志 ──
    if _rot_dbg < 3 or int(node.delay_cnt) % 90 == 0:
        _log(f"[rotate] #{_rot_dbg} yaw={cur_yaw:.3f} tgt={node.rotate_target_yaw:.3f} "
             f"ang={ang_dist:.3f}({abs(ang_deg):.1f}°) gyro_z={gyro_z:.3f} "
             f"need={'CW' if ang_dist<0 else 'CCW'}")

    # ── 超时 ──
    if node.delay_cnt <= 0:
        node.target_base_yaw = cur_yaw
        node.rotate_target_yaw = None
        node.disable_yaw_stabilization = False
        _log(f"[rotate] TIMEOUT, yaw={cur_yaw:.3f}")
        return

    # ── 阶段 4: holdoff — 到位后刹停 (延迟 + 角速度阻尼) ──
    if node.rotate_target_yaw is None:
        # 正在延迟刹停中: 清空 action, 让 yaw_stabilize 接管
        action[0] = 0.0
        action[1] = 0.0
        if int(node.delay_cnt) % 30 == 0:
            _log(f"[rotate] holdoff cnt={node.delay_cnt} yaw={cur_yaw:.3f} gyro_z={gyro_z:.3f}")
        return

    # ── 到位检测: 刹车曲线自然到位 → 完成旋转 ──
    # 不提前截断刹车曲线，让 ang_dist 和 gyro_z 同时收敛到阈值以下才判定完成
    if abs(ang_dist) < 0.06 and abs(gyro_z) < 0.04:
        action[0] = 0.0
        action[1] = 0.0
        node.target_base_yaw = node.rotate_target_yaw
        node.rotate_target_yaw = None
        node.disable_yaw_stabilization = False
        # 0.5s 稳定延迟, 给 yaw_stabilize + hold 时间接管
        node.delay_cnt = int(0.5 / node.delta_t)
        node.base_hold_target[:] = np.array(obs["base_position"][:2])
        node.hold_base_position = True
        node._hold_debug_cnt = 0
        _log(f"[rotate] done, yaw={cur_yaw:.3f} gyro_z={gyro_z:.3f} "
             f"stable_delay={node.delay_cnt}, hold pre-enabled")
        return

    # ── 阶段 0-3: 正常旋转控制 ──
    # 方向锁定 (处理 ±π 穿越)
    near_pi = abs(ang_dist) > np.pi * 0.8
    lock_dir = getattr(node, '_rotate_lock_dir', 0)
    if near_pi:
        if lock_dir == 0:
            node._rotate_lock_dir = -1 if ang_dist > 0 else 1
        direction = node._rotate_lock_dir
    else:
        node._rotate_lock_dir = 0
        direction = -1 if ang_dist > 0 else 1

    # 速度曲线: kick → cruise → decel → brake (速度连续过渡，无跳变)
    ang_abs = abs(ang_dist)
    if _rot_dbg < 3:                              # kick: 满扭矩 (3帧)
        spd = node.rotate_speed
    elif ang_abs > 1.0:                            # cruise: >57°
        spd = 8.0
    elif ang_abs > 0.2:                            # decel: 11.5°→57° (8→3 线性)
        spd = 3.0 + 5.0 * (ang_abs - 0.2) / 0.8
    else:                                          # brake: <11.5° (3→0.5 线性)
        spd = max(3.0 * (ang_abs - 0.06) / 0.14, 0.5)

    # 角速度阻尼 (防止转速过高导致超调)
    # gyro_z * direction 永远为负, abs(gyro_z) 取幅值乘 direction 确保阻尼始终减速:
    #   CCW(direction=-1): -spd + damp → 幅值减小
    #   CW (direction=+1): +spd - damp → 幅值减小
    Kd_gyro = 12.0
    gyro_damp = float(np.clip(Kd_gyro * abs(gyro_z) * direction, -4.0, 4.0))
    action[0] = spd * direction - gyro_damp
    action[1] = -action[0]


def _apply_braking(action: np.ndarray, node: MMK2TaskBase, obs: dict):
    """nav 到达后刹停阶段：主动速度阻尼 + 偏航稳定。"""
    base_vel = node.sensor_base_linear_vel
    brake_yaw = node._nav_brake_yaw
    cos_y = float(np.cos(brake_yaw))
    sin_y = float(np.sin(brake_yaw))
    # 行进方向速度 (正=仍在前进)
    fwd_vel = base_vel[0] * cos_y + base_vel[1] * sin_y
    # 横向速度 (正=左移)
    lat_vel = -base_vel[0] * sin_y + base_vel[1] * cos_y
    # 速度阻尼刹停 (同 else 分支公式)
    brake_fwd = float(np.clip(-80.0 * fwd_vel, -8.0, 8.0))
    brake_lat = float(np.clip(-80.0 * lat_vel, -5.0, 5.0))
    # 偏航稳定 (抑制滑行中的横向旋转)
    cur_yaw = Rotation.from_quat(
        np.array(obs["base_orientation"])[[1, 2, 3, 0]]
    ).as_euler("xyz")[2]
    yaw_err = cur_yaw - node.target_base_yaw
    yaw_err = (yaw_err + np.pi) % (2 * np.pi) - np.pi
    action[0] = brake_fwd
    action[1] = brake_fwd + brake_lat - 10.0 * yaw_err
    if int(node.delay_cnt) % 60 == 0:
        _log(f"[brake] fwd_vel={fwd_vel:.4f} lat_vel={lat_vel:.4f} "
             f"brake_fwd={brake_fwd:.2f} brake_lat={brake_lat:.2f} yaw_err={yaw_err:.3f}")


def _apply_manual_chassis(action: np.ndarray, node: MMK2TaskBase, move_speed: float):
    """手动底盘控制模式 (保留兼容)。"""
    step0 = max(abs(node.target_control[0] - action[0]) / 30.0,
                move_speed * node.delta_t)
    step1 = max(abs(node.target_control[1] - action[1]) / 30.0,
                move_speed * node.delta_t)
    action[0] = step_func(action[0], node.target_control[0], step0)
    action[1] = step_func(action[1], node.target_control[1], step1)


def _apply_yaw_stabilize(action: np.ndarray, node: MMK2TaskBase, obs: dict):
    """偏航稳定 + 速度阻尼 + 底盘位置保持 (hold)。"""
    cur_yaw = Rotation.from_quat(
        np.array(obs["base_orientation"])[[1, 2, 3, 0]]
    ).as_euler("xyz")[2]
    yaw_err = cur_yaw - node.target_base_yaw
    yaw_err = (yaw_err + np.pi) % (2 * np.pi) - np.pi
    action[1] = -10 * yaw_err

    # 速度阻尼 (始终生效，消除旋转/移动残余速度)
    base_vel = node.sensor_base_linear_vel
    cos_y, sin_y = float(np.cos(cur_yaw)), float(np.sin(cur_yaw))
    fwd_vel = base_vel[0] * cos_y + base_vel[1] * sin_y
    action[0] = float(np.clip(-80.0 * fwd_vel, -8.0, 8.0))  # 速度阻尼

    # ── 底盘位置保持 (头部/滑台运动时防止后退) ──
    if node.hold_base_position:
        pos_err = node.base_hold_target - np.array(obs["base_position"][:2])
        # 转换到机体坐标系: 前向 / 横向
        cos_y, sin_y = float(np.cos(cur_yaw)), float(np.sin(cur_yaw))
        fwd_err = pos_err[0] * cos_y + pos_err[1] * sin_y   # 前向误差 (正=需前进)
        lat_err = -pos_err[0] * sin_y + pos_err[1] * cos_y  # 横向误差 (正=需左移)

        # 速度阻尼: 机体前向速度 (m/s)
        base_vel_v = node.sensor_base_linear_vel  # [vx_world, vy_world, vz]
        fwd_vel_v = base_vel_v[0] * cos_y + base_vel_v[1] * sin_y  # 前向速度 (正=正在前进)
        lat_vel_v = -base_vel_v[0] * sin_y + base_vel_v[1] * cos_y  # 横向速度 (正=左移)

        # PD 控制: P-term 高增益对抗扰动, D-term 抑制振荡。
        # MOVE_SPEED=2 时机械臂快速运动反作用力大, 需要更强增益;
        # fwd 对称施加到两轮 (直线回位, 避免单轮修正引起转圈晃动),
        # lat 增加速度阻尼 (抑制横向振荡)。
        Kp_fwd = 600.0   # 5cm 误差 → 30 N·m (轮扭矩范围 ±35)
        Kd_fwd = 100.0   # 0.1 m/s 后退 → 额外 10 N·m 阻尼
        Kp_lat = 200.0   # 横向增益 (5cm → 10 N·m)
        Kd_lat = 100.0   # 横向阻尼 (0.1 m/s → 10 N·m)

        fwd_torque = Kp_fwd * fwd_err - Kd_fwd * fwd_vel_v
        lat_torque = Kp_lat * lat_err - Kd_lat * lat_vel_v

        fwd_clip = float(np.clip(fwd_torque, -25.0, 25.0))
        lat_clip = float(np.clip(lat_torque, -15.0, 15.0))
        action[0] = fwd_clip
        action[1] += fwd_clip + lat_clip

        # debug: 每 30 帧打印；首 5 帧每帧打印以便观察初始扰动
        cnt = getattr(node, '_hold_debug_cnt', 0)
        node._hold_debug_cnt = cnt + 1
        if cnt < 5 or cnt % 30 == 0:
            _log(f"[hold] #{cnt:03d} yaw={cur_yaw:.3f}(tgt={node.target_base_yaw:.3f}) "
                 f"pos_err=({pos_err[0]:.3f},{pos_err[1]:.3f}) "
                 f"fwd_err={fwd_err:.4f} fwd_vel={fwd_vel_v:.4f} "
                 f"fwd_torque={fwd_torque:.2f} lat_torque={lat_torque:.2f} "
                 f"act=({action[0]:.2f},{action[1]:.2f})")
    else:
        # 无 hold 时显式归零 action[0]，防止残留
        action[0] = 0.0


# ═══════════════════════════════════════════════════════════════════════════════
# ── 机械臂操作 ────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def move_arm(
    node: MMK2TaskBase,
    body: str,
    offset,
    gripper: float,
    rot_euler: list,
    side: str = "r",
):
    """控制机械臂移动到目标物体 (body) 上方，可指定末端姿态。"""
    tmat = get_body_tmat(node.mj_data, body)
    target_posi = tmat[:3, 3] + np.array(offset)
    _resolve_arm_target(node, target_posi, side, rot_euler, gripper)


def move_arm_aligned(
    node: MMK2TaskBase,
    body: str,
    offset,
    gripper: float,
    side: str = "r",
):
    """机械臂移动到 body 上方，末端姿态自动与物体对齐。"""
    tmat = get_body_tmat(node.mj_data, body)
    euler = Rotation.from_matrix(tmat[:3, :3]).as_euler('zyx', degrees=False)
    move_arm(node, body, offset, gripper, [0, -0.0551, euler[1]], side=side)


def move_dualarm(
    node: MMK2TaskBase,
    body: str,
    offset,
    gripper: float,
    rot_euler: list,
):
    """双臂镜像操作 — 套用 move_arm 逻辑。

    右臂以给定参数移动，左臂基于机器人朝向自动镜像 offset 和 rot_euler。

    Args:
        node:      MMK2 任务节点。
        body:      目标 MuJoCo body 名称。
        offset:    右臂相对 body 的 (x,y,z) 偏移。
        gripper:   夹爪开度 (0.0=闭合, 1.0=全开)，左右臂共用。
        rot_euler: 右臂末端 zyx Euler 角 (rad)。
    """
    try:
        move_arm(node, body, offset, gripper, rot_euler, side="r")
    except Exception as e:
        _log(f"[dualarm] IK FAIL (R) — offset=({offset[0]:.3f},{offset[1]:.3f},{offset[2]:.3f})"
             f" rot=({rot_euler[0]:.3f},{rot_euler[1]:.3f},{rot_euler[2]:.3f})"
             f" error={e}")
        raise

    left_offset = _mirror_lateral(node, offset)
    left_rot = _mirror_rot_wrt_robot(node, rot_euler)

    try:
        move_arm(node, body, left_offset, gripper, left_rot, side="l")
    except Exception as e:
        _log(f"[dualarm] IK FAIL (L) — offset=({left_offset[0]:.3f},{left_offset[1]:.3f},{left_offset[2]:.3f})"
             f" rot=({left_rot[0]:.3f},{left_rot[1]:.3f},{left_rot[2]:.3f})"
             f" error={e}")
        raise

    r_fp = node.rgt_arm_target_pose
    l_fp = node.lft_arm_target_pose
    _log(f"[dualarm] OK  offset=({offset[0]:.3f},{offset[1]:.3f},{offset[2]:.3f})"
         f" L_mirror=({left_offset[0]:.3f},{left_offset[1]:.3f},{left_offset[2]:.3f})"
         f" R_rot=({rot_euler[0]:.3f},{rot_euler[1]:.3f},{rot_euler[2]:.3f})"
         f" L_rot=({left_rot[0]:.3f},{left_rot[1]:.3f},{left_rot[2]:.3f})"
         f" R_fp=({r_fp[0]:.3f},{r_fp[1]:.3f},{r_fp[2]:.3f})"
         f" L_fp=({l_fp[0]:.3f},{l_fp[1]:.3f},{l_fp[2]:.3f})")


# ═══════════════════════════════════════════════════════════════════════════════
# ── 底盘预设 ──────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def lower(node: MMK2TaskBase):
    """降低 MMK2 头部和滑台到默认抓取高度。

    自动启用底盘位置保持，防止头部 ~0.8kg 组件在高处前倾时反作用力导致底盘后退。
    通过 _joint_speed_mod 降低头部和滑台运动速度（每帧生效，不受 joint_move_ratio 覆盖影响）。
    """
    node.tctr_head[1] = -0.4
    node.tctr_slide[0] = 0.12

    # 逐关节速度修饰器: {joint_index: factor}
    # 在 _smooth_joints 每帧生效，不受 stm.trigger() 中 joint_move_ratio 被重写的影响
    node._joint_speed_mod = {
        2: 0.25,   # slide
        3: 0.25,   # head_yaw
        4: 0.25,   # head_pitch
    }

    # 如果 rotate_to_face_body 已预启用 hold，则不再覆盖目标位置
    if not node.hold_base_position:
        node.base_hold_target[:] = node.sensor_base_position[:2]
        node.hold_base_position = True
        node._hold_debug_cnt = 0
        _log(f"[hold] enabled, target=({node.base_hold_target[0]:.3f},{node.base_hold_target[1]:.3f})"
             f" speed_mod={node._joint_speed_mod}")
    else:
        _log(f"[hold] already active (pre-enabled by rotate), speed_mod={node._joint_speed_mod}")


def hoist(
    node: MMK2TaskBase,
    body: str | None = None,
    z_offset: float = 0.0,
    head_pitch: float | None = None,
):
    """升降 MMK2 滑台到目标高度。

    在 stm.trigger() 中调用一次，设置滑台和头部目标位置。
    checkActionDone 等待 slide_done 后推进状态机。

    Args:
        node:       MMK2 任务节点。
        body:       目标 MuJoCo body 名称。None 时以当前臂端高度为基准。
        z_offset:   相对目标物体的 z 轴偏移 (m)，正=目标上方。
                    body=None 时即相对当前高度的偏移（正=上升）。
        head_pitch: 头部俯仰角 (rad)。None 时自动根据升降幅度计算，
                    指定时直接使用该值 (clamp 到 [-1.18, 0.16])。
    """
    cur_slide = float(node.sensor_slide_qpos[0])
    cur_arm_z = float(node.sensor_lftarm_ep[2])
    slide_range = node.mj_model.joint("slide_joint").range

    if body is None:
        # 相对当前高度升降 (slide 轴 0 0 -1: slide↑ → world_z↓)
        target_slide = cur_slide - z_offset
        _log(f"[hoist] body=None cur_slide={cur_slide:.3f} z_offset={z_offset:.3f} "
             f"target_slide={target_slide:.3f}")
    else:
        tmat = get_body_tmat(node.mj_data, body)
        body_z = float(tmat[2, 3])
        target_arm_z = body_z + z_offset
        delta_z = target_arm_z - cur_arm_z
        target_slide = cur_slide - delta_z
        _log(f"[hoist] body='{body}' body_z={body_z:.3f} z_offset={z_offset:.3f} "
             f"target_arm_z={target_arm_z:.3f} cur_arm_z={cur_arm_z:.3f} "
             f"delta_z={delta_z:.3f} cur_slide={cur_slide:.3f} target_slide={target_slide:.3f}")

    # 限幅到滑台行程
    target_slide = float(np.clip(target_slide, slide_range[0], slide_range[1]))
    node._hoist_target = target_slide       # step_action 渐进推进
    node.tctr_slide[0] = target_slide       # 同步 target_control，hoist 结束后不闪回

    # 调整头部俯仰
    if head_pitch is None:
        # 自动计算: 上升时抬头，下降时低头
        # head pitch range: -1.18 (俯视) ~ 0.16 (仰视), axis 0 0 -1
        delta_height = cur_slide - target_slide  # 正=上升
        head_pitch = -0.4 + 0.15 * float(np.clip(delta_height / 0.5, -1.0, 1.0))
    head_pitch = float(np.clip(head_pitch, -1.18, 0.16))
    node.tctr_head[1] = head_pitch

    # 启用底盘位置保持 (防止滑台升降时的反作用力导致底盘位移)
    if not node.hold_base_position:
        node.base_hold_target[:] = node.sensor_base_position[:2]
        node.hold_base_position = True
        node._hold_debug_cnt = 0
        _log(f"[hoist] hold enabled, target=({node.base_hold_target[0]:.3f},{node.base_hold_target[1]:.3f})")
    else:
        _log(f"[hoist] hold already active")

    _log(f"[hoist] done, target_slide={target_slide:.3f} head_pitch={head_pitch:.3f}")


def raise_head_slide(node: MMK2TaskBase):
    """升高 MMK2 头部和滑台到顶部平视位置。

    抬头到平视（head_pitch=0.0），滑台升到最高（slide=0.0）。
    通过 _joint_speed_mod 平滑运动，不受 joint_move_ratio 覆盖影响。
    自动启用底盘位置保持。
    """
    node.tctr_head[1] = 0.0
    node.tctr_slide[0] = 0.0

    node._joint_speed_mod = {
        2: 0.25,   # slide
        3: 0.25,   # head_yaw
        4: 0.25,   # head_pitch
    }

    if not node.hold_base_position:
        node.base_hold_target[:] = node.sensor_base_position[:2]
        node.hold_base_position = True
        node._hold_debug_cnt = 0
        _log(f"[raise] head_pitch=0.0 slide=0.0 hold enabled, "
             f"target=({node.base_hold_target[0]:.3f},{node.base_hold_target[1]:.3f}) "
             f"speed_mod={node._joint_speed_mod}")
    else:
        _log(f"[raise] head_pitch=0.0 slide=0.0 hold already active, "
             f"speed_mod={node._joint_speed_mod}")


# ═══════════════════════════════════════════════════════════════════════════════
# ── 底盘导航 ──────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def rotate(
    node: MMK2TaskBase,
    body: str | None = None,
    offset: tuple = (0, -0.3),
    speed: float = 15.0,
):
    """原地旋转 MMK2 底盘，使朝向指向 body 的 offset 点（世界坐标）。

    在 stm.trigger() 中调用一次，step_action 每帧闭环执行旋转。
    到位后自动清除标志，checkActionDone 正常推进。

    Args:
        node:   MMK2 任务节点。
        body:   目标 MuJoCo body 名称。None 时以世界原点 (0,0) 为基准，offset 即目标方向的世界坐标。
        offset: 目标点相对 body 的 (x, y) 偏移。body=None 时 offset 即目标方向向量的世界坐标。
        speed:  最大轮速, 默认 15.0。
    """
    # 清除残留
    node.rotate_target_yaw = None
    node.hold_base_position = False     # 避免之前 hold 残余干扰
    node._nav_braking = False           # 清除 nav 刹停标记

    if body is None:
        # body=None 时 offset 即世界方向向量，直接取角度
        desired_yaw = float(np.arctan2(offset[1], offset[0]))
        robot_pos = node.sensor_base_position[:2]       # 仅用于日志
        body_pos = np.array([0.0, 0.0])                 # 仅用于日志
        target_pt = np.array(offset)
    else:
        tmat = get_body_tmat(node.mj_data, body)
        body_pos = tmat[:2, 3]  # 世界坐标 x, y
        target_pt = body_pos + np.array(offset)
        robot_pos = node.sensor_base_position[:2]
        vec_to_target = target_pt - robot_pos
        desired_yaw = float(np.arctan2(vec_to_target[1], vec_to_target[0]))

    # 当前偏航角
    cur_quat = np.array(node.sensor_base_orientation)[[1, 2, 3, 0]]
    cur_yaw = Rotation.from_quat(cur_quat).as_euler("xyz")[2]
    ang_dist = (desired_yaw - cur_yaw + np.pi) % (2 * np.pi) - np.pi  # 最短角距离

    _log(f"[rotate] body='{body}' robot=({robot_pos[0]:.3f},{robot_pos[1]:.3f}) "
         f"target=({target_pt[0]:.3f},{target_pt[1]:.3f}) "
         f"desired_yaw={desired_yaw:.3f} cur_yaw={cur_yaw:.3f} ang_dist={ang_dist:.3f}"
         f" ({'CW' if ang_dist<0 else 'CCW'}/{abs(np.degrees(ang_dist)):.1f}°)")

    if abs(ang_dist) < 0.08:
        _log("[rotate] already facing, skip")
        node.target_base_yaw = desired_yaw
        node.disable_yaw_stabilization = False
        return

    node.rotate_target_yaw = desired_yaw
    node.rotate_speed = speed
    node._rotate_lock_dir = 0  # 0=未锁定, ±1=锁定方向
    node._rot_dbg_cnt = 0      # reset per-frame debug counter
    node.disable_yaw_stabilization = True
    # 安全超时 30s — 闭环控制器会在到位时提前终止
    node.delay_cnt = int(30.0 / node.delta_t)
    _log(f"[rotate] engaged, max_speed={speed}, delay_cnt={node.delay_cnt}")


def move_forward(
    node: MMK2TaskBase,
    body: str | None = None,
    offset: tuple = (0, -0.3),
    speed: float = 5.0,
):
    """闭环导航：底盘前进到 body + offset 世界坐标点。

    使用与 rotate() 相同的目标计算方法 (body=None 时 offset 即世界坐标)。
    step_action 中的 nav_target 分支以 P-控制器闭环驱动，方向锁定指向目标。
    到位后自动刹停，checkActionDone 正常推进。

    Args:
        node:   MMK2 任务节点。
        body:   目标 MuJoCo body 名称。None 时以 (0,0) 为基准。
        offset: 目标点相对 body 的 (x, y) 偏移（世界坐标）。
        speed:  最大前进轮速, 默认 5.0。
    """
    # 清除残留
    node.nav_target = None
    node._nav_braking = False          # 清除上次 nav 的刹停标记

    if body is None:
        body_pos = np.array([0.0, 0.0])
    else:
        tmat = get_body_tmat(node.mj_data, body)
        body_pos = tmat[:2, 3]
    target = body_pos + np.array(offset)

    cur = np.array(node.sensor_base_position[:2])
    err = target - cur
    dist = float(np.linalg.norm(err))

    _log(f"[nav] body='{body}' target=({target[0]:.3f},{target[1]:.3f}) "
         f"cur=({cur[0]:.3f},{cur[1]:.3f}) dist={dist:.3f}")

    if dist < 0.06:
        _log("[nav] already arrived, skip")
        node.target_base_yaw = float(np.arctan2(err[1], err[0]))
        return

    # 清除旧 hold，防止 nav 期间 hold 分支干扰
    node.hold_base_position = False

    # 方向锁定: 运动过程中 target_base_yaw 始终指向目标
    node.target_base_yaw = float(np.arctan2(err[1], err[0]))
    node.nav_target = target
    node.nav_speed = speed
    node.disable_yaw_stabilization = True
    # 安全超时 30s — P-控制器会在到位时提前终止
    node.delay_cnt = int(30.0 / node.delta_t)
    _log(f"[nav] engaged, target_yaw={node.target_base_yaw:.3f} max_speed={speed}")


# ═══════════════════════════════════════════════════════════════════════════════
# ── 动作管线 (每帧调用) ───────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def step_action(
    action: np.ndarray,
    node: MMK2TaskBase,
    obs: dict,
    move_speed: float,
) -> np.ndarray:
    """动作管线：平滑插值 + hoist + 底盘控制 (nav / rotate / braking / yaw-stabilize)。

    由任务主循环每帧调用，按优先级分发到各子控制器：
      1. _smooth_joints      — 逐关节平滑插值
      2. _apply_hoist        — 滑台渐进升降
      3. _apply_nav          — 闭环导航 (nav_target)
      4. _apply_rotate       — 闭环旋转 (rotate_target_yaw)
      5. _apply_braking      — nav 到达后刹停
      6. _apply_manual_chassis — 手动底盘 (保留兼容)
      7. _apply_yaw_stabilize — 偏航稳定 + 速度阻尼 + 位置保持
    """
    _smooth_joints(action, node, move_speed)
    _apply_hoist(action, node)

    # ── 底盘偏航 / 闭环导航 ──
    if node.nav_target is not None:
        _apply_nav(action, node, obs)
    elif getattr(node, 'rotate_target_yaw', None) is not None:
        _apply_rotate(action, node, obs)
    elif node.disable_yaw_stabilization:
        if getattr(node, '_nav_braking', False):
            _apply_braking(action, node, obs)
        else:
            _apply_manual_chassis(action, node, move_speed)
    else:
        _apply_yaw_stabilize(action, node, obs)

    return action


# ═══════════════════════════════════════════════════════════════════════════════
# ── 调试控制 ──────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def set_debug(enabled: bool):
    """外部控制调试日志开关；关闭时同时关闭日志文件。"""
    global _DEBUG
    _DEBUG = enabled
    if not enabled:
        _close_log_file()


# ═══════════════════════════════════════════════════════════════════════════════
# ── 导出 ──────────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

__all__ = [
    "move_dualarm",
    "hoist",
    "lower",
    "raise_head_slide",
    "move_arm",
    "move_arm_aligned",
    "move_forward",
    "rotate",
    "step_action",
    "set_debug",
    "setup_log_file",
]
