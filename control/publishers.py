"""publishers.py — 动作平滑插值发布 (加速度受限梯形速度)。

``ActionPublisher`` 把 19 维目标控制向量平滑插值后发布到各 controller 话题。
服务器 position actuator 为纯 P 控制 (kp=1000, 无 kv) + 欠阻尼关节,
命令速度阶跃会激发振荡; 本实现每关节命令速度受加速度限制
(梯形/三角速度曲线): 启动渐增、到位提前减速、目标跳变不产生阶跃。
"""
from __future__ import annotations

import math
import threading
import time

import numpy as np
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

from core.constants import (
    CTRL_DIM,
    IDX_GRIP_L,
    IDX_GRIP_R,
    IDX_HEAD_PITCH,
    IDX_HEAD_YAW,
    IDX_LEFT_ARM,
    IDX_RIGHT_ARM,
    IDX_SLIDE,
    SPEED,
)

#: 高频发布频率 (Hz): 对齐服务器物理步/控制周期 (timestep×decimation=10ms)
_PUB_RATE = 100.0

#: 关节速度上限 (rad/s) / 加速度上限 (rad/s²), 乘全局速度系数 SPEED。
#: 加速度给伺服衰减时间 (从 0 加速到 1.2 rad/s 需 0.2s, 冲击力减半)。
MAX_VEL = 1.2 * SPEED
ACCEL = 6.0 * SPEED
#: 滑台速度/加速度减速系数 (0.3×)
SLIDE_VEL = MAX_VEL * 0.3

#: 比例同步插值基准速度 (rad/s): 对齐参考实现 MOVE_SPEED=1.6 — smolvla
#: 采集 (collect_*.py) 与推理 (smolvla_infer.py) 脚本均用 1.6, 推理期执行
#: 速度必须与训练分布一致, 否则状态超前 → 相邻 chunk 目标矛盾 → 抖动拉回。
_RATIO_SPEED = 1.6


def _step_vel(current: float, target: float, vel: float,
              max_v: float, accel: float, dt: float) -> tuple[float, float]:
    """加速度受限单步: 返回 (新位置, 新速度)。

    梯形速度曲线: 先加速到 max_v, 剩余距离不足时提前减速 (三角段),
    到位时速度≈0 → 启动/到位均无速度阶跃 (欠阻尼伺服无冲击)。
    """
    err = target - current
    if abs(err) < 1e-6:
        return target, 0.0
    direction = 1.0 if err > 0 else -1.0
    # 期望速度: 按剩余距离减速 (v² = 2·a·dist 的三角/梯形结合)
    v_des = min(max_v, math.sqrt(2.0 * accel * abs(err)))
    # 速度向期望逼近, 限制加速度 (含符号反转限制)
    dv = np.clip(direction * v_des - vel, -accel * dt, accel * dt)
    vel += dv
    # 不越过目标
    step = vel * dt
    if abs(step) >= abs(err):
        return target, 0.0
    return current + step, vel


class ActionPublisher:
    """平滑插值 + 发布 /cmd_vel 和各关节 controller 命令。

    目标更新 (主循环 24 Hz) 与插值发布 (100 Hz 线程) 分离:
      - set_target(tc): 主循环调用, 仅更新目标 (锁内)
      - 内部线程: 每 10 ms 读目标 → 加速度受限插值一步 → 发布
    发布门控: 默认禁用 (收到指令前 / 任务完成后零发布), enable/disable
    控制发布权 — yaml 之外无任何机器人控制。
    夹爪/滑台/手臂各自独立速度 (夹爪不压缩手臂步长)。
    """

    def __init__(self, node: Node, dt: float = 1.0 / 24.0,
                 pub_rate: float = _PUB_RATE,
                 start_thread: bool = True) -> None:
        """
        start_thread=False 时仅同步 publish() 可用 (测试用)。
        """
        self.dt = dt
        self.pub_dt = 1.0 / pub_rate
        self.action = np.zeros(CTRL_DIM)   # 夹爪初始闭合 (0.0), 张开仅由 yaml raw_grip 驱动
        self._target = np.zeros(CTRL_DIM)     # 目标 (高频线程读取)
        self._vel = np.zeros(CTRL_DIM)        # 每关节命令速度 (加速度限制状态)
        self._vel_factor = 1.0                # 速度因子 (策略推理期限速用)
        self._traj = None                     # 活动关节轨迹 (cart_traj 引用)
        self._lock = threading.Lock()
        self._enabled = False                 # 发布门控 (见类 docstring)

        self._sp = node.create_publisher(
            Float64MultiArray, "/spine_forward_position_controller/commands", 5)
        self._hp = node.create_publisher(
            Float64MultiArray, "/head_forward_position_controller/commands", 5)
        self._lp = node.create_publisher(
            Float64MultiArray, "/left_arm_forward_position_controller/commands", 5)
        self._rp = node.create_publisher(
            Float64MultiArray, "/right_arm_forward_position_controller/commands", 5)
        self._cv = node.create_publisher(Twist, "/cmd_vel", 5)
        # 高频发布线程 (daemon, 进程退出自动终止)
        self._running = True
        self._thread = threading.Thread(target=self._pub_loop, daemon=True)
        if start_thread:
            self._thread.start()

    def stop(self) -> None:
        """停止高频发布线程 (退出清理: 须在 destroy_node/rclpy.shutdown 前调用,
        否则线程在 context 失效后 publish → RCLError 刷屏中断退出)。"""
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)

    # ── 发布门控 / 目标更新 ──────────────────────────────────────────

    def enable(self) -> None:
        """启用发布 (收到有效裁判指令后调用)。幂等。"""
        self._enabled = True

    def disable(self) -> None:
        """禁用发布 (全部任务完成后): 停止一切命令, 机器人保持当前姿态。幂等。"""
        self._enabled = False

    def set_target(self, tc: np.ndarray) -> None:
        """更新目标控制向量 (锁内拷贝, 高频线程下一帧生效)。"""
        with self._lock:
            self._target[:] = tc

    def set_traj(self, traj: dict) -> None:
        """设置活动关节轨迹 (move_arm 笛卡尔路点轨迹)。

        轨迹只覆盖双臂段; 滑台/头/夹爪目标仍来自主循环 tc。
        播放起点 (t0) 由高频线程首次取用时设置。
        若有旧轨迹先置 done (不覆盖新轨迹的播放)。

        目标 = 路点间时间插值, 端部匀速、段间连续 — 零 IK, 不依赖
        墙钟帧序, 顺应服务器采样保持语义。
        """
        with self._lock:
            if self._traj is not None and not self._traj.get("done", True):
                self._traj["done"] = True     # 终止旧轨迹 (target 不再覆盖)
            self._traj = traj

    def _apply_traj(self, tc: np.ndarray) -> None:
        """按活动轨迹覆盖双臂目标段 (路点时间插值)。

        目标按墙钟在路点间线性插值 (每臂 seg_t 段时长, 端部匀速),
        段间连续 → 无"到位停顿→重新起步"的卡顿; 零 IK, 不依赖墙钟
        帧序, 顺应服务器采样保持语义。
        """
        traj = self._traj
        if traj is None or traj.get("done"):
            return
        self._apply_waypoints(tc, traj, traj["waypoints"])

    def _apply_waypoints(self, tc: np.ndarray, traj: dict,
                         wps: dict) -> None:
        """路点时间插值: 目标 = 当前段内插值 (段间连续, 无停顿)。

        每臂独立: elapsed = now - t0; 段索引 k = elapsed / seg_t[side];
        目标 = lerp(wp[k], wp[k+1], alpha), alpha 超 1 则钳位到下一段。
        全程完成 (elapsed >= t_dur) → _finish_traj (最终解写回防回弹)。
        """
        now = time.monotonic()
        if traj.get("t0") is None:
            traj["t0"] = now
        elapsed = now - traj["t0"]
        seg_ts = traj.get("seg_t", {}) or {}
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
                tc[IDX_LEFT_ARM:IDX_LEFT_ARM + 6] = wp
            else:
                tc[IDX_RIGHT_ARM:IDX_RIGHT_ARM + 6] = wp
            if k < n_wp - 2 or alpha < 1.0:
                any_active = True
        if not any_active:
            self._finish_traj(tc, traj, wps)

    def _finish_traj(self, tc: np.ndarray, traj: dict, wps: dict) -> None:
        """轨迹完成: 目标 = 末路点 (最终解), 置 done。

        同时把最终解写回 self._target (锁内) — 否则下一帧目标回落到
        主循环最后写入的旧 tc 双臂段 (move_arm 不写解) → 插值器向旧值
        收敛 → 手臂回弹。
        """
        with self._lock:
            for side, frames in wps.items():
                if side == "l":
                    self._target[IDX_LEFT_ARM:IDX_LEFT_ARM + 6] = frames[-1]
                else:
                    self._target[IDX_RIGHT_ARM:IDX_RIGHT_ARM + 6] = frames[-1]
        traj["done"] = True
        for side, frames in wps.items():
            if side == "l":
                tc[IDX_LEFT_ARM:IDX_LEFT_ARM + 6] = frames[-1]
            else:
                tc[IDX_RIGHT_ARM:IDX_RIGHT_ARM + 6] = frames[-1]

    # ── 高频发布线程 ───────────────────────────────────────────────────

    def _pub_loop(self) -> None:
        """100 Hz 插值发布循环 (对齐服务器 10ms 物理/控制周期)。

        门控禁用期零发布, 机器人不受 client 命令影响。"""
        while self._running:
            if not self._enabled:
                time.sleep(self.pub_dt)
                continue
            t0 = time.perf_counter()
            with self._lock:
                tc = self._target.copy()
            self._apply_traj(tc)
            self._step_once(tc)
            self._emit()
            elapsed = time.perf_counter() - t0
            time.sleep(max(0.0, self.pub_dt - elapsed))

    def publish(self, tc: np.ndarray) -> None:
        """同步接口: 设置目标并立即插值一步 + 发布 (测试/单步调试用)。"""
        self.set_target(tc)
        self._apply_traj(tc)
        self._step_once(tc)
        self._emit()

    def set_vel_factor(self, factor: float) -> None:
        """设置全局速度因子 (策略推理期对齐参考 MOVE_SPEED 用)。"""
        self._vel_factor = float(factor)

    def set_ratio_interp(self, enabled: bool) -> None:
        """切换比例同步插值 (策略推理期用, 对齐参考 _smooth_joints)。

        参考实现每帧: ratio = |target-action|/max|target-action|,
        action += MOVE_SPEED * ratio * dt (所有关节同步到达)。默认插值
        (每关节独立加速度受限梯形) 会让关节不同步到达, 执行轨迹偏离
        训练时的比例同步物理 → 观测-执行偏差累积 → 动作变形。
        """
        self._ratio_interp = bool(enabled)

    def _step_once(self, tc: np.ndarray) -> None:
        """插值一步。

        默认: 加速度受限梯形速度 (每关节独立, 无 ratio 耦合)。
        比例同步模式 (策略推理期): 对齐参考实现 _smooth_joints —
        step = MOVE_SPEED * ratio * dt, 所有关节同时到达目标。
        """
        if getattr(self, "_ratio_interp", False):
            self._step_ratio(tc)
            return
        f = self._vel_factor
        for i in range(IDX_SLIDE, CTRL_DIM):
            max_v = (SLIDE_VEL if i == IDX_SLIDE else MAX_VEL) * f
            self.action[i], self._vel[i] = _step_vel(
                self.action[i], tc[i], self._vel[i],
                max_v, ACCEL * f, self.pub_dt)

    def _step_ratio(self, tc: np.ndarray) -> None:
        """比例同步插值 (参考 _smooth_joints): 所有关节同比例逼近目标。

        step_i = MOVE_SPEED * ratio_i * dt, ratio = |err|/max|err| —
        最大差关节以 MOVE_SPEED 逼近, 其余按比例, 同步到达。
        """
        err = np.abs(tc[IDX_SLIDE:] - self.action[IDX_SLIDE:])
        ratio = err / (np.max(err) + 1e-6)
        # _RATIO_SPEED=1.6 即参考实现的实际插值速度 (不乘 vel_factor:
        # 参考 step_action 直接传 MOVE_SPEED, 与默认模式的 MAX_VEL×f
        # 速度语义无关)
        step = _RATIO_SPEED * ratio * self.pub_dt
        for i, j in enumerate(range(IDX_SLIDE, CTRL_DIM)):
            cur, tgt = self.action[j], tc[j]
            if cur < tgt - step[i]:
                self.action[j] = cur + step[i]
            elif cur > tgt + step[i]:
                self.action[j] = cur - step[i]
            else:
                self.action[j] = tgt

    def _emit(self) -> None:
        """发布当前 action (底盘 / 躯干 / 头 / 双臂)。"""
        # 底盘
        tw = Twist()
        tw.linear.x = float(self._target[0])
        tw.angular.z = float(self._target[1])
        self._cv.publish(tw)
        # 躯干 / 头 / 双臂
        self._sp.publish(Float64MultiArray(
            data=[float(self.action[IDX_SLIDE])]))
        self._hp.publish(Float64MultiArray(data=[
            float(self.action[IDX_HEAD_YAW]), float(self.action[IDX_HEAD_PITCH])]))
        self._lp.publish(Float64MultiArray(data=[
            float(x) for x in self.action[IDX_LEFT_ARM:IDX_LEFT_ARM + 6]]
            + [float(self.action[IDX_GRIP_L])]))
        self._rp.publish(Float64MultiArray(data=[
            float(x) for x in self.action[IDX_RIGHT_ARM:IDX_RIGHT_ARM + 6]]
            + [float(self.action[IDX_GRIP_R])]))

    def slide_head_done(self, tc: np.ndarray, robot=None) -> bool:
        """滑台/头部专用完成判定 (hoist/lower/raise_head_slide 用)。

        这些步骤不操作双臂 — 只查滑台+头部插值收敛 + 实测到位, 跳过
        双臂误差检查 (抱取后双臂被重力/惯性推离目标是正常物理, 用
        actions_done 会卡满超时; 由后续 move_arm 重新 IK 拉回)。
        容差 0.02: hoist 后紧接 smolvla 推理, 滑台/头必须真正到位 —
        冻结值是进入时命令值, 残留误差会让推理期间滑台继续移动。
        """
        interp_done = bool(np.max(np.abs(
            self.action[IDX_SLIDE:IDX_HEAD_PITCH + 1]
            - tc[IDX_SLIDE:IDX_HEAD_PITCH + 1])) < 0.02)
        if robot is None:
            return interp_done
        pos_err = 0.0
        if hasattr(robot, "slide_meas"):
            pos_err = max(pos_err,
                          abs(float(robot.slide_meas) - float(tc[IDX_SLIDE])))
        if hasattr(robot, "head_meas"):
            pos_err = max(
                pos_err, float(np.max(np.abs(
                    np.asarray(robot.head_meas, float)
                    - tc[IDX_HEAD_YAW:IDX_HEAD_PITCH + 1]))))
        return interp_done and pos_err < 0.02

    def arms_done(self, tc: np.ndarray, robot=None) -> bool:
        """双臂/滑台/头部是否收敛到目标。

        判定: 插值收敛 (|action-tc|<0.02) + 真机位置到位 (手臂/滑台/头部
        <0.05, jpos 存在时); jpos 缺失回退仅插值判定 (测试/无反馈)。
        只查位置不查速度: 真机到位后速度反馈含噪声, vel 门槛会假超时。
        """
        interp_done = bool(
            np.max(np.abs(self.action[IDX_SLIDE:] - tc[IDX_SLIDE:])) < 0.02)
        if robot is None:
            return interp_done
        jpos = getattr(robot, "jpos", None)
        if jpos is None:
            return interp_done
        # 真机位置到位判定 (atol=3e-2, 放大 1.6× 抗噪声)
        l_meas = np.asarray(robot.larm_meas, float)
        r_meas = np.asarray(robot.rarm_meas, float)
        l_tgt = np.asarray(tc[IDX_LEFT_ARM:IDX_LEFT_ARM + 6], float)
        r_tgt = np.asarray(tc[IDX_RIGHT_ARM:IDX_RIGHT_ARM + 6], float)
        arm_err = max(float(np.max(np.abs(l_meas - l_tgt))),
                      float(np.max(np.abs(r_meas - r_tgt))))
        # 滑台/头部实测 (无反馈时跳过)
        pos_err = arm_err
        if hasattr(robot, "slide_meas"):
            pos_err = max(pos_err,
                          abs(float(robot.slide_meas) - float(tc[IDX_SLIDE])))
        if hasattr(robot, "head_meas"):
            pos_err = max(
                pos_err, float(np.max(np.abs(
                    np.asarray(robot.head_meas, float)
                    - tc[IDX_HEAD_YAW:IDX_HEAD_PITCH + 1]))))
        return interp_done and pos_err < 0.05
