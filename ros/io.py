"""ros/io.py — ROS2 订阅与回调 (Mixin)。

拆分自 robot.py: 所有 ROS 输入输出逻辑 (时钟 / 订阅注册 / 消息回调)。
宿主 ``MaterialSortingClient`` 需提供以下属性契约:
    percep, base_xy, _targets, _instructions
"""
from __future__ import annotations

import json

import numpy as np
from nav_msgs.msg import Odometry
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32, String
from vision_msgs.msg import Detection3DArray

import control.manipulation as MaNip
from core.constants import USE_AGENT


class RosIoMixin:
    """ROS 输入输出: 时钟、订阅注册与消息回调。"""

    def _now(self) -> float:
        """当前时间 (秒)。"""
        return self.get_clock().now().nanoseconds * 1e-9

    def _setup_subscribers(self) -> None:
        self.create_subscription(
            Odometry, "/slamware_ros_sdk_server_node/odom", self._on_odom, 10)
        self.create_subscription(
            JointState, "/joint_states", self._on_joint_state, 10)
        self.create_subscription(
            Detection3DArray, "/material/detections", self._on_detection, 10)
        self.create_subscription(
            String, "/material/detect_ready", self._on_detect_ready, 10)
        if not USE_AGENT:
            # agent 模式: 指令来自客户端终端输入, 不订阅 server 指令
            self.create_subscription(
                String, "/material/instruction", self._on_instruction, 5)
        self.create_subscription(
            Int32, "/referee/score",
            lambda m: setattr(self, "_score", m.data), 10)

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.base_xy = np.array([p.x, p.y])
        self.base_yaw = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_euler("xyz")[2]
        v = msg.twist.twist.linear
        self.base_vel = np.array([v.x, v.y])
        # 底盘角速度 (PD 阻尼项用, 抑制高速旋转过冲)
        self.base_omega = float(msg.twist.twist.angular.z)

    def _on_joint_state(self, msg: JointState) -> None:
        self.jpos = {n: msg.position[i]
                     for i, n in enumerate(msg.name)
                     if i < len(msg.position)}
        # 关节速度 (arm_vel / slide 到位判定用; 无速度字段时保持 None)
        if msg.velocity and len(msg.velocity) == len(msg.name):
            self.jpos_vel = {n: msg.velocity[i]
                             for i, n in enumerate(msg.name)}
        # 调试: 一次性打印关节名 + 速度可用性 — 验证 larm_meas/rarm_meas
        # 的关节名匹配 (left_arm_joint1..6)。不匹配 → jpos.get 回退 tc →
        # 反馈到位判定恒真 → 假完成 → 抖动 (隐藏根因排查)。
        if not getattr(self, "_js_logged", False):
            self._js_logged = True
            has_vel = getattr(self, "jpos_vel", None) is not None
            self.get_logger().info(
                f"[js] names={list(msg.name)} vel={'Y' if has_vel else 'N'}")
            l_ok = all(f"left_arm_joint{i}" in self.jpos for i in range(1, 7))
            r_ok = all(f"right_arm_joint{i}" in self.jpos for i in range(1, 7))
            s_ok = "slide_joint" in self.jpos
            self.get_logger().info(
                f"[js] larm_match={l_ok} rarm_match={r_ok} slide_match={s_ok}")

    def _on_detection(self, msg: Detection3DArray) -> None:
        """YOLO 检测摄入: 只收当前 perceive 步骤的目标颜色 (perceive 原语设置)。"""
        color = getattr(self, "_perceive_color", "")
        if color:
            self.percep.ingest(msg, color, self.base_xy)

    def _on_detect_ready(self, msg: String) -> None:
        """YOLO 预热完成信号: 推理已达稳态, ready gate 放行 (perceive
        开始后无需再等冷启动)。"""
        self._yolo_warmed = True

    def _on_instruction(self, msg: String) -> None:
        """裁判指令: 解析 JSON 任务数组 → self._instructions。

        指令格式 (赛题服务端下发, 按任务顺序 1/2/3):
            [
              {"task": 1, "target_body": "box_pink",
               "place_world": [x, y, z], "place_type": "shelf_point",
               "instruction": "..."},
              ...
            ]

        收到后重置感知缓存, 让各任务 perceive 按新目标重新锁定。
        """
        raw = str(msg.data)
        if raw == getattr(self, "_last_instr_raw", None):
            return
        self._last_instr_raw = raw
        try:
            payload = json.loads(raw)
        except Exception as exc:
            self.get_logger().error(f"invalid instruction payload: {exc}")
            return
        if not isinstance(payload, list) or not payload:
            self.get_logger().error("instruction payload 不是非空数组")
            return
        self._instructions = payload
        # 重置感知缓存 / 扫描状态 / 检测缓冲, 让 perceive 按新目标重新锁定
        self._targets.clear()
        MaNip.perceive_reset(self)
        # 启用动作发布 (门控默认禁用, 收到有效指令前零发布)
        pub = getattr(self, "pub", None)
        if pub is not None:
            pub.enable()
        self.get_logger().info(
            f"[instr] loaded {len(payload)} tasks")
        for i, ins in enumerate(payload):
            self.get_logger().info(
                f"[instr]   task{i}: body={ins.get('target_body')} "
                f"place={ins.get('place_world')} type={ins.get('place_type')}")
