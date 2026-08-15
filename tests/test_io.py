"""test_io.py — ros/io.py (RosIoMixin) 单元测试。

真机数据入口: odom 四元数→yaw、joint_state 关节名匹配、检测颜色过滤、
裁判指令 JSON 解析。rclpy/ROS 消息类型经 sys.modules stub 隔离 (同
test_publishers.py 模式)。
"""
from __future__ import annotations

import json
import sys
import types
import unittest
from unittest import mock

import numpy as np


# ── 重型依赖 stub (必须在 import ros.io 之前执行) ──────────────────────

def _install_stubs() -> None:
    """注入 rclpy / nav_msgs / sensor_msgs / std_msgs / vision_msgs 轻量替身。"""
    if "ros.io" in sys.modules:
        return

    rclpy = types.ModuleType("rclpy")
    rclpy_node = types.ModuleType("rclpy.node")
    rclpy_node.Node = type("Node", (), {})
    rclpy.node = rclpy_node
    sys.modules["rclpy"] = rclpy
    sys.modules["rclpy.node"] = rclpy_node

    class Odometry:
        def __init__(self):
            self.pose = types.SimpleNamespace(pose=types.SimpleNamespace(
                position=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
                orientation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)))
            self.twist = types.SimpleNamespace(twist=types.SimpleNamespace(
                linear=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
                angular=types.SimpleNamespace(x=0.0, y=0.0, z=0.0)))

    class JointState:
        def __init__(self):
            self.name = []
            self.position = []
            self.velocity = []

    class String:
        def __init__(self, data=""):
            self.data = data

    class Int32:
        def __init__(self, data=0):
            self.data = data

    class Detection3DArray:
        def __init__(self):
            self.detections = []

    for pkg_name, classes in (
            ("nav_msgs", {"msg": {"Odometry": Odometry}}),
            ("sensor_msgs", {"msg": {"JointState": JointState}}),
            ("std_msgs", {"msg": {"String": String, "Int32": Int32}}),
            ("vision_msgs", {"msg": {"Detection3DArray": Detection3DArray}})):
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = []
        msg_mod = types.ModuleType(f"{pkg_name}.msg")
        for name, cls in classes["msg"].items():
            setattr(msg_mod, name, cls)
        sys.modules[pkg_name] = pkg
        sys.modules[f"{pkg_name}.msg"] = msg_mod


_install_stubs()

from ros.io import RosIoMixin  # noqa: E402


class FakePercep:
    """记录 ingest/reset 调用。"""

    def __init__(self):
        self.ingested = []          # [(msg, color, base_xy)]
        self.reset_calls = 0

    def ingest(self, msg, color, base_xy):
        self.ingested.append((color, np.array(base_xy).copy()))

    def reset(self):
        self.reset_calls += 1


class FakeClock:
    def now(self):
        return FakeTime()


class FakeTime:
    nanoseconds = 1234567890


class FakeNode(RosIoMixin):
    """带最小属性契约的宿主 (对齐 robot.py 的 duck-typing)。"""

    def __init__(self):
        self.subs = []                      # (msg_type, topic, callback, qos)
        self.base_xy = None
        self.base_yaw = 0.0
        self.base_vel = None
        self.jpos = None
        self.jpos_vel = None
        self.percep = FakePercep()
        self._targets = {}
        self._perceive_color = ""
        self._instructions = None
        self._last_instr_raw = None
        self._score = None
        self._js_logged = False
        self._clock = FakeClock()
        self._infos = []
        self._errors = []
        # 发布门控 stub: _enabled 标志 (对齐 ActionPublisher)
        self.pub = FakePubGate()

    def get_clock(self):
        return self._clock

    def create_subscription(self, msg_type, topic, callback, qos):
        self.subs.append((topic, callback))

    def get_logger(self):
        return FakeLogger(self)


class FakePubGate:
    """发布门控 stub: 记录 enable/disable 状态 (对齐 ActionPublisher)。"""

    def __init__(self):
        self._enabled = False

    def enable(self):
        self._enabled = True

    def disable(self):
        self._enabled = False


class FakeLogger:
    def __init__(self, node):
        self.node = node

    def info(self, msg):
        self.node._infos.append(msg)

    def error(self, msg):
        self.node._errors.append(msg)


def _odom(x=1.0, y=2.0, qz=0.0, qw=1.0, vx=0.3, vy=-0.1, wz=0.0):
    msg = __import__("nav_msgs.msg", fromlist=["Odometry"]).Odometry()
    msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
    msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = qz, qw
    msg.twist.twist.linear.x, msg.twist.twist.linear.y = vx, vy
    msg.twist.twist.angular.z = wz
    return msg


def _joint(names, positions, velocities=None):
    msg = __import__("sensor_msgs.msg", fromlist=["JointState"]).JointState()
    msg.name = names
    msg.position = positions
    msg.velocity = velocities if velocities is not None else []
    return msg


class TestNow(unittest.TestCase):
    def test_now_converts_nanoseconds(self):
        node = FakeNode()
        self.assertAlmostEqual(node._now(), 1.23456789)


class TestOdom(unittest.TestCase):
    def test_pose_and_vel(self):
        node = FakeNode()
        node._on_odom(_odom(x=1.5, y=-0.5, vx=0.3, vy=-0.1, wz=0.2))
        np.testing.assert_allclose(node.base_xy, [1.5, -0.5])
        np.testing.assert_allclose(node.base_vel, [0.3, -0.1])
        self.assertAlmostEqual(node.base_omega, 0.2)

    def test_yaw_quaternion(self):
        """四元数 → yaw: q=(0,0,sin(θ/2),cos(θ/2)) 应得 θ。"""
        node = FakeNode()
        for theta in (0.0, np.pi / 2, np.pi, -1.0, 2.5):
            node._on_odom(_odom(qz=np.sin(theta / 2), qw=np.cos(theta / 2)))
            self.assertAlmostEqual(node.base_yaw, theta, places=6)


class TestJointState(unittest.TestCase):
    NAMES = ["slide_joint", "head_yaw_joint", "head_pitch_joint",
             "left_arm_joint1", "left_arm_joint2", "left_arm_joint3",
             "left_arm_joint4", "left_arm_joint5", "left_arm_joint6",
             "left_arm_eef_gripper_joint",
             "right_arm_joint1", "right_arm_joint2", "right_arm_joint3",
             "right_arm_joint4", "right_arm_joint5", "right_arm_joint6",
             "right_arm_eef_gripper_joint"]

    def _full_msg(self):
        return _joint(self.NAMES, list(np.arange(17, dtype=float)),
                      velocities=list(np.arange(17, dtype=float)))

    def test_position_map(self):
        node = FakeNode()
        node._on_joint_state(self._full_msg())
        self.assertIn("slide_joint", node.jpos)
        self.assertIn("left_arm_joint6", node.jpos)
        self.assertEqual(node.jpos["right_arm_joint3"], 12.0)

    def test_velocity_map_when_present(self):
        node = FakeNode()
        node._on_joint_state(self._full_msg())
        self.assertIsNotNone(node.jpos_vel)
        self.assertEqual(node.jpos_vel["left_arm_joint1"], 3.0)

    def test_velocity_none_when_missing(self):
        """无速度字段 → jpos_vel 保持 None (arms_done 反馈回退)。"""
        node = FakeNode()
        node._on_joint_state(_joint(self.NAMES, list(np.arange(17, dtype=float))))
        self.assertIsNone(node.jpos_vel)

    def test_truncated_position_skips(self):
        """position 短于 name → 越界项不写入 (容错)。"""
        node = FakeNode()
        node._on_joint_state(_joint(self.NAMES, [0.1, 0.2]))
        self.assertEqual(len(node.jpos), 2)

    def test_name_match_log_once(self):
        """关节名匹配日志只打一次 (larm_match/rarm_match/slide_match)。"""
        node = FakeNode()
        node._on_joint_state(self._full_msg())
        node._on_joint_state(self._full_msg())
        js_logs = [m for m in node._infos if m.startswith("[js]")]
        self.assertEqual(len(js_logs), 2)      # names 行 + match 行, 各一次


class TestDetection(unittest.TestCase):
    def test_ingest_with_color_filter(self):
        node = FakeNode()
        node._perceive_color = "pink"
        node._on_detection("dummy_msg")
        self.assertEqual(len(node.percep.ingested), 1)
        color, xy = node.percep.ingested[0]
        self.assertEqual(color, "pink")

    def test_ingest_skipped_without_color(self):
        """未设 _perceive_color → 不摄入 (perceive 步骤外无检测)。"""
        node = FakeNode()
        node._on_detection("dummy_msg")
        self.assertEqual(len(node.percep.ingested), 0)


class TestInstruction(unittest.TestCase):
    def test_parse_tasks(self):
        node = FakeNode()
        payload = [
            {"task": 1, "target_body": "box_pink",
             "place_world": [-2.68, 0.778, 1.156], "place_type": "shelf_point"},
            {"task": 2, "target_body": "box_brown", "place_type": "table_point"},
        ]
        msg = __import__("std_msgs.msg", fromlist=["String"]).String(
            json.dumps(payload))
        node._on_instruction(msg)
        self.assertEqual(len(node._instructions), 2)
        self.assertEqual(node._instructions[0]["target_body"], "box_pink")
        # 感知缓存/颜色重置
        self.assertEqual(len(node._targets), 0)
        self.assertEqual(node._perceive_color, "")
        self.assertEqual(node.percep.reset_calls, 1)

    def test_duplicate_ignored(self):
        node = FakeNode()
        msg = __import__("std_msgs.msg", fromlist=["String"]).String('[{"task":1}]')
        node._on_instruction(msg)
        n_first = node.percep.reset_calls
        node._on_instruction(msg)            # 同 raw → 跳过
        self.assertEqual(node.percep.reset_calls, n_first)

    def test_instruction_enables_pub(self):
        """有效指令解析成功 → 发布门控启用 (收到指令前零发布)。"""
        node = FakeNode()
        self.assertFalse(node.pub._enabled)      # 默认禁用
        msg = __import__("std_msgs.msg", fromlist=["String"]).String(
            json.dumps([{"task": 1, "target_body": "box_pink"}]))
        node._on_instruction(msg)
        self.assertTrue(node.pub._enabled)       # 指令到达 → 启用

    def test_invalid_instruction_keeps_pub_disabled(self):
        """无效载荷 → 不启用发布 (机器人保持初始状态)。"""
        node = FakeNode()
        msg = __import__("std_msgs.msg", fromlist=["String"]).String("not json")
        node._on_instruction(msg)
        self.assertFalse(node.pub._enabled)

    def test_invalid_json_error(self):
        node = FakeNode()
        msg = __import__("std_msgs.msg", fromlist=["String"]).String("not json")
        node._on_instruction(msg)
        self.assertIsNone(node._instructions)
        self.assertTrue(any("invalid instruction" in e for e in node._errors))

    def test_non_list_payload_error(self):
        node = FakeNode()
        msg = __import__("std_msgs.msg", fromlist=["String"]).String("{}")
        node._on_instruction(msg)
        self.assertIsNone(node._instructions)
        self.assertTrue(any("非空数组" in e for e in node._errors))


class TestScore(unittest.TestCase):
    def test_score_callback(self):
        node = FakeNode()
        # _setup_subscribers 注册 6 个话题 (odom/joint_state/detections/
        # detect_ready/instruction/score) — 强制 USE_AGENT=False
        # (instruction 订阅仅状态机模式存在, agent 模式不订阅)
        with mock.patch("ros.io.USE_AGENT", False):
            node._setup_subscribers()
        topics = [t for t, _ in node.subs]
        self.assertEqual(len(topics), 6)
        self.assertIn("/slamware_ros_sdk_server_node/odom", topics)
        self.assertIn("/joint_states", topics)
        self.assertIn("/material/detections", topics)
        self.assertIn("/material/detect_ready", topics)
        self.assertIn("/material/instruction", topics)
        self.assertIn("/referee/score", topics)


if __name__ == "__main__":
    unittest.main()
