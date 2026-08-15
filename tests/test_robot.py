"""test_robot.py — robot.py (MaterialSortingClient) 集成测试。

主循环骨架验证: 订阅注册 → 等反馈/等指令 → 序列驱动 → 全任务完成停车。
rclpy 与全部 ROS 消息类型经 sys.modules stub 隔离; 序列 yaml 用临时
小文件替换默认 state_sequence.yaml (不依赖部署真实布局)。
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


# ── 重型依赖 stub (必须在 import robot 之前执行) ──────────────────────

def _install_stubs() -> None:
    """注入 rclpy / geometry_msgs / std_msgs / nav_msgs / sensor_msgs /
    vision_msgs 轻量替身。幂等: robot 已导入则跳过。"""
    if "robot" in sys.modules:
        return

    # rclpy.node.Node: 记录订阅/发布器/定时器, 可被 ActionPublisher 实例化
    class Node:
        def __init__(self, name: str = "test_node"):
            self.node_name = name
            self.subs = []          # [(topic, callback)]
            self.pub_topics = {}    # {topic: FakePublisher}
            self.timers = []        # [(period, callback)]
            self._logs = []

        def create_subscription(self, msg_type, topic, callback, qos):
            self.subs.append((topic, callback))

        def create_publisher(self, msg_type, topic, qos):
            pub = FakePublisher()
            self.pub_topics[topic] = pub
            return pub

        def create_timer(self, period, callback):
            self.timers.append((period, callback))

        def get_logger(self):
            return FakeLogger(self)

        def get_clock(self):
            return FakeClock()

        def destroy_node(self):
            pass

    rclpy = types.ModuleType("rclpy")
    rclpy.init = lambda *a, **k: None
    rclpy.spin = lambda *a, **k: None
    rclpy.shutdown = lambda *a, **k: None
    rclpy_node = types.ModuleType("rclpy.node")
    rclpy_node.Node = Node
    rclpy.node = rclpy_node
    sys.modules["rclpy"] = rclpy
    sys.modules["rclpy.node"] = rclpy_node

    # ── 消息类型 (最小字段结构) ──
    class Twist:
        def __init__(self):
            self.linear = types.SimpleNamespace(x=0.0, y=0.0, z=0.0)
            self.angular = types.SimpleNamespace(x=0.0, y=0.0, z=0.0)

    class Float64MultiArray:
        def __init__(self, data=None):
            self.data = data if data is not None else []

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

    for pkg_name, sub in (("geometry_msgs", {"Twist": Twist}),
                          ("std_msgs", {"Float64MultiArray": Float64MultiArray,
                                        "String": String, "Int32": Int32}),
                          ("nav_msgs", {"Odometry": Odometry}),
                          ("sensor_msgs", {"JointState": JointState}),
                          ("vision_msgs", {"Detection3DArray": Detection3DArray})):
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = []
        msg_mod = types.ModuleType(f"{pkg_name}.msg")
        for name, cls in sub.items():
            setattr(msg_mod, name, cls)
        sys.modules[pkg_name] = pkg
        sys.modules[f"{pkg_name}.msg"] = msg_mod


_install_stubs()

import control.sequence as seq_mod     # noqa: E402
import robot as robot_mod              # noqa: E402

# 测试用: 不启动 100Hz 发布线程 (仅 set_target, 不 publish)
_real_pub = robot_mod.ActionPublisher
robot_mod.ActionPublisher = lambda node, dt: _real_pub(node, dt, start_thread=False)


class FakePublisher:
    def publish(self, msg) -> None:
        pass


class FakeLogger:
    def __init__(self, node):
        self.node = node

    def info(self, msg):
        self.node._logs.append(("info", msg))

    def error(self, msg):
        self.node._logs.append(("error", msg))


class FakeClock:
    def now(self):
        return FakeTime()


class FakeTime:
    nanoseconds = int(1e9)      # 1.0 s


def _odom_msg(x=1.0, y=2.0):
    msg = __import__("nav_msgs.msg", fromlist=["Odometry"]).Odometry()
    msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
    return msg


def _joint_msg():
    names = ["slide_joint", "head_yaw_joint", "head_pitch_joint",
             "left_arm_joint1", "left_arm_joint2", "left_arm_joint3",
             "left_arm_joint4", "left_arm_joint5", "left_arm_joint6",
             "left_arm_eef_gripper_joint",
             "right_arm_joint1", "right_arm_joint2", "right_arm_joint3",
             "right_arm_joint4", "right_arm_joint5", "right_arm_joint6",
             "right_arm_eef_gripper_joint"]
    msg = __import__("sensor_msgs.msg", fromlist=["JointState"]).JointState()
    msg.name = names
    msg.position = [0.0] * len(names)
    msg.velocity = [0.0] * len(names)
    return msg


#: 最小序列: 一步导航 + 0.05s 超时兜底 → 不依赖机器人运动即可走完
#: (键与真实 state_sequence.yaml 一致: task0 / step 0 起始)
MINI_YAML = """
task0:
  "0":
    manip: move_forward
    target: [0.0, 0.0]
    yaw: 0.0
    timeout: 0.05
"""


class TestSequenceConstant(unittest.TestCase):
    """SEQUENCE 常量 → DEFAULT_SEQUENCE_PATH 别名绑定 (未 patch 时)。"""

    def test_default_path_aliases_constant(self) -> None:
        from core.constants import SEQUENCE
        self.assertIs(seq_mod.DEFAULT_SEQUENCE_PATH, SEQUENCE)


class ClientCase(unittest.TestCase):
    """构造 MaterialSortingClient + 最小 yaml 序列。

    模式固定: USE_AGENT/USE_WEBUI 是代码常量 (用户本地可切换), 测试
    通过类属性显式固定, 与本地开关解耦:
      - 默认状态机模式 (AGENT_MODE=False, WEBUI_MODE=False)
      - AgentCase (test_agent_integration) 覆盖 AGENT_MODE=True
      - TestWebui 覆盖 WEBUI_MODE=True
    """

    AGENT_MODE = False
    WEBUI_MODE = False

    def setUp(self) -> None:
        self._tmp = tempfile.NamedTemporaryFile(
            "w", suffix=".yaml", delete=False)
        self._tmp.write(MINI_YAML)
        self._tmp.close()
        self._orig_path = seq_mod.DEFAULT_SEQUENCE_PATH
        seq_mod.DEFAULT_SEQUENCE_PATH = self._tmp.name
        import ros.io as io_mod
        self._mode_patchers = [
            mock.patch.object(robot_mod, "USE_AGENT", self.AGENT_MODE),
            mock.patch.object(io_mod, "USE_AGENT", self.AGENT_MODE),
            mock.patch.object(robot_mod, "USE_WEBUI", self.WEBUI_MODE),
        ]
        for p in self._mode_patchers:
            p.start()
        self.addCleanup(self._stop_mode_patchers)
        self.client = robot_mod.MaterialSortingClient()

    def _stop_mode_patchers(self) -> None:
        for p in self._mode_patchers:
            p.stop()

    def tearDown(self) -> None:
        seq_mod.DEFAULT_SEQUENCE_PATH = self._orig_path
        Path(self._tmp.name).unlink(missing_ok=True)


class TestInit(ClientCase):
    def test_subscribers_registered(self) -> None:
        topics = [t for t, _ in self.client.subs]
        self.assertIn("/slamware_ros_sdk_server_node/odom", topics)
        self.assertIn("/joint_states", topics)
        self.assertIn("/material/detections", topics)
        self.assertIn("/material/instruction", topics)
        self.assertIn("/referee/score", topics)

    def test_timer_registered(self) -> None:
        self.assertEqual(len(self.client.timers), 1)
        period, cb = self.client.timers[0]
        self.assertAlmostEqual(period, 1.0 / 24.0)
        self.assertEqual(cb.__name__, "_tick")

    def test_initial_state(self) -> None:
        self.assertIsNone(self.client.base_xy)
        self.assertIsNone(self.client.jpos)
        self.assertIsNone(self.client._instructions)
        self.assertEqual(self.client.tc.shape, (19,))
        self.assertEqual(self.client.tc[11], 0.0)     # 左夹爪初始闭合
        self.assertEqual(self.client.tc[18], 0.0)     # 右夹爪初始闭合

    def test_sequence_loaded(self) -> None:
        self.assertEqual(len(self.client._seq.tasks), 1)
        self.assertEqual(self.client._seq.tasks[0][0].manip, "move_forward")


class TestTick(ClientCase):
    def test_tick_noop_without_feedback(self) -> None:
        """无里程计/关节反馈 → _tick 直接返回 (不崩溃)。"""
        self.client._tick()      # base_xy/jpos 均为 None

    def test_tick_parks_without_instruction(self) -> None:
        """有反馈但未收指令 → 原地停车 (零速目标) + 发布门控保持禁用。"""
        self.client._on_odom(_odom_msg())
        self.client._on_joint_state(_joint_msg())
        self.client._tick()
        self.assertEqual(self.client.nav.des_lin, 0.0)
        self.assertEqual(self.client.nav.des_ang, 0.0)
        self.assertFalse(self.client.pub._enabled)   # 未收指令 → 零发布

    def test_tick_runs_sequence_to_completion(self) -> None:
        """收指令 → 序列推进 → 全部完成 → 终端打印 task0 done。"""
        self.client._on_odom(_odom_msg())
        self.client._on_joint_state(_joint_msg())
        payload = [{"task": 1, "target_color": "pink",
                    "place_world": [-2.68, 0.778, 1.156],
                    "place_type": "shelf_point"}]
        msg = __import__("std_msgs.msg", fromlist=["String"]).String(
            json.dumps(payload))
        self.client._on_instruction(msg)
        self.assertIsNotNone(self.client._instructions)
        self.assertTrue(self.client.pub._enabled)    # 指令到达 → 发布启用

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            # 超时 0.05s: 等真实时间流逝后 tick 推进
            time.sleep(0.07)
            for _ in range(20):
                self.client._tick()
                if self.client._seq.all_done:
                    break
                time.sleep(0.01)
        self.assertTrue(self.client._seq.all_done)
        self.assertIn("task0 done — all tasks complete", buf.getvalue())


class TestReadProps(ClientCase):
    def test_meas_fallback_without_feedback(self) -> None:
        """无反馈 → 实测值回退到目标值 tc (jpos None)。"""
        np.testing.assert_allclose(self.client.larm_meas, self.client.tc[5:11])
        np.testing.assert_allclose(self.client.rarm_meas, self.client.tc[12:18])
        self.assertEqual(self.client.slide_meas, float(self.client.tc[2]))
        np.testing.assert_allclose(self.client.head_meas,
                                   [self.client.tc[3], self.client.tc[4]])
        np.testing.assert_allclose(self.client.arm_vel, np.zeros(12))

    def test_meas_from_jpos(self) -> None:
        """有反馈 → 实测值取关节名匹配 (左臂 1..6 / 右臂 1..6)。"""
        msg = _joint_msg()
        for i, name in enumerate(msg.name):
            msg.position[i] = 0.1 * (i + 1)
            msg.velocity[i] = -0.1 * (i + 1)
        self.client._on_joint_state(msg)
        # left_arm_joint1..6 位于 name 索引 3..8 → 值 0.4..0.9
        np.testing.assert_allclose(self.client.larm_meas,
                                   [0.1 * (i + 1) for i in range(3, 9)])
        np.testing.assert_allclose(self.client.rarm_meas,
                                   [0.1 * (i + 1) for i in range(10, 16)])
        self.assertEqual(self.client.slide_meas, 0.1)
        # arm_vel = 左臂 6 + 右臂 6 (left 索引 3..8, right 索引 10..15)
        np.testing.assert_allclose(
            self.client.arm_vel,
            [-0.1 * (i + 1) for i in range(3, 9)]
            + [-0.1 * (i + 1) for i in range(10, 16)])


class TestWebui(ClientCase):
    """WEBUI_MODE=1: _init_webui 被调用 (mock 掉真实启动)。"""

    WEBUI_MODE = True

    def setUp(self) -> None:
        self._webui_patcher = mock.patch.object(
            robot_mod.MaterialSortingClient, "_init_webui")
        self.mock_webui = self._webui_patcher.start()
        self.addCleanup(self._webui_patcher.stop)
        super().setUp()

    def test_webui_init_called_when_enabled(self) -> None:
        """WEBUI_MODE=1 → 构造时调用 _init_webui。"""
        self.mock_webui.assert_called_once()


class TestWebuiInit(ClientCase):
    """_init_webui 本体: hub.start() + uvicorn 线程 (mock, 构造不开 webui)。"""

    def test_init_webui_starts_hub_and_uvicorn(self) -> None:
        fake_hub = mock.MagicMock()
        with mock.patch("frontend.webui.hub.WebUiHub",
                        return_value=fake_hub) as hub_cls, \
                mock.patch("frontend.webui.server.create_app") as ca, \
                mock.patch("uvicorn.run") as ur:
            self.client._init_webui()
        hub_cls.assert_called_once_with(self.client, None)
        fake_hub.start.assert_called_once()
        ca.assert_called_once_with(fake_hub)
        ur.assert_called_once()
        self.assertIs(self.client._webui_hub, fake_hub)


if __name__ == "__main__":
    unittest.main()
