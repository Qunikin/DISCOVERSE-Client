"""test_publishers.py — 动作平滑发布测试。

rclpy 与 geometry_msgs/std_msgs 通过 sys.modules stub 隔离;
publishers.py 不依赖 discoverse (纯 numpy 插值), 直接测真实实现。
"""
from __future__ import annotations

import sys
import time
import types
import unittest

import numpy as np


# ── 重型依赖 stub (必须在 import publishers 之前执行) ──────────────────

def _install_stubs() -> None:
    """注入 rclpy / geometry_msgs / std_msgs 轻量替身。幂等, 可重复调用。"""
    if "control.publishers" in sys.modules:
        return

    # rclpy.node.Node
    rclpy = types.ModuleType("rclpy")
    rclpy_node = types.ModuleType("rclpy.node")
    rclpy_node.Node = type("Node", (), {})
    rclpy.node = rclpy_node
    sys.modules["rclpy"] = rclpy
    sys.modules["rclpy.node"] = rclpy_node

    # geometry_msgs / std_msgs 消息类型 (含 .msg 子模块, 最小字段结构)
    class Twist:
        def __init__(self) -> None:
            self.linear = types.SimpleNamespace(x=0.0, y=0.0, z=0.0)
            self.angular = types.SimpleNamespace(x=0.0, y=0.0, z=0.0)

    class Float64MultiArray:
        def __init__(self, data=None) -> None:
            self.data = data if data is not None else []

    for pkg_name, classes in (("geometry_msgs", {"Twist": Twist}),
                              ("std_msgs", {"Float64MultiArray": Float64MultiArray})):
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = []
        msg_mod = types.ModuleType(f"{pkg_name}.msg")
        for name, cls in classes.items():
            setattr(msg_mod, name, cls)
        sys.modules[pkg_name] = pkg
        sys.modules[f"{pkg_name}.msg"] = msg_mod


_install_stubs()

from control.publishers import ActionPublisher  # noqa: E402


# ── Fake ROS 节点 ────────────────────────────────────────────────────────

class FakePublisher:
    """记录所有发布的消息。"""

    def __init__(self) -> None:
        self.messages = []

    def publish(self, msg) -> None:
        self.messages.append(msg)


class FakeNode:
    """记录 create_publisher 的 topic 与消息类型。"""

    def __init__(self) -> None:
        self.topics = {}

    def create_publisher(self, msg_type, topic: str, qos: int) -> FakePublisher:
        pub = FakePublisher()
        self.topics[topic] = (msg_type, pub)
        return pub


def make_pub() -> tuple[ActionPublisher, FakeNode]:
    node = FakeNode()
    # 测试用同步模式: 关闭 100Hz 后台线程, 由 publish() 驱动插值
    return ActionPublisher(node, dt=1.0 / 24.0, start_thread=False), node


class TestInit(unittest.TestCase):
    def test_disabled_by_default(self) -> None:
        """发布门控默认禁用: 收到指令前零发布, 机器人不受 client 控制。"""
        pub, _ = make_pub()
        self.assertFalse(pub._enabled)

    def test_enable_disable_transitions(self) -> None:
        """enable (收指令) / disable (全部完成) 状态转移, 幂等。"""
        pub, _ = make_pub()
        pub.enable()
        self.assertTrue(pub._enabled)
        pub.enable()          # 幂等
        self.assertTrue(pub._enabled)
        pub.disable()
        self.assertFalse(pub._enabled)
        pub.disable()         # 幂等
        self.assertFalse(pub._enabled)

    def test_grippers_closed_by_default(self) -> None:
        """初始夹爪闭合: 张开仅由 yaml raw_grip 显式驱动。"""
        pub, _ = make_pub()
        self.assertEqual(pub.action[11], 0.0)
        self.assertEqual(pub.action[18], 0.0)
        self.assertEqual(len(pub.action), 19)

    def test_publishes_five_topics(self) -> None:
        _, node = make_pub()
        expected = {
            "/spine_forward_position_controller/commands",
            "/head_forward_position_controller/commands",
            "/left_arm_forward_position_controller/commands",
            "/right_arm_forward_position_controller/commands",
            "/cmd_vel",
        }
        self.assertEqual(set(node.topics), expected)


class TestPublish(unittest.TestCase):
    def test_converges_to_target(self) -> None:
        pub, _ = make_pub()
        tc = np.zeros(19)
        tc[2] = 0.5          # slide
        tc[3] = -0.2         # head yaw
        tc[5:11] = 0.3       # 左臂
        tc[11] = tc[18] = 1.0  # 夹爪
        for _ in range(600):
            pub.publish(tc)
        np.testing.assert_allclose(pub.action, tc, atol=1e-6)
        self.assertTrue(pub.arms_done(tc))

    def test_arms_done_initial(self) -> None:
        """初始动作向量 (全零闭合) 与夹爪张开目标差 1.0 → 未收敛。"""
        pub, _ = make_pub()
        tc = np.zeros(19)
        tc[11] = tc[18] = 1.0   # 夹爪张开目标
        self.assertFalse(pub.arms_done(tc))

    def test_publishes_to_all_topics(self) -> None:
        pub, node = make_pub()
        pub.publish(np.zeros(19))
        for topic, (_, fp) in node.topics.items():
            self.assertTrue(fp.messages, f"{topic} 未收到消息")

    def test_cmd_vel_uses_raw_target(self) -> None:
        """底盘命令直接使用目标值 (不平滑)。"""
        pub, node = make_pub()
        tc = np.zeros(19)
        tc[0] = 0.3
        tc[1] = -0.5
        pub.publish(tc)
        # 100Hz 发布线程可能先于同步调用发出旧目标, 断言最后一条
        msgs = node.topics["/cmd_vel"][1].messages
        twist = msgs[-1]
        self.assertEqual(twist.linear.x, 0.3)
        self.assertEqual(twist.angular.z, -0.5)


class TestAccelLimited(unittest.TestCase):
    """加速度受限插值 (抖动根治): 无速度阶跃 + 平滑收敛。"""

    def _track(self, tc_target, n_frames=600, idx=5):
        """逐帧 publish 并记录关节 idx 每帧位移 (速度采样)。"""
        pub, _ = make_pub()
        tc = np.zeros(19)
        tc[:] = tc_target
        steps = []
        prev = 0.0
        for _ in range(n_frames):
            pub.publish(tc)
            steps.append(abs(pub.action[idx] - prev))
            prev = pub.action[idx]
        return np.array(steps)

    def test_no_velocity_step_at_start(self):
        """启动无速度阶跃: 首帧位移 = a·dt² ≈ 0.0006 (远小于旧 0.012)。"""
        pub, _ = make_pub()
        tc = np.zeros(19)
        tc[5:11] = 0.5          # 手臂大步目标
        pub.publish(tc)
        first_step = abs(pub.action[5] - 0.0)
        self.assertLess(first_step, 0.005,
                        f"首帧位移 {first_step:.4f} — 速度阶跃仍在")

    def test_speed_profile_trapezoid(self):
        """速度曲线为梯形: 加速→匀速→减速, 到位速度≈0。"""
        tc = np.zeros(19)
        tc[5:11] = 0.5
        steps = self._track(tc, idx=5)
        steps = steps[steps > 1e-9]       # 去掉到位后的零
        # 行程帧数随 SPEED 缩放 (SPEED 越大越快, 帧数越少);
        # 只需保证可观测到加速段 (加速时长 max_v/accel = 0.2s 恒定)
        self.assertGreater(len(steps), 20, "行程过短, 无法观测加速段")
        # 加速段: 每帧位移递增 (前 10 帧)
        self.assertGreater(steps[10], steps[0],
                           "加速段位移应递增")
        # 到位后速度为 0
        pub, _ = make_pub()
        for _ in range(300):
            pub.publish(tc)
        last_step = abs(pub.action[5] - 0.5)
        self.assertLess(last_step, 1e-3, f"到位后仍有余速 {last_step:.4f}")

    def test_slide_slower_than_arm(self):
        """滑台速度 < 手臂速度 (独立速度, 互不压缩)。"""
        pub, _ = make_pub()
        tc = np.zeros(19)
        tc[2] = 0.5            # slide
        tc[5:11] = 0.5         # 手臂
        for _ in range(30):
            pub.publish(tc)
        # 30 帧后: slide 位移 < 手臂位移 (slide 减速 0.3×)
        self.assertLess(pub.action[2], pub.action[5])

    def test_gripper_independent_of_arm(self):
        """夹爪独立速度: 夹爪差大时不压缩手臂步长 (解耦)。"""
        pub, _ = make_pub()
        tc = np.zeros(19)
        tc[5:11] = 0.3         # 手臂差 0.3
        tc[11] = tc[18] = 1.0  # 夹爪差 1.0 (从闭合 0 初始)
        for _ in range(30):
            pub.publish(tc)
        # 30 帧 (0.3s): 手臂应移动 ~a·t²/2 距离, 不被夹爪压缩
        arm_moved = pub.action[5]
        self.assertGreater(arm_moved, 0.02,
                           f"手臂被夹爪压缩: 30 帧仅移动 {arm_moved:.4f}")


class TestTrajPlayback(unittest.TestCase):
    """move_arm 笛卡尔路点轨迹的插值器状态机播放 (move_arm 重构)。

    路点模式: 目标 = 当前路点, 插值器在线逼近 (零 IK), 全关节进入邻域
    后推进下一路点 — 不依赖墙钟帧序, 顺应服务器采样保持语义。
    """

    def _make_wptraj(self, k=5, seg_t=0.1):
        """构造单臂路点轨迹: 左臂 θ5 0 → 1.0 的 k 个线性路点。"""
        wps = np.linspace(0.0, 1.0, k)[:, None] * np.ones(6)
        return {"waypoints": {"l": wps}, "arms": {"l": {"sol": wps[-1]}},
                "seg_t": {"l": seg_t}, "t_dur": seg_t * (k - 1),
                "t0": None, "done": False, "written": False, "play": "pub"}

    def test_waypoints_time_interp(self):
        """目标按时间在路点间插值: 段内连续推进 (无停顿)。"""
        pub, _ = make_pub()
        traj = self._make_wptraj(k=5, seg_t=0.1)
        pub.set_traj(traj)
        tc = np.zeros(19)
        # 播放 0.25s (2.5 段): 目标应为路点 2 (0.5) 与路点 3 (0.75) 之间
        traj["t0"] = time.monotonic() - 0.25
        pub._apply_traj(tc)             # 路点时间插值目标 (与速度无关)
        self.assertFalse(traj["done"])
        self.assertGreater(tc[5], 0.60)     # 越过 2.5 段中点 (≈0.625)
        self.assertLess(tc[5], 0.75)        # 未到路点 3 (0.75)

    def test_waypoints_completes_and_sets_done(self):
        """时间超过 t_dur: done 置位 + 目标 = 末路点 (最终解), 无回弹。

        回弹修复: done 时把最终解写回 self._target —
        否则下一帧目标回落到主循环最后写入的旧 tc 双臂段 → 插值器向
        旧值收敛 → 手臂回弹。
        """
        pub, _ = make_pub()
        traj = self._make_wptraj(k=4, seg_t=0.1)
        pub.set_traj(traj)
        tc = np.zeros(19)
        traj["t0"] = time.monotonic() - 5.0      # 早已超过全程时长
        for _ in range(600):
            pub.publish(tc)
        self.assertTrue(traj["done"])
        np.testing.assert_allclose(pub.action[5:11], traj["waypoints"]["l"][-1],
                                   atol=1e-6)
        # 回弹修复: _target 双臂段 = 最终解 (不是旧 tc 值)
        np.testing.assert_allclose(pub._target[5:11],
                                   traj["waypoints"]["l"][-1], atol=1e-9)

    def test_waypoints_skips_done_traj(self):
        """done 轨迹不再覆盖目标 (target 回落到主循环 tc)。"""
        pub, _ = make_pub()
        traj = self._make_wptraj(k=4)
        traj["done"] = True
        pub.set_traj(traj)
        tc = np.zeros(19)
        tc[5:11] = 0.7                            # 主循环新目标
        for _ in range(600):
            pub.publish(tc)
        np.testing.assert_allclose(pub.action[5:11], 0.7, atol=1e-6)

    def test_dualarm_sync_waypoints(self):
        """双臂不同路点数: 各自按 seg_t 插值, 完成后写回双最终解。"""
        pub, _ = make_pub()
        wps_l = np.linspace(0.0, 1.0, 5)[:, None] * np.ones(6)
        wps_r = np.linspace(0.0, 0.5, 3)[:, None] * np.ones(6)
        traj = {"waypoints": {"l": wps_l, "r": wps_r},
                "arms": {"l": {"sol": wps_l[-1]}, "r": {"sol": wps_r[-1]}},
                "seg_t": {"l": 0.1, "r": 0.05}, "t_dur": 0.4,
                "t0": None, "done": False, "written": False, "play": "pub"}
        pub.set_traj(traj)
        tc = np.zeros(19)
        traj["t0"] = time.monotonic() - 5.0
        for _ in range(600):
            pub.publish(tc)
        self.assertTrue(traj["done"])
        np.testing.assert_allclose(pub._target[5:11], wps_l[-1], atol=1e-9)
        np.testing.assert_allclose(pub._target[12:18], wps_r[-1], atol=1e-9)


class FakeRobotMeas:
    """带 jpos / larm_meas / slide_meas / head_meas 的反馈 robot。"""

    def __init__(self, arm_err=0.0, slide_err=0.0, head_err=0.0):
        self.jpos = {}
        self.larm_meas = np.zeros(6) + arm_err
        self.rarm_meas = np.zeros(6) + arm_err
        self.slide_meas = 0.0 + slide_err
        self.head_meas = np.array([0.0, 0.0]) + head_err


class TestArmsDoneFeedback(unittest.TestCase):
    """arms_done 补 slide/head 实测判定 (对齐官方 checkActionDone)。"""

    # tc 索引: slide=2, head yaw/pitch=3/4, 左臂=5:11, 右臂=12:18
    IDX_SLIDE = 2

    def _done(self, robot=None, tc_over=None):
        pub, _ = make_pub()
        tc = np.zeros(19)
        for idx, val in (tc_over or {}).items():
            tc[int(idx)] = val
        for _ in range(600):
            pub.publish(tc)
        return pub.arms_done(tc, robot)

    def test_all_settled(self) -> None:
        """手臂+滑台+头部都到位 → done。"""
        self.assertTrue(self._done(FakeRobotMeas(),
                                   {self.IDX_SLIDE: 0.0}))

    def test_arm_err_blocks_done(self) -> None:
        self.assertFalse(self._done(FakeRobotMeas(arm_err=0.08),
                                    {self.IDX_SLIDE: 0.0}))

    def test_slide_err_blocks_done(self) -> None:
        """滑台真机未到位 (插值已收敛) → 未完成 (修复 hoist 提前完成)。"""
        self.assertFalse(self._done(FakeRobotMeas(slide_err=0.08),
                                    {self.IDX_SLIDE: 0.0}))

    def test_head_err_blocks_done(self) -> None:
        self.assertFalse(self._done(FakeRobotMeas(head_err=0.08),
                                    {self.IDX_SLIDE: 0.0}))

    def test_within_tol_passes(self) -> None:
        """误差在容差内 (0.03 < 0.05) → 完成。"""
        self.assertTrue(self._done(FakeRobotMeas(slide_err=0.03),
                                   {self.IDX_SLIDE: 0.0}))

    def test_no_robot_fallback_interp_only(self) -> None:
        """无 robot → 仅插值判定 (测试/无反馈兼容)。"""
        self.assertTrue(self._done(None, {self.IDX_SLIDE: 0.0}))


if __name__ == "__main__":
    unittest.main()
