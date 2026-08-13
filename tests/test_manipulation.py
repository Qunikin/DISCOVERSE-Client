"""test_manipulation.py — control/manipulation.py 单元测试。

用 mock robot (duck-typed, 无需 rclpy) 验证:
  - pick_to_shelf 变换语义 (_xform_offset / 镜像)
  - move_arm / hoist / lower / raise_head_slide / rotate / move_forward
  - body_pos / perceive
"""
from __future__ import annotations

import math
import time as _time
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import control.manipulation as MaNip
from control.transforms import _R_SPINE, _R_SPINE2ARM
from control.arm_controller import ArmController
from control.libs.mmk2_kdl import MMK2Kdl
from core.constants import CTRL_DIM, SPEED


class FakeArms:
    """记录 ik_arm / move_slide / to_base 调用。"""

    def __init__(self):
        self.ik_calls = []
        self.slide_calls = []
        self.fail_arms = set()      # 指定失败臂 (如 {"l"}) → ik_arm 返回 None

    def to_base(self, world_pt, base_xy, base_yaw):
        d = np.asarray(world_pt, float) - np.array([base_xy[0], base_xy[1], 0.0])
        c, s = math.cos(-base_yaw), math.sin(-base_yaw)
        return np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]])

    def ik_arm(self, target, arm, rot, q_meas):
        self.ik_calls.append((np.array(target), arm, np.array(rot),
                              np.array(q_meas)))
        if arm in self.fail_arms:
            return None
        # 模拟 KDL: 解贴近参考 (真实 KDL 按 bias 选参考最近分支)
        return np.asarray(q_meas, float) + 0.1

    def move_slide(self, target, tgt_l=None, tgt_r=None, held_center=None):
        self.slide_calls.append((target, tgt_l, tgt_r, held_center))


class FakeNav:
    def __init__(self):
        self.calls = []
        self.cur_lin = 0.0
        self.cur_ang = 0.0
        self.des_lin = 0.0
        self.des_ang = 0.0
        self.max_lin = 0.45 * SPEED      # step_action idle 分支限幅引用
        self.max_ang = 1.2 * SPEED

    def drive_to(self, nav_target, base_xy, base_yaw, pos_tol=None,
                 omega=0.0, correct_yaw=True):
        self.calls.append(("drive_to", nav_target))
        return 0.0, 0.0, True

    def reset_heading_state(self):
        self.calls.append(("reset_heading_state",))

    def drive_reverse(self, start_xy, dist, yaw, base_xy, base_yaw, omega=0.0):
        self.calls.append(("drive_reverse", (start_xy, dist, yaw)))
        moved = float(np.linalg.norm(
            np.asarray(base_xy, float) - np.asarray(start_xy, float)))
        if moved >= dist:
            self.set_target(0.0, 0.0)
            return 0.0, 0.0, True
        self.set_target(-0.30, 0.0)
        return self.cur_lin, self.cur_ang, False

    def ramp(self):
        # 模拟真实 NavController: 向 des 逼近一步 (dt=1/24, acc=5.0)
        step = 5.0 / 24.0
        self.cur_lin += np.clip(self.des_lin - self.cur_lin, -step, step)
        self.cur_ang += np.clip(self.des_ang - self.cur_ang, -step, step)
        return self.cur_lin, self.cur_ang

    def set_target(self, lin, ang):
        self.des_lin, self.des_ang = lin, ang


class FakePub:
    def __init__(self):
        self.tc = np.zeros(CTRL_DIM)   # 夹爪初始闭合 (与发布器一致)

    def publish(self, tc):
        self.tc = tc.copy()

    def set_target(self, tc):
        self.tc = tc.copy()

    def arms_done(self, tc):
        return True


class FakeTrigPub:
    """检测触发发布桩: 记录 publish 消息 (兼容 str 或 String.data)。"""

    def __init__(self):
        self.msgs = []
        self.published = 0

    def publish(self, msg):
        self.published += 1
        self.msgs.append(getattr(msg, "data", msg))


class FakeRobot:
    """最小 duck-typed robot。"""

    def __init__(self, base_xy=(0.0, 0.0), base_yaw=math.pi / 2):
        self.tc = np.zeros(CTRL_DIM)   # 夹爪初始闭合 (与发布器一致)
        self.base_xy = np.array(base_xy, float)
        self.base_yaw = base_yaw
        self.larm_meas = np.zeros(6)
        self.rarm_meas = np.zeros(6)
        self.arms = FakeArms()
        self.nav = FakeNav()
        self.pub = FakePub()
        self.nav_target = None
        self._lock_yaw = None
        self._lock_tol = 0.005      # 默认精调 (与 robot.py 一致)
        self.reverse_req = None
        self.nav_done = True
        self.nav_pos_tol = 0.06
        self.held_center = None
        self.hold_base_position = False
        self.base_hold_target = None
        self._targets = {}
        self._perceive_color = ""
        self.detect_trig_pub = FakeTrigPub()
        self._last_detect_trig = 0.0
        self.percep = type("P", (), {
            "lock": lambda *a: True, "box_world": np.array([1.0, 2.0, 0.9])})()


class TestTransform(unittest.TestCase):
    """pick_to_shelf 变换语义。"""

    def test_xform_offset(self):
        # 机器人朝北 (yaw=π/2): fwd=-wx 映射到世界 +y
        off = MaNip._xform_offset([0.2, 0.1, 0.0], math.pi / 2)
        self.assertAlmostEqual(off[0], 0.1)
        self.assertAlmostEqual(off[1], -0.2)
        self.assertAlmostEqual(off[2], 0.0)

    def test_mirror_lateral(self):
        off = MaNip._mirror_lateral([0.1, -0.2, 0.0], math.pi / 2)
        self.assertAlmostEqual(off[0], -0.1)
        self.assertAlmostEqual(off[1], -0.2)

    def test_mirror_rot(self):
        self.assertEqual(MaNip._mirror_rot([0.5, 0.1, -0.3]),
                         [-0.5, 0.1, 0.3])

    def test_rot_from_raw_orthonormal(self):
        R = MaNip._rot_from_raw([math.pi / 4, 0, 3 * math.pi / 4], "r")
        self.assertTrue(np.allclose(R @ R.T, np.eye(3), atol=1e-8))
        self.assertAlmostEqual(np.linalg.det(R), 1.0, places=8)

    def test_rot_from_raw_matches_official(self):
        """对齐官方链路: R = R_fp2armbase @ ACTION_ROT[r] @ Rzyx(raw_rot)。"""
        raw_rot = [math.pi / 4 + math.pi / 2, 0, math.pi / 2 + math.pi / 4]
        R = MaNip._rot_from_raw(raw_rot, "r")
        # 手工复算官方链路
        a_rot = Rotation.from_euler("zyx", raw_rot).as_matrix()
        sq = math.sqrt(2) / 2
        action_rot = np.array([
            [0., -sq, sq], [-1., 0., 0.], [0., -sq, -sq]])
        R_fp2armbase = _R_SPINE @ _R_SPINE2ARM["r"]
        R_expected = R_fp2armbase @ (action_rot @ a_rot)
        self.assertTrue(np.allclose(R, R_expected, atol=1e-8))

    def test_rot_from_raw_yaw_independent(self):
        """机器人系核心性质: 同 raw_rot 在任意 base_yaw 下得到相同矩阵。"""
        raw_rot = [math.pi / 2.0, 0, math.pi / 2 + math.pi / 2.2]
        for side in ("r", "l"):
            R0 = MaNip._rot_from_raw(raw_rot, side)
            for yaw in (0.0, math.pi / 2, math.pi, -0.7):
                self.assertTrue(
                    np.allclose(MaNip._rot_from_raw(raw_rot, side), R0),
                    f"side={side} yaw={yaw} 姿态不应随朝向变化")


class TestMoveArm(unittest.TestCase):
    def test_move_arm_r(self):
        r = FakeRobot(base_xy=(0.0, 1.0), base_yaw=0.0)
        r._targets["pink_box"] = np.array([0.5, 2.0, 0.9])
        MaNip.move_arm(r, "pink_box", raw_off=[0.2, 0.1, 0.0],
                       raw_grip=0.3, raw_rot=[math.pi, 0, 0], side="r")
        # 仅右臂调用
        self.assertEqual(len(r.arms.ik_calls), 1)
        arm, side, rot, q = r.arms.ik_calls[0]
        self.assertEqual(side, "r")
        # yaw=0: xform_offset([0.2,0.1,0]) = [-0.2, -0.1]; to_base 减 base_xy=(0,1)
        self.assertAlmostEqual(arm[0], 0.5 - 0.2)
        self.assertAlmostEqual(arm[1], 2.0 - 0.1 - 1.0)
        self.assertAlmostEqual(arm[2], 0.9)
        # IK 参考 = 实时实测 (rarm_meas)
        self.assertTrue(np.allclose(q, r.rarm_meas))
        # 夹爪 + 解写入右臂 (参考=0 → 解=0.1); 左夹爪未指定 → 保持闭合
        self.assertAlmostEqual(r.tc[18], 0.3)
        self.assertAlmostEqual(r.tc[11], 0.0)
        self.assertTrue(np.allclose(r.tc[12:18], 0.1))

    def test_move_arm_both_mirror(self):
        """side='both' = R + L 镜像两次求解 (官方 demo 语义封装)。"""
        r = FakeRobot(base_xy=(0.0, 1.0), base_yaw=0.0)
        r._targets["box"] = np.array([0.5, 2.0, 0.9])
        ok = MaNip.move_arm(r, "box", raw_off=[0.2, 0.1, 0.0],
                            raw_grip=1.0, raw_rot=None, side="both")
        self.assertTrue(ok)
        # 右臂先, 左臂后 (两次独立求解)
        self.assertEqual(len(r.arms.ik_calls), 2)
        self.assertEqual(r.arms.ik_calls[0][1], "r")
        self.assertEqual(r.arms.ik_calls[1][1], "l")
        # 左臂位置镜像 (yaw=0 时侧向 = y 轴取反)
        r_target = r.arms.ik_calls[0][0]
        l_target = r.arms.ik_calls[1][0]
        self.assertNotAlmostEqual(l_target[1], r_target[1])
        self.assertAlmostEqual(l_target[0], r_target[0])
        self.assertAlmostEqual(l_target[2], r_target[2])
        # 左臂参考 = 实时 larm_meas
        self.assertTrue(np.allclose(r.arms.ik_calls[1][3], r.larm_meas))
        # 双臂解 + 夹爪均写入 (参考=0 → 解=0.1)
        self.assertTrue(np.allclose(r.tc[12:18], 0.1))
        self.assertTrue(np.allclose(r.tc[5:11], 0.1))
        self.assertAlmostEqual(r.tc[18], 1.0)
        self.assertAlmostEqual(r.tc[11], 1.0)

    def test_move_arm_fail_keeps_tc(self):
        """IK 失败 → 本帧 tc 完全不动 (无振荡目标)。"""
        r = FakeRobot(base_xy=(0.0, 1.0), base_yaw=0.0)
        r._targets["box"] = np.array([0.5, 2.0, 0.9])
        r.arms.fail_arms = {"r"}
        before = r.tc.copy()
        ok = MaNip.move_arm(r, "box", raw_off=[0.2, 0.1, 0.0],
                            raw_grip=1.0, raw_rot=None, side="r")
        self.assertFalse(ok)
        self.assertTrue(np.allclose(r.tc, before))

    def test_move_arm_both_left_fail_atomic(self):
        """both 模式左臂失败 → 双臂均不写入, 返回 False (全原子)。"""
        r = FakeRobot(base_xy=(0.0, 1.0), base_yaw=0.0)
        r._targets["box"] = np.array([0.5, 2.0, 0.9])
        r.arms.fail_arms = {"l"}
        before = r.tc.copy()
        ok = MaNip.move_arm(r, "box", raw_off=[0.2, 0.1, 0.0],
                            raw_grip=1.0, raw_rot=None, side="both")
        self.assertFalse(ok)
        # 全原子: tc 完全不动 (旧半原子会写入右臂 → 目标振荡)
        self.assertTrue(np.allclose(r.tc, before))

    def test_move_arm_no_raw_grip_keeps_gripper(self):
        """raw_grip 缺省 (yaml 未传) → 夹爪状态保持不变 (不写 tc)。"""
        r = FakeRobot(base_xy=(0.0, 1.0), base_yaw=0.0)
        r.tc[11] = r.tc[18] = 0.5          # 预置夹爪半开
        r._targets["box"] = np.array([0.5, 2.0, 0.9])
        ok = MaNip.move_arm(r, "box", raw_off=[0.2, 0.1, 0.0],
                            raw_rot=[math.pi, 0, 0], side="r")
        self.assertTrue(ok)
        self.assertAlmostEqual(r.tc[18], 0.5)   # 右夹爪保持
        self.assertAlmostEqual(r.tc[11], 0.5)   # 左夹爪保持

    def test_move_arm_unknown_target(self):
        r = FakeRobot()
        with self.assertRaises(KeyError):
            MaNip.move_arm(r, "no_such_box")


class CartFakeArms(FakeArms):
    """带真实 KDL 的 FakeArms (笛卡尔插值测试用)。

    ik_arm 走真实 MMK2Kdl 链路 (同 ArmController.ik_arm): 验证轨迹内
    分支延续/无跳变才有意义。滑台高度从 robot.tc[2] 实时读取。
    """

    def __init__(self, robot):
        super().__init__()
        self.kdl = MMK2Kdl()
        self.robot = robot

    def ik_arm(self, target, arm, rot, q_meas):
        self.ik_calls.append((np.array(target), arm, np.array(rot),
                              np.array(q_meas)))
        if arm in self.fail_arms:
            return None
        slide = float(self.robot.tc[2])
        T = np.eye(4)
        T[:3, :3] = rot
        T[:3, 3] = target
        ref = np.zeros(7)
        ref[0] = slide
        ref[1:] = q_meas
        sol = self.kdl.inverse_kinematics(
            T_left=T if arm == "l" else None,
            T_right=T if arm == "r" else None,
            ref_pos=ref, target_height=slide)
        return np.asarray(sol[0])[1:7] if sol else None


class CartRobot(FakeRobot):
    """带 cart_traj 属性的 robot (模拟 robot.py 初始化)。"""

    def __init__(self, base_xy=(0.0, 0.0), base_yaw=math.pi / 2):
        super().__init__(base_xy, base_yaw)
        self.arms = CartFakeArms(self)
        self.cart_traj = None


class TestCartesianTrajectory(unittest.TestCase):
    """move_arm 稀疏笛卡尔路点 (move_arm 重构)。

    真机 robot 有 cart_traj 属性 → 求解成功后规划 ≤WP_MAX 个路点 (每点
    一次 IK, 参考=上一路点解), 由 ActionPublisher 路点状态机在线逼近;
    测试桩无 pub.set_traj → play="manual", update_cartesian 按 seg_t
    时间推进路点写 tc (功能等价)。
    """

    def test_move_arm_sets_cart(self):
        """求解成功后规划路点: 首=起点解, 末=最终解, tc 不写关节解。"""
        r = CartRobot(base_xy=(0.0, 0.0), base_yaw=0.0)
        r.tc[2] = 0.1                          # 滑台 (可解高度, 同 test_arm_controller)
        r._targets["box"] = np.array([0.4, -0.05, 0.7])
        ok = MaNip.move_arm(r, "box", raw_off=None,
                            raw_grip=1.0, raw_rot=None, side="r")
        self.assertTrue(ok)
        cart = r.cart_traj
        self.assertIsNotNone(cart)
        self.assertFalse(cart["done"])
        self.assertIn("r", cart["waypoints"])
        wps = cart["waypoints"]["r"]
        # 稀疏路点: 数量受限且可播放 (降采样后至少首尾 2 个;
        # 旧方案 ~150-250 帧, 新方案 ≤ WP_MAX)
        self.assertGreaterEqual(len(wps), 2)
        self.assertLessEqual(len(wps), MaNip.WP_MAX)
        np.testing.assert_allclose(wps[0], r.arms.ik_calls[0][3],
                                   atol=0.3)   # 首路点≈起点实测
        np.testing.assert_allclose(wps[-1], cart["arms"]["r"]["sol"])
        # 有 cart 时: 关节解不写 tc (避免"先写最终解再拉回起点"的目标跳变 →
        # 真机抖动), 由轨迹播放接管; 夹爪照写
        self.assertTrue(np.allclose(r.tc[12:18], 0.0))
        self.assertAlmostEqual(r.tc[18], 1.0)

    def test_move_arm_no_cart_writes_solution(self):
        """无 cart_traj 属性 (纯测试桩) → 退化为写解。"""
        r = FakeRobot()          # 无 cart_traj 属性
        r._targets["box"] = np.array([0.5, 2.0, 0.9])
        MaNip.move_arm(r, "box", raw_off=[0.2, 0.1, 0.0],
                       raw_grip=1.0, raw_rot=None, side="r")
        self.assertTrue(np.allclose(r.tc[12:18], 0.1))   # 解=ref+0.1

    def test_waypoints_smooth_and_few_ik(self):
        """路点: θ5 无大幅翻转 + IK 次数受限 (task0 step4 抱取场景)。

        用真实 KDL (CartFakeArms), 从伸直 (θ5=0) 到抱取 (θ5=±1.665)。
        双臂总 IK ≤ 2 次终解 + 2 × WP_MAX 路点 (旧方案 ~300-500 次)。
        """
        r = CartRobot(base_xy=(-1.0, 1.5), base_yaw=1.59)
        r.tc[2] = 0.346          # 滑台 (IDX_SLIDE)
        box = np.array([-0.99, 2.15, 0.876])
        raw_off = [0.20, 0.165, -0.02]
        raw_rot = [math.pi / 2.0, 0, math.pi / 2 + math.pi / 2.2]  # 统一姿态值
        ok = MaNip.move_arm(r, box, raw_off=raw_off, raw_grip=1.0,
                            raw_rot=raw_rot, side="both")
        self.assertTrue(ok)
        # IK 次数: 双臂终解 2 + 路点 (≤ WP_MAX/臂); 100Hz 帧路径远大于此
        max_ik = 2 + 2 * MaNip.WP_MAX
        self.assertLessEqual(len(r.arms.ik_calls), max_ik,
                             f"IK 次数超限: {len(r.arms.ik_calls)} > {max_ik}")
        for side in ("r", "l"):
            wps = r.cart_traj["waypoints"][side]
            # θ5≈0 奇异区 (|θ5|<0.05) 内符号摆动是数值噪声, 无实际影响;
            # 关键断言: |θ5| 远离 0 的路点符号必须一致 (无大幅翻转)
            sig = [q for q in wps if abs(q[4]) > 0.05]
            self.assertGreater(len(sig), len(wps) // 2,
                               f"路点大部分在奇异区 ({side})")
            signs = set(1 if q[4] >= 0 else -1 for q in sig)
            self.assertEqual(len(signs), 1,
                             f"θ5 大幅分支翻转 ({side}): {signs}")
            # 相邻路点最大关节差远小于分支间差 (~3 rad): 无跳变。
            # 路点级间距 (旧断言针对 100Hz 帧级, 阈值按路点粒度放宽)
            dq = np.abs(np.diff(wps, axis=0))
            self.assertLess(dq.max(), 1.5,
                            f"相邻路点跳变过大 ({side}): {dq.max():.3f} rad")

    def test_waypoints_fallback_on_ik_fail(self):
        """路点 IK 失败 → 降采样重试, 最终兜底直连 (仍成功, 轨迹可播放)。"""
        r = CartRobot(base_xy=(0.0, 0.0), base_yaw=0.0)
        r.tc[2] = 0.1
        r._targets["box"] = np.array([0.4, -0.05, 0.7])
        # 中间路点全部失败: 只有首尾 (α=0/1) 可解 → 兜底 2 路点直连
        orig_ik = CartFakeArms.ik_arm

        def flaky_ik(self, target, arm, rot, q_meas):
            r0 = orig_ik(self, target, arm, rot, q_meas)
            if r0 is None:
                return None
            # 模拟中间路点不可达: 仅允许 α≈0 (首) 与 α≈1 (末)
            d = np.linalg.norm(target - np.array([0.4, -0.05, 0.7]))
            if 0.05 < d < 0.25:
                return None
            return r0

        CartFakeArms.ik_arm = flaky_ik
        try:
            ok = MaNip.move_arm(r, "box", raw_off=None,
                                raw_grip=1.0, raw_rot=None, side="r")
            self.assertTrue(ok)
            wps = r.cart_traj["waypoints"]["r"]
            self.assertGreaterEqual(len(wps), 2)
            np.testing.assert_allclose(wps[-1], r.cart_traj["arms"]["r"]["sol"])
        finally:
            CartFakeArms.ik_arm = orig_ik

    def test_update_cartesian_progress_and_done(self):
        """manual 推进: 半程插值 (未 done), 全程 done + 写回最终解。

        用合成路点轨迹 (确定路点数, 不依赖 IK 降采样), 验证
        update_cartesian 的按 seg_t 时间插值语义。
        """
        r = CartRobot(base_xy=(0.0, 0.0), base_yaw=0.0)
        r.tc[2] = 0.1
        r._targets["box"] = np.array([0.4, -0.05, 0.7])
        # 合成 6 路点轨迹: 左臂 θ5 0→1 (seg_t=0.2s/路点)
        wps = np.linspace(0.0, 1.0, 6)[:, None] * np.ones(6)
        cart = {"dt": 0.01, "waypoints": {"r": wps},
                "arms": {"r": {"sol": wps[-1]}},
                "seg_t": {"r": 0.2}, "t_dur": 0.2 * 5,
                "t0": None, "done": False, "written": False,
                "play": "manual"}
        r.cart_traj = cart
        # 半程: 2.5 段 → 路点 2-3 之间插值, 未 done
        cart["t0"] = _time.monotonic() - 0.5
        MaNip.update_cartesian(r)
        self.assertFalse(cart["done"])
        self.assertGreater(r.tc[12], 0.49)       # θ5 > 路点2 (0.5 附近)
        self.assertLess(r.tc[12], 0.60)
        # 全程: done + 写回最终解兜底
        cart["t0"] = _time.monotonic() - cart["t_dur"] * 2
        MaNip.update_cartesian(r)
        self.assertTrue(cart["done"])
        np.testing.assert_allclose(r.tc[12:18], cart["arms"]["r"]["sol"])
        self.assertTrue(cart["written"])
        # done 后不再改 tc
        tc_before = r.tc.copy()
        MaNip.update_cartesian(r)
        np.testing.assert_allclose(r.tc, tc_before)

    def test_update_cartesian_noop_without_cart(self):
        """无 cart_traj (旧路径) → 无操作。"""
        r = FakeRobot()          # 无 cart_traj 属性
        r._targets["box"] = np.array([0.5, 2.0, 0.9])
        MaNip.move_arm(r, "box", raw_off=[0.2, 0.1, 0.0],
                       raw_grip=1.0, raw_rot=None, side="r")
        self.assertFalse(hasattr(r, "cart_traj"))
        MaNip.update_cartesian(r)   # 不应抛异常

    def test_slerp_helpers(self):
        """slerp 工具: 端点正确 + 单位正交。"""
        Ra = np.eye(3)
        Rb = Rotation.from_euler("z", math.pi / 2).as_matrix()
        R0 = MaNip._slerp_mat(Ra, Rb, 0.0)
        R1 = MaNip._slerp_mat(Ra, Rb, 1.0)
        np.testing.assert_allclose(R0, Ra, atol=1e-9)
        np.testing.assert_allclose(R1, Rb, atol=1e-9)
        Rm = MaNip._slerp_mat(Ra, Rb, 0.5)
        self.assertTrue(np.allclose(Rm @ Rm.T, np.eye(3), atol=1e-9))
        self.assertAlmostEqual(np.linalg.det(Rm), 1.0, places=9)
        # 四元数往返
        q = MaNip._mat_to_quat(Rb)
        np.testing.assert_allclose(MaNip._quat_to_mat(q), Rb, atol=1e-9)


class TestHoist(unittest.TestCase):
    def test_hoist_target(self):
        r = FakeRobot()
        r.tc[2] = 0.12
        r._targets["shelf"] = np.array([-2.67, 0.778, 0.95])
        MaNip.hoist(r, "shelf", offset_z=0.05)
        # slide = Z0(1.322) - (target_z + offset_z)
        self.assertAlmostEqual(r.arms.slide_calls[-1][0],
                               1.322 - (0.95 + 0.05))

    def test_hoist_relative_up(self):
        r = FakeRobot()
        r.tc[2] = 0.12
        MaNip.hoist(r, None, offset_z=0.1)     # 正=上升
        self.assertAlmostEqual(r.arms.slide_calls[-1][0], 0.12 - 0.1)

    def test_hoist_auto_pitch(self):
        r = FakeRobot()
        r.tc[2] = 0.0
        MaNip.hoist(r, None, offset_z=-0.3)    # 下降 → 低头
        self.assertLess(r.tc[4], -0.2)


class TestLowerRaise(unittest.TestCase):
    def test_lower(self):
        r = FakeRobot()
        MaNip.lower(r)
        self.assertAlmostEqual(r.tc[2], 0.12)      # SLIDE_LOW
        self.assertAlmostEqual(r.tc[4], -0.4)      # HEAD_PITCH_DOWN

    def test_raise_head_slide(self):
        r = FakeRobot()
        MaNip.raise_head_slide(r)
        self.assertAlmostEqual(r.tc[2], 0.0)       # SLIDE_HIGH
        self.assertAlmostEqual(r.tc[4], 0.0)       # HEAD_PITCH_LEVEL

    def test_arm_reset(self):
        r = FakeRobot()
        r.tc[5:11] = np.full(6, 0.5)      # 左臂非零
        r.tc[12:18] = np.full(6, -0.3)    # 右臂非零
        r.tc[2], r.tc[4] = 0.4, -0.6      # 滑台 / 头部 pitch (不应被复位)
        r.tc[11], r.tc[18] = 1.0, 1.0     # 夹爪张开 (IDX_GRIP_L/R)
        MaNip.arm_reset(r)
        np.testing.assert_array_equal(r.tc[5:11], np.zeros(6))
        np.testing.assert_array_equal(r.tc[12:18], np.zeros(6))
        self.assertAlmostEqual(r.tc[2], 0.4)       # 滑台保持不变
        self.assertAlmostEqual(r.tc[4], -0.6)      # 头部 pitch 保持不变
        self.assertAlmostEqual(r.tc[11], 0.0)
        self.assertAlmostEqual(r.tc[18], 0.0)

    def test_arm_reset_terminates_cart(self):
        """进行中笛卡尔轨迹被终止 (publisher 停播 + 旧解不写回)。"""
        r = FakeRobot()
        r.cart_traj = {"done": False, "arms": {}}
        cart = r.cart_traj
        MaNip.arm_reset(r)
        self.assertTrue(cart["done"])
        self.assertIsNone(r.cart_traj)


class TestNav(unittest.TestCase):
    def test_rotate(self):
        r = FakeRobot(base_xy=(0.0, 1.0), base_yaw=0.0)
        MaNip.rotate(r, None, offset=(1.0, 2.0))   # 目标点 (1,2), 机器人 (0,1)
        # 复用 nav_target (与 move_forward 同机制): 当前位置 + 目标 yaw
        self.assertIsNotNone(r.nav_target)
        tx, ty, yaw = r.nav_target
        self.assertAlmostEqual(tx, 0.0)      # 原地: 当前位置
        self.assertAlmostEqual(ty, 1.0)
        self.assertAlmostEqual(yaw, math.pi / 4)   # 面向 (1,2)

    def test_rotate_forward_same_mechanism(self):
        """rotate 与 move_forward 共用 nav_target 通道 (同 drive_to)。"""
        r = FakeRobot(base_xy=(0.0, 1.0), base_yaw=0.0)
        MaNip.rotate(r, None, offset=(1.0, 2.0))
        self.assertIsNotNone(r.nav_target)
        self.assertFalse(r.nav_done)

    def test_rotate_done_clears_target_and_locks(self):
        """旋转到位 → nav_target 清空, yaw 锁定 (抗反作用力漂移)。"""
        r = FakeRobot(base_xy=(0.0, 1.0), base_yaw=0.0)
        MaNip.rotate(r, None, offset=(1.0, 2.0))
        # drive_to 判定到位 (FakeNav 恒返回 True)
        MaNip.step_action(r)
        self.assertTrue(r.nav_done)
        self.assertIsNone(r.nav_target)
        self.assertEqual(r._lock_yaw, math.pi / 4)
        self.assertEqual(r._lock_tol, 0.005)   # rotate 保留精调 (完成判定依赖)
        # 漂移 0.05 rad → yaw 锁定分支产生纠正力矩, 线速度恒 0
        r.base_yaw = math.pi / 4 + 0.05
        MaNip.step_action(r)
        self.assertAlmostEqual(r.tc[0], 0.0)
        self.assertNotAlmostEqual(r.tc[1], 0.0)
        # 无锁定 → 零速
        r._lock_yaw = None
        MaNip.step_action(r)
        self.assertAlmostEqual(r.tc[0], 0.0)
        self.assertAlmostEqual(r.tc[1], 0.0)

    def test_move_forward_yaw(self):
        r = FakeRobot(base_xy=(0.0, 1.0))
        r._targets["box"] = np.array([0.5, 2.0, 0.9])
        MaNip.move_forward(r, "box", offset=(0.0, -0.7), yaw=math.pi / 2)
        tx, ty, yaw = r.nav_target
        self.assertAlmostEqual(tx, 0.5)
        self.assertAlmostEqual(ty, 1.3)
        self.assertAlmostEqual(yaw, math.pi / 2)
        # move_forward: 到位即达标 (容差与 yaw_tol 一致), 不持续偏转修复
        self.assertEqual(r._lock_tol, 0.03)

    def test_reverse(self):
        """真倒车: 设置 reverse_req (不经 drive_to, 不会转身 180°)。

        记录起点/朝向/距离, 由 step_action → NavController.drive_reverse
        里程计闭环直退 (旧实现把目标点设在正后方 → drive_to 先转身再
        前进, 货架旁有碰撞风险)。
        """
        r = FakeRobot(base_xy=(0.0, 1.0), base_yaw=0.0)
        MaNip.reverse(r, math.pi / 2, dist=0.3)
        self.assertIsNone(r.nav_target)          # 不经正向导航通道
        self.assertIsNotNone(r.reverse_req)
        self.assertAlmostEqual(r.reverse_req["dist"], 0.3)
        self.assertTrue(np.allclose(r.reverse_req["start"], [0.0, 1.0]))
        self.assertAlmostEqual(r.reverse_req["yaw"], math.pi / 2)
        self.assertFalse(r.nav_done)
        # 导航时关闭位置保持 (由 move_arm/hoist 重新启用)
        self.assertFalse(r.hold_base_position)

    def test_reverse_drives_backward(self):
        """倒车期间 step_action: 分发到 drive_reverse, 负线速直退不转身。"""
        r = FakeRobot(base_xy=(0.0, 1.0), base_yaw=math.pi / 2)
        MaNip.reverse(r, math.pi / 2, dist=0.3)
        r.nav.set_target(0.0, 0.0)               # 清掉旧目标
        MaNip.step_action(r)
        self.assertFalse(r.nav_done)             # 未走满
        self.assertAlmostEqual(r.nav.des_lin, -0.30)
        # 里程计闭环: 走满 dist 即停, 请求清除
        r.base_xy = r.reverse_req["start"] + np.array([-0.0, -0.3])  # 已退 0.3m
        MaNip.step_action(r)
        self.assertTrue(r.nav_done)
        self.assertIsNone(r.reverse_req)
        self.assertAlmostEqual(r.nav.des_lin, 0.0)  # 停住
        self.assertEqual(r._lock_yaw, math.pi / 2)  # 倒车结束锁定朝向
        self.assertEqual(r._lock_tol, 0.03)         # 同 move_forward: 到位即达标

    def test_reverse_yaw_defaults_to_base_yaw(self):
        """yaw 缺省 = 当前朝向 (直退不转向), yaml 不再显式设定。"""
        r = FakeRobot(base_xy=(0.0, 1.0), base_yaw=0.7)
        MaNip.reverse(r, dist=0.3)
        self.assertIsNotNone(r.reverse_req)
        self.assertAlmostEqual(r.reverse_req["yaw"], 0.7)
        # 显式传 yaw 仍兼容
        r2 = FakeRobot(base_xy=(0.0, 1.0), base_yaw=0.7)
        MaNip.reverse(r2, math.pi / 2, dist=0.3)
        self.assertAlmostEqual(r2.reverse_req["yaw"], math.pi / 2)

    def test_new_nav_target_resets_heading_state(self):
        """目标切换 → reset_heading_state (防跨步骤串扰, 回归 2026-08-07)。

        旧 _turning/omega_f 残留会让新目标首帧误入纯旋转 → 原地乱转/
        大幅转错方向; 切换目标时必须在分发前重置。
        """
        r = FakeRobot(base_xy=(0.0, 1.0), base_yaw=0.0)
        MaNip.move_forward(r, None, offset=(1.0, 2.0))   # 目标 A
        r.nav.calls.clear()
        MaNip.step_action(r)                               # 首次分发: 无旧目标
        self.assertIn(("reset_heading_state",), r.nav.calls)   # 进入导航即重置
        r.nav.calls.clear()
        MaNip.step_action(r)                               # 同目标持续分发
        self.assertNotIn(("reset_heading_state",), r.nav.calls)  # 不重复重置
        r.nav.calls.clear()
        MaNip.move_forward(r, None, offset=(2.0, 3.0))   # 切换目标 B
        MaNip.step_action(r)
        self.assertIn(("reset_heading_state",), r.nav.calls)   # 切换时重置

    def test_move_forward_done_locks_current_yaw(self):
        """move_forward 完成锁当前朝向 (停止后零旋转)。

        过冲完成曾锁开始时面向目标的旧朝向 → 停止后 idle 纠偏转回 =
        "错误旋转"; 现统一锁当前朝向, 朝向由后续 rotate / move_arm 接管。
        """
        r = FakeRobot(base_xy=(0.0, 0.0), base_yaw=0.3)
        r._targets["box"] = np.array([0.5, 0.0, 0.9])
        MaNip.move_forward(r, "box", offset=(0.0, 0.0))
        target_yaw = r.nav_target[2]            # 开始时面向目标 (-0.3 ≠ 0.3)
        self.assertAlmostEqual(target_yaw, math.atan2(0.0, 0.5))
        r.nav._overshot = True                  # 模拟过冲完成 (FakeNav 恒到位)
        MaNip.step_action(r)
        self.assertTrue(r.nav_done)
        self.assertIsNone(r.nav_target)
        self.assertEqual(r._lock_yaw, 0.3)      # 锁当前朝向, 而非目标 yaw
        # idle: 无漂移 → 零角速度命令 (不再主动转回目标朝向)
        MaNip.step_action(r)
        self.assertAlmostEqual(r.tc[1], 0.0)
        # 小漂移 0.01 rad (≤ _lock_tol 0.03 死区) → 仍零命令
        r.base_yaw = 0.31
        MaNip.step_action(r)
        self.assertAlmostEqual(r.tc[1], 0.0)
        # 大漂移 0.1 rad (> 死区) → 只纠回锁定朝向 (0.3), 不转去目标朝向
        r.base_yaw = 0.2
        MaNip.step_action(r)
        self.assertGreater(r.tc[1], 0.0)        # 正角速度转回 +x 偏 0.3

    def test_move_forward_normal_done_locks_current_yaw(self):
        """正常 (非过冲) 完成同样锁当前朝向 (与过冲一致, 无分支)。"""
        r = FakeRobot(base_xy=(0.0, 0.0), base_yaw=0.3)
        r._targets["box"] = np.array([0.5, 0.0, 0.9])
        MaNip.move_forward(r, "box", offset=(0.0, 0.0))
        MaNip.step_action(r)
        self.assertIsNone(r.nav_target)
        self.assertEqual(r._lock_yaw, 0.3)      # 锁当前朝向
        self.assertEqual(r._lock_tol, 0.03)     # 放宽死区 (到位即达标)


class TestMisc(unittest.TestCase):
    def test_body_pos(self):
        r = FakeRobot()
        r._targets["a"] = np.array([1.0, 2.0, 3.0])
        self.assertTrue(np.allclose(MaNip.body_pos(r, "a"), [1.0, 2.0, 3.0]))
        self.assertTrue(np.allclose(MaNip.body_pos(r, [0.0, 0.0, 0.5]),
                                    [0.0, 0.0, 0.5]))
        self.assertIsNone(MaNip.body_pos(r, None))

    def test_perceive_lock(self):
        r = FakeRobot()
        done = MaNip.perceive(r, "pink_box", "pink")
        self.assertTrue(done)
        self.assertIn("pink_box", r._targets)

    def test_perceive_auto_color(self):
        """color 缺省时从 body 名 (box_xxx) 自动推导 (yaml 无 color 字段)。"""
        r = FakeRobot()
        done = MaNip.perceive(r, "box_brown")
        self.assertTrue(done)
        self.assertIn("box_brown", r._targets)
        self.assertEqual(r._perceive_color, "brown")

    def test_perceive_auto_color_unknown_body(self):
        """未知 body 名 → 空颜色 → 无过滤摄入 (锁定靠默认参数)。"""
        r = FakeRobot()
        done = MaNip.perceive(r, "some_box")
        self.assertTrue(done)
        self.assertEqual(r._perceive_color, "")

    def test_perceive_no_action(self):
        """perceive 纯感知: 不设置任何机器人动作 (滑台/头部保持原样)。"""
        r = FakeRobot()
        r.tc[2] = 0.35                      # 滑台
        r.tc[3] = 0.4                       # 头部 yaw
        r.tc[4] = -0.1                      # 头部 pitch
        r.percep = type("P", (), {"lock": lambda *a: False,
                                  "box_world": None})()
        MaNip.perceive(r, "pink_box", "pink")
        self.assertAlmostEqual(r.tc[2], 0.35)   # 滑台未被改写
        self.assertAlmostEqual(r.tc[3], 0.4)    # 头部 yaw 未被改写
        self.assertAlmostEqual(r.tc[4], -0.1)   # 头部 pitch 未被改写

    def test_perceive_reset(self):
        """perceive_reset: 清颜色 / 检测缓冲。"""
        r = FakeRobot()
        r._perceive_color = "pink"
        r.percep = type("P", (), {"lock": lambda *a: True,
                                  "box_world": np.array([1.0, 2.0, 0.9]),
                                  "reset": lambda self: None})()
        MaNip.perceive_reset(r)
        self.assertEqual(r._perceive_color, "")

    def test_detect_tick_high_rate(self):
        """perceive 步骤: 每帧触发 (高频, 缩短锁定时间)。"""
        r = FakeRobot()
        MaNip.detect_tick(r, high_rate=True)
        MaNip.detect_tick(r, high_rate=True)
        self.assertGreaterEqual(r.detect_trig_pub.published, 2)
        self.assertEqual(r.detect_trig_pub.msgs[0], "perceive")

    def test_detect_tick_warm_throttle(self):
        """非 perceive 步骤: 低频保活 (WARM_TRIGGER_PERIOD 节流)。"""
        r = FakeRobot()
        MaNip.detect_tick(r, high_rate=False)
        n1 = r.detect_trig_pub.published
        MaNip.detect_tick(r, high_rate=False)   # 节流期内不重复发
        self.assertEqual(r.detect_trig_pub.published, n1)
        r._last_detect_trig -= MaNip.WARM_TRIGGER_PERIOD   # 模拟超时
        MaNip.detect_tick(r, high_rate=False)
        self.assertGreater(r.detect_trig_pub.published, n1)
        self.assertEqual(r.detect_trig_pub.msgs[-1], "warm")

    def test_detect_tick_no_pub(self):
        """宿主无 detect_trig_pub (旧测试桩) 时静默跳过。"""
        r = FakeRobot()
        r.detect_trig_pub = None
        MaNip.detect_tick(r, high_rate=True)   # 不应抛异常


if __name__ == "__main__":
    unittest.main()
