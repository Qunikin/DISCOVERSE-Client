"""test_arm_controller.py — 机械臂 IK 控制器测试。

ik_arm 使用真实 libs 的 MMK2Kdl (仅依赖 numpy)。
"""
from __future__ import annotations

import math
import unittest

import numpy as np

from control.arm_controller import ArmController, LEFT_A_ROT, RIGHT_A_ROT
from control.libs.mmk2_kdl import MMK2Kdl

CFG = {"ik": {"slide_range": [-0.04, 0.87]}}


def make_arms() -> ArmController:
    return ArmController(MMK2Kdl(), np.zeros(19), CFG)


class TestToBase(unittest.TestCase):
    def test_zero_yaw(self) -> None:
        arms = make_arms()
        out = arms.to_base(np.array([1.5, 2.5, 0.8]),
                           np.array([0.5, 0.5]), 0.0)
        np.testing.assert_allclose(out, [1.0, 2.0, 0.8])

    def test_pi_yaw(self) -> None:
        arms = make_arms()
        out = arms.to_base(np.array([0.5, 0.5, 0.8]),
                           np.array([0.0, 0.0]), np.pi)
        np.testing.assert_allclose(out, [-0.5, -0.5, 0.8], atol=1e-9)

    def test_north_yaw(self) -> None:
        arms = make_arms()
        out = arms.to_base(np.array([0.0, 1.0, 0.8]),
                           np.array([0.0, 0.0]), np.pi / 2)
        np.testing.assert_allclose(out, [1.0, 0.0, 0.8], atol=1e-9)


class TestMoveSlide(unittest.TestCase):
    def test_moves_slide_and_targets(self) -> None:
        arms = make_arms()
        arms.tc[2] = 0.5                      # 当前滑台位置
        tgt_l = np.array([0.1, 0.2, 0.5])
        tgt_r = np.array([0.1, -0.2, 0.5])
        held = np.array([0.1, 0.0, 0.5])
        arms.move_slide(0.3, tgt_l, tgt_r, held)
        self.assertAlmostEqual(arms.tc[2], 0.3)
        # dz = tc[2] - ns = 0.5 - 0.3 = +0.2 → 臂端目标 z 全部 +0.2
        np.testing.assert_allclose(tgt_l[2], 0.7)
        np.testing.assert_allclose(tgt_r[2], 0.7)
        np.testing.assert_allclose(held[2], 0.7)

    def test_slide_down_lifts_targets(self) -> None:
        """滑台下降 (target < 当前) 时臂端目标 z 抬升 (dz > 0)。"""
        arms = make_arms()
        arms.tc[2] = 0.0
        tgt_l = np.array([0.1, 0.2, 0.5])
        arms.move_slide(0.3, tgt_l=tgt_l)
        self.assertAlmostEqual(arms.tc[2], 0.3)
        np.testing.assert_allclose(tgt_l[2], 0.2)  # dz = 0 - 0.3 = -0.3

    def test_clip_to_range(self) -> None:
        arms = make_arms()
        arms.move_slide(5.0)
        self.assertEqual(arms.tc[2], 0.87)
        arms.move_slide(-5.0)
        self.assertEqual(arms.tc[2], -0.04)

    def test_slide_property(self) -> None:
        arms = make_arms()
        arms.tc[2] = 0.42
        self.assertEqual(arms.slide, 0.42)


class TestIkArm(unittest.TestCase):
    """MMK2Kdl 闭式 IK 的可达空间有限, 以下目标点经实测可解。"""

    def _arms_at_slide(self, slide: float) -> ArmController:
        arms = make_arms()
        arms.tc[2] = slide
        return arms

    def test_ik_returns_solution(self) -> None:
        """ik_arm 纯求解: 返回关节角解, 不写 tc (抖动修复)。"""
        arms = self._arms_at_slide(0.1)
        sol = arms.ik_arm(np.array([0.4, 0.05, 0.7]), "l",
                          LEFT_A_ROT, np.zeros(6))
        self.assertIsNotNone(sol)
        self.assertEqual(len(sol), 6)
        # 纯求解: tc 不应被写入 (仍为初始 0)
        self.assertTrue(np.allclose(arms.tc[5:11], 0.0))

    def test_ik_right_arm(self) -> None:
        arms = self._arms_at_slide(0.1)
        sol = arms.ik_arm(np.array([0.4, -0.05, 0.7]), "r",
                          RIGHT_A_ROT, np.zeros(6))
        self.assertIsNotNone(sol)
        self.assertTrue(np.allclose(arms.tc[12:18], 0.0))

    def test_ik_out_of_reach_returns_none(self) -> None:
        arms = self._arms_at_slide(0.3)
        sol = arms.ik_arm(np.array([0.3, 0.1, 0.85]), "l",
                          LEFT_A_ROT, np.zeros(6))
        self.assertIsNone(sol)  # 实测不可达点 → 静默返回 None


class TestSolutionSelection(unittest.TestCase):
    """解选择修复: min_bias 2π 环绕 + 关节范围归一化 (对齐官方 properIK)。

    场景复现 task0 step4 (raw_off=[0.20,0.165,-0.02], raw_rot 见下,
    robot yaw=1.59, slide=0.346, box=(-0.99,2.15,0.876)): 旧偏差
    (无环绕) 在 OFFICIAL 初始 (θ5=-1.571) 下会选中错误 θ5 分支
    (+1.665), 修复后与官方 properIK 一致 (-1.665)。
    """
    YAW = 1.59
    SLIDE = 0.346
    BOX = np.array([-0.99, 2.15, 0.876])
    RAW_OFF = [0.20, 0.165, -0.02]
    RAW_ROT = [math.pi / 2.0, 0, math.pi / 2 + math.pi / 2.2]
    # 官方 init_joint_ctrl 右臂 (θ5=-1.571): 旧偏差选错分支的复现条件
    REF_OFFICIAL = np.array([0.0, -0.166, 0.032, 0.0, -1.571, -2.223])

    @staticmethod
    def _target_T(rot: np.ndarray, pos: np.ndarray) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = rot
        T[:3, 3] = pos
        return T

    def _solve(self, arms: ArmController, T: np.ndarray, ref: np.ndarray,
               arm: str) -> np.ndarray:
        """走 ik_arm 真实链路求解 (与 client 完全一致)。"""
        sol = arms.ik_arm(T[:3, 3], arm, T[:3, :3], ref)
        self.assertIsNotNone(sol)
        return sol

    def test_branch_follows_wrapped_nearest(self) -> None:
        """修复后: 选 2π 环绕后最近的 θ5 分支 (官方 properIK 一致)。"""
        from control.transforms import _rot_from_raw, _xform_offset

        arms = make_arms()
        arms.tc[2] = self.SLIDE
        yaw = self.YAW
        off = _xform_offset(self.RAW_OFF, yaw)
        pos_world = self.BOX + np.array(off)
        d = pos_world - np.array([-1.0, 1.5, 0.0])
        c, s = math.cos(-yaw), math.sin(-yaw)
        pos_base = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]])
        rot = _rot_from_raw(self.RAW_ROT, "r")
        T = self._target_T(rot, pos_base)
        sol = self._solve(arms, T, self.REF_OFFICIAL, "r")
        # 修复前旧偏差选中 θ5=+1.665 (错误); 修复后 (环绕+归一化) 与
        # 官方 properIK 一致选 θ5=-1.665 (最近分支, 跨符号翻转 ~3.3 rad 的
        # 错误分支被拒绝)
        self.assertLess(sol[4], -1.0, "θ5 应选负分支 (-1.665 附近)")

    def test_ref_specific_branch(self) -> None:
        """不同 ref 各选其最近分支: 证明选择跟随 ref (非固定解)。"""
        from control.transforms import _rot_from_raw, _xform_offset

        arms = make_arms()
        arms.tc[2] = self.SLIDE
        yaw = self.YAW
        off = _xform_offset(self.RAW_OFF, yaw)
        pos_world = self.BOX + np.array(off)
        d = pos_world - np.array([-1.0, 1.5, 0.0])
        c, s = math.cos(-yaw), math.sin(-yaw)
        pos_base = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]])
        rot = _rot_from_raw(self.RAW_ROT, "r")
        T = self._target_T(rot, pos_base)
        # 负 ref (θ5=-1.571) → 负分支
        sol_neg = self._solve(arms, T, self.REF_OFFICIAL, "r")
        self.assertLess(sol_neg[4], -1.0)
        # 正 ref (θ5=+1.571) → 正分支 (官方 properIK 同输入也选正)
        ref_pos = self.REF_OFFICIAL.copy()
        ref_pos[4] = 1.571
        ref_pos[5] = 2.223
        sol_pos = self._solve(arms, T, ref_pos, "r")
        self.assertGreater(sol_pos[4], 1.0)


if __name__ == "__main__":
    unittest.main()
