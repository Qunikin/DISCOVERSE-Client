"""test_nav_controller.py — 底盘导航纯逻辑测试。"""
from __future__ import annotations

import math
import unittest

import numpy as np

from core.constants import SPEED
from control.nav_controller import (
    ARRIVAL_MAX_ANG,
    ARRIVAL_OMEGA_F_RESET,
    CRUISE_LIN_ACC,
    CRUISE_SPEED,
    OVERSHOOT_FAR_DIST,
    OVERSHOOT_LEAVE_EPS,
    OVERSHOOT_NEAR_DIST,
    YAW_BLEND_DIST,
    YAW_BLEND_MAX,
    YAW_BLEND_UNLIMITED,
    YAW_CONVERGE_DIST,
    YAW_EXTEND_DIST,
    NavController,
    REVERSE_LIN,
    _derive_cruise_speed,
    _wrap,
)

#: 基准朝向: 朝北 (Y+), 测试专用
YAW_NORTH = math.pi / 2.0

DEFAULT_CFG = {
    "nav": {
        "max_lin": 0.45,
        "max_ang": 1.2,
        "max_lin_acc": 0.8,
        "max_ang_acc": 5.0,
        "pos_tol": 0.06,
        "yaw_tol": 0.03,
    }
}


def make_nav(**overrides) -> NavController:
    cfg = {"nav": {**DEFAULT_CFG["nav"], **overrides}}
    return NavController(cfg, dt=1.0 / 24.0)


class TestWrap(unittest.TestCase):
    def test_wrap_into_range(self) -> None:
        # 实现语义: 归一化到 [-pi, pi)
        self.assertAlmostEqual(_wrap(math.pi), -math.pi)
        self.assertAlmostEqual(_wrap(3 * math.pi), -math.pi)
        self.assertAlmostEqual(_wrap(-math.pi), -math.pi)
        self.assertAlmostEqual(_wrap(0.0), 0.0)


class TestDefaults(unittest.TestCase):
    def test_reads_yaml_params(self) -> None:
        nav = make_nav()
        self.assertEqual(nav.max_lin, 0.45)
        self.assertEqual(nav.max_ang, 1.2)
        self.assertEqual(nav.max_lin_acc, 0.8)
        self.assertEqual(nav.max_ang_acc, 5.0)
        self.assertEqual(nav.pos_tol, 0.06)
        self.assertEqual(nav.yaw_tol, 0.03)

    def test_fallback_defaults(self) -> None:
        """空 cfg → 默认值 (直线巡航用自动推导值, 旋转保持 1.2*SPEED)。"""
        nav = NavController({}, dt=1.0 / 24.0)
        self.assertEqual(nav.max_lin, CRUISE_SPEED)
        self.assertEqual(nav.max_ang, 1.2 * SPEED)
        self.assertEqual(nav.max_lin_acc, CRUISE_LIN_ACC)
        self.assertEqual(nav.max_ang_acc, 5.0 * SPEED)


class TestDeriveCruiseSpeed(unittest.TestCase):
    """巡航速度自动推导 (无独立旋钮, 随 SPEED 缩放)。"""

    def test_derived_value_at_current_speed(self) -> None:
        """SPEED=2.5: 巡航 > 名义 (0.45*SPEED=1.125), 补偿加减速段损耗。"""
        v, acc = _derive_cruise_speed(SPEED)
        self.assertGreater(v, 0.45 * SPEED)
        self.assertAlmostEqual(v, 1.1634, places=3)   # 推导基准值 (d_ref=20)
        # 爬坡时长不变: v/acc == V_nom/a
        self.assertAlmostEqual(v / acc, (0.45 * SPEED) / (0.8 * SPEED), places=6)
        # 模块常量与推导一致
        self.assertAlmostEqual(CRUISE_SPEED, v)
        self.assertAlmostEqual(CRUISE_LIN_ACC, acc)

    def test_low_speed_normal(self) -> None:
        """SPEED=1.0: 判别式 0.05 有解, 巡航略高于名义 (+1.3%)。"""
        v, acc = _derive_cruise_speed(1.0)
        self.assertGreater(v, 0.45)
        self.assertAlmostEqual(v, 0.4558, places=3)

    def test_high_speed_fallback_no_crash(self) -> None:
        """极高 SPEED (≥~19.6): 判别式≤0 (行程内无匀速段) → 回退名义巡航。"""
        v, acc = _derive_cruise_speed(20.0)
        self.assertEqual(v, 0.45 * 20.0)    # 不补偿
        self.assertEqual(acc, 0.8 * 20.0)   # 加速度保持
        v30, _ = _derive_cruise_speed(30.0)
        self.assertEqual(v30, 0.45 * 30.0)

    def test_speed3_still_derives(self) -> None:
        """SPEED=3: 判别式仍有解 (d_ref=20 下边界 ~19.6), 正常推导。"""
        v, _ = _derive_cruise_speed(3.0)
        self.assertGreater(v, 0.45 * 3.0)


class TestRamp(unittest.TestCase):
    def test_ramp_limited_by_acceleration(self) -> None:
        nav = make_nav()
        nav.set_target(1.0, 0.0)
        lin, ang = nav.ramp()
        self.assertAlmostEqual(lin, 0.8 / 24.0)  # max_lin_acc * dt
        self.assertEqual(ang, 0.0)

    def test_ramp_converges(self) -> None:
        nav = make_nav()
        nav.set_target(0.3, 0.2)
        for _ in range(100):
            lin, ang = nav.ramp()
        self.assertAlmostEqual(lin, 0.3)
        self.assertAlmostEqual(ang, 0.2)

    def test_set_target_clips(self) -> None:
        nav = make_nav()
        nav.set_target(10.0, 10.0)
        self.assertEqual(nav.des_lin, 0.45)   # max_lin
        self.assertEqual(nav.des_ang, 1.2)    # max_ang


class TestDriveTo(unittest.TestCase):
    def test_none_target_arrives(self) -> None:
        nav = make_nav()
        lin, ang, arrived = nav.drive_to(
            None, np.array([0.0, 0.0]), 0.0)
        self.assertTrue(arrived)
        self.assertEqual((lin, ang), (0.0, 0.0))

    def test_already_at_target(self) -> None:
        nav = make_nav()
        _, _, arrived = nav.drive_to(
            (0.0, 0.0, YAW_NORTH), np.array([0.0, 0.0]), YAW_NORTH)
        self.assertTrue(arrived)

    def test_far_away_not_arrived(self) -> None:
        nav = make_nav()
        _, _, arrived = nav.drive_to(
            (1.0, 0.0, YAW_NORTH), np.array([0.0, 0.0]), 0.0)
        self.assertFalse(arrived)

    def test_custom_pos_tol(self) -> None:
        nav = make_nav()
        # 距离 0.05 < 自定义容差 0.10 → 直接到达
        _, _, arrived = nav.drive_to(
            (0.05, 0.0, YAW_NORTH), np.array([0.0, 0.0]), YAW_NORTH,
            pos_tol=0.10)
        self.assertTrue(arrived)


class TestOmegaFilter(unittest.TestCase):
    """omega 一阶低通滤波 (α=0.4): D 项与到位判定用滤波值, 防 odom 噪声激励。"""

    def test_filtered_omega_used_in_damping(self) -> None:
        """前进分支阻尼项用滤波值: 连续输入高 omega 时先小后大。"""
        nav = make_nav()
        # ye>0 需正角速度纠偏, omega>0 与纠偏同向 → 阻尼削减命令
        nav.drive_to((1.0, 0.0, YAW_NORTH), np.array([0.0, 0.0]), 0.0,
                     omega=1.0)
        ang_first = nav.des_ang
        nav.drive_to((1.0, 0.0, YAW_NORTH), np.array([0.0, 0.0]), 0.0,
                     omega=1.0)
        # 滤波收敛: 第二次阻尼更大 (滤波值更高) → 命令更小
        self.assertLess(nav.des_ang, ang_first)
        # 多帧后收敛到输入值
        for _ in range(30):
            nav.drive_to((1.0, 0.0, YAW_NORTH), np.array([0.0, 0.0]), 0.0,
                         omega=1.0)
        self.assertAlmostEqual(nav.omega_f, 1.0, places=2)

    def test_arrival_uses_raw_omega(self) -> None:
        """到位判定用*原始* omega: 旋转停止 (omega≈0) 立即判到位。

        回归防护 (2026-08-07): 曾误用滤波值 — 停止后残留 ~10 帧才
        衰减完, 期间持续输出角速度 → 过冲来回振荡 (实测摇晃严重)。
        """
        nav = make_nav()
        # 到位但 omega=1.0 (还在转): 原始值 > OMEGA_TOL → 未到位
        _, _, arrived = nav.drive_to(
            (0.0, 0.0, YAW_NORTH), np.array([0.0, 0.0]), YAW_NORTH,
            omega=1.0)
        self.assertFalse(arrived)
        # 下一帧 omega=0 (停止): 立即到位 — 即使 omega_f 仍有残留
        # (上一帧滤波后 0.4), 到位判定只看原始值
        self.assertGreater(nav.omega_f, 0.05)   # 滤波值仍有残留
        _, _, arrived = nav.drive_to(
            (0.0, 0.0, YAW_NORTH), np.array([0.0, 0.0]), YAW_NORTH,
            omega=0.0)
        self.assertTrue(arrived)


class TestTurningHysteresis(unittest.TestCase):
    """前进/纯旋转分支迟滞 (0.13 进 / 0.08 退): 防边界抖动切换。"""

    def test_enter_turning_above_013(self) -> None:
        nav = make_nav()
        # ye = atan2(0,1) - 0 = π/2 > 0.13 → 纯旋转 (线速 0)
        nav.drive_to((0.0, 1.0, YAW_NORTH), np.array([0.0, 0.0]), 0.0)
        self.assertTrue(nav._turning)
        self.assertEqual(nav.des_lin, 0.0)

    def test_hysteresis_band_keeps_turning(self) -> None:
        """迟滞带 (0.08~0.13): 已纯旋转, ye 降到 0.10 仍保持纯旋转。"""
        nav = make_nav()
        nav.drive_to((0.0, 1.0, YAW_NORTH), np.array([0.0, 0.0]), 0.0)
        # 模拟转动后 ye≈0.10 (目标方向角 atan2(0.10, 1.0)≈0.0997)
        nav.drive_to((1.0, 0.10, YAW_NORTH), np.array([0.0, 0.0]), 0.0)
        self.assertTrue(nav._turning)
        self.assertEqual(nav.des_lin, 0.0)

    def test_yaw_correction_gain(self) -> None:
        """前进分支纠偏增益 2.0×SPEED (高速直线方向保持)。"""
        nav = make_nav()
        # 目标点方向 ye = atan2(0.05, 1.0) ≈ 0.04996, 前进分支: ang = 2.0*SPEED*ye
        ye = math.atan2(0.05, 1.0)
        nav.drive_to((1.0, 0.05, YAW_NORTH), np.array([0.0, 0.0]), 0.0)
        self.assertAlmostEqual(nav.des_ang, 2.0 * SPEED * ye)

    def test_exit_turning_below_008(self) -> None:
        """ye 降到 0.05 < 0.08 → 恢复前进。"""
        nav = make_nav()
        nav.drive_to((0.0, 1.0, YAW_NORTH), np.array([0.0, 0.0]), 0.0)
        # ye≈0.05 (目标方向角 atan2(0.05, 1.0)≈0.0499)
        nav.drive_to((1.0, 0.05, YAW_NORTH), np.array([0.0, 0.0]), 0.0)
        self.assertFalse(nav._turning)
        self.assertGreater(nav.des_lin, 0.0)

    def test_moderate_yaw_not_turning(self) -> None:
        """阈值提高回归 (2026-08-07): |ye|≤0.30 (17°) 不进纯旋转。

        曾 0.13 就纯旋转 (线速 0) → 前进中 odom 噪声/滑移波动跨过阈值
        → 突然减速停转 → "前进途中多次减速偏航修正"。
        """
        nav = make_nav()
        # 对点方向 0.20 rad (~11.5°): 走前进分支, 线速 > 0
        ye = math.atan2(0.20, 1.0)          # ≈0.197
        nav.drive_to((1.0, 0.20, 0.0), np.array([0.0, 0.0]), 0.0)
        self.assertFalse(nav._turning)
        self.assertGreater(nav.des_lin, 0.0)
        self.assertAlmostEqual(nav.des_ang, 2.0 * SPEED * ye)

    def test_large_yaw_enters_turning(self) -> None:
        """|ye|>0.30 才进纯旋转 (线速 0)。"""
        nav = make_nav()
        nav.drive_to((0.0, 1.0, YAW_NORTH), np.array([0.0, 0.0]), 0.0)
        self.assertTrue(nav._turning)
        self.assertEqual(nav.des_lin, 0.0)

    def test_omega_tol_arrival_threshold(self) -> None:
        """到位判定: omega 降至 0.15 即到位 (0.05→0.15 放宽)。

        回归 (2026-08-07): 0.05 太严, 旋转末端 omega 自然衰减需时,
        期间 ye 已很小, PD 命令反相 → "停止后依旧扭转"来回摆。
        """
        nav = make_nav()
        # 已到位, omega=0.10 < 0.15 → 到位
        _, _, arrived = nav.drive_to(
            (0.0, 0.0, 0.0), np.array([0.0, 0.0]), 0.0, omega=0.10)
        self.assertTrue(arrived)
        # omega=0.20 > 0.15 → 未到位 (还在转)
        _, _, arrived = nav.drive_to(
            (0.0, 0.0, 0.0), np.array([0.0, 0.0]), 0.0, omega=0.20)
        self.assertFalse(arrived)


class TestResetHeadingState(unittest.TestCase):
    """目标切换时重置迟滞/滤波状态 (防跨步骤串扰, 回归 2026-08-07)。"""

    def test_reset_clears_turning_and_omega_f(self) -> None:
        nav = make_nav()
        # 进入纯旋转 → _turning=True, 并积累 omega_f
        nav.drive_to((0.0, 1.0, YAW_NORTH), np.array([0.0, 0.0]), 0.0,
                     omega=1.0)
        self.assertTrue(nav._turning)
        self.assertGreater(nav.omega_f, 0.0)
        # 新目标切换 → 重置
        nav.reset_heading_state()
        self.assertFalse(nav._turning)
        self.assertEqual(nav.omega_f, 0.0)
        self.assertFalse(nav._in_arrival)

    def test_new_target_not_stuck_in_turning(self) -> None:
        """串扰回归: 上一目标 |ye| 停在迟滞带内, 新目标小幅纠偏不得纯旋转。"""
        nav = make_nav()
        # 上一目标: 大 ye 进纯旋转, 然后 ye 停到 0.10 (迟滞带内, 不复位)
        nav.drive_to((0.0, 1.0, YAW_NORTH), np.array([0.0, 0.0]), 0.0)
        nav.drive_to((1.0, 0.10, YAW_NORTH), np.array([0.0, 0.0]), 0.0)
        self.assertTrue(nav._turning)      # 仍 True (迟滞带)
        # 模拟 step_action 目标切换: 新目标 ye≈0.05, 先 reset
        nav.reset_heading_state()
        nav.drive_to((1.0, 0.05, YAW_NORTH), np.array([0.0, 0.0]), 0.0)
        self.assertFalse(nav._turning)     # 不再被旧状态困住
        self.assertGreater(nav.des_lin, 0.0)   # 前进而非纯旋转

    def test_cruise_speed_used_at_distance(self) -> None:
        """巡航段: 远距离不超 CRUISE_SPEED, 近距按 2*CRUISE*dist 线性减速。"""
        # 显式 cfg 不缩放 → 放宽 max_lin 上限, 让推导巡航不被限幅
        nav = make_nav(max_lin=10.0, max_lin_acc=10.0)
        # 最终 yaw = 对点方向 (0): 无预修正干扰, 纯前进
        nav.drive_to((5.0, 0.0, 0.0), np.array([0.0, 0.0]), 0.0)
        self.assertEqual(nav.des_lin, CRUISE_SPEED)
        # 近距 0.30m: 2*CRUISE*0.30 = 0.697 < CRUISE → 线性减速生效
        nav.drive_to((0.30, 0.0, 0.0), np.array([0.0, 0.0]), 0.0)
        self.assertAlmostEqual(nav.des_lin, 2.0 * CRUISE_SPEED * 0.30)


class TestYawPreBlend(unittest.TestCase):
    """到达前 yaw 预修正: 前进阶段平滑过渡到最终 yaw, 省去到位后旋转。"""

    def test_far_no_blend(self) -> None:
        """远距离 (dist ≥ YAW_BLEND_DIST): 纯对点, 不预修正。"""
        nav = make_nav()
        # 目标 (2,0) 方向 0, 最终 yaw π/2 (差 90°); dist=2 > 1.0 → w=0
        nav.drive_to((2.0, 0.0, YAW_NORTH), np.array([0.0, 0.0]), 0.0)
        self.assertAlmostEqual(nav.des_ang, 0.0)   # ye = ye_point = 0

    def test_near_blend_linear(self) -> None:
        """近距离: ye = ye_point + w·yaw_off 线性过渡
        (w = (YAW_BLEND_DIST-dist)/(YAW_BLEND_DIST-YAW_CONVERGE_DIST))。"""
        # 放宽角速度上限, 避免插值命令被 max_ang=1.2 限幅
        nav = make_nav(max_ang=10.0)
        # 目标 (0.25,0) 方向 0, 最终 yaw = 0.5 rad; dist=0.25 →
        # w = (0.5-0.25)/(0.5-0.2) = 0.833
        ye_point = 0.0
        yaw_off = 0.5
        nav.drive_to((0.25, 0.0, 0.5), np.array([0.0, 0.0]), 0.0)
        w = (YAW_BLEND_DIST - 0.25) / (YAW_BLEND_DIST - YAW_CONVERGE_DIST)
        ye = ye_point + w * yaw_off
        self.assertAlmostEqual(nav.des_ang, 2.0 * SPEED * ye)

    def test_blend_wrap_same_side(self) -> None:
        """yaw_off 经 2π 归一化到同侧 (防插值绕远)。"""
        nav = make_nav()
        # 对点方向 0, 最终 yaw 从 6.0 rad 归一化到同侧: 差 = wrap(6.0-0)
        # = 6.0-2π = -0.283 (而非 +6.0 绕远); dist=0.25 → w=0.833
        yaw_off = 6.0 - 2.0 * math.pi          # ≈ -0.283
        nav.drive_to((0.25, 0.0, 6.0), np.array([0.0, 0.0]), 0.0)
        w = (YAW_BLEND_DIST - 0.25) / (YAW_BLEND_DIST - YAW_CONVERGE_DIST)
        ye = w * yaw_off
        self.assertAlmostEqual(nav.des_ang, 2.0 * SPEED * ye)

    def test_large_off_no_blend(self) -> None:
        """差 ≥90° (目标点在最终朝向后方): 保持旧"先对点后转"行为。"""
        nav = make_nav()
        # 对点方向 0, 最终 yaw = 2.0 rad (≈115°): 不插值
        nav.drive_to((0.5, 0.0, 2.0), np.array([0.0, 0.0]), 0.0)
        self.assertAlmostEqual(nav.des_ang, 2.0 * SPEED * 0.0)  # ye = ye_point

    def test_arrival_uses_final_yaw(self) -> None:
        """到位判定仍用最终 yaw (预修正只影响前进段输出)。"""
        nav = make_nav()
        # 已到位但 yaw 偏差 0.1 > yaw_tol → 未到位, 走 yaw 纠偏分支
        _, _, arrived = nav.drive_to(
            (0.0, 0.0, 0.1), np.array([0.0, 0.0]), 0.0)
        self.assertFalse(arrived)
        self.assertAlmostEqual(nav.des_ang, 1.6 * SPEED * 0.1)

    def test_blend_clipped_no_standstill(self) -> None:
        """限幅回归 (2026-08-07): ≥80° 大角差插值 ye 不超 ±60°。

        曾无上限: yaw_off 接近 90° 时 ye 被插值拉到 ~90°, cos(ye)≈0 →
        fwd 归零 → 原地猛转 ("末尾扭动一下") + 到位后 lock 再转回。
        线速解耦后 60° 限幅仅对 ≥80° 生效 (残余角由到位分支低速转完)。
        """
        # 放宽线速/角速度上限, 排除其他限幅干扰
        nav = make_nav(max_lin=10.0, max_lin_acc=10.0, max_ang=10.0)
        # 对点方向 0, 最终 yaw 1.4 rad (~80.2° ≥ 80° 限幅阈值), dist=0.1m
        # → w=clip(0.4/0.3)=1.0; ye=clip(1.4, ±π/3)=π/3 (触发限幅)
        nav.drive_to((0.1, 0.0, 1.4), np.array([0.0, 0.0]), 0.0)
        # 插值被限幅: ye = clip(1.0*1.4, ±π/3) = π/3;
        # dist=0.1 < YAW_EXTEND_DIST → 再乘延伸点衰减
        self.assertAlmostEqual(
            nav.des_ang, 2.0 * SPEED * YAW_BLEND_MAX * (0.1 / YAW_EXTEND_DIST))
        # 线速用对点方向 (ye_point=0): cos=1, 满速近距斜率 — 不原地扭
        self.assertAlmostEqual(nav.des_lin, 2.0 * CRUISE_SPEED * 0.1)

    def test_blend_under_max_not_clipped(self) -> None:
        """yaw_off 在限幅内 (如 0.5 rad): 正常线性插值, 不受影响。"""
        nav = make_nav(max_ang=10.0)
        nav.drive_to((0.25, 0.0, 0.5), np.array([0.0, 0.0]), 0.0)
        w = (YAW_BLEND_DIST - 0.25) / (YAW_BLEND_DIST - YAW_CONVERGE_DIST)
        ye = w * 0.5          # w=0.833, yaw_off=0.5
        self.assertAlmostEqual(nav.des_ang, 2.0 * SPEED * ye)

    def test_fwd_uncoupled_from_blend(self) -> None:
        """解耦回归 (2026-08-07): 插值只影响方向, 线速只用对点方向。

        曾用插值 ye 算 cos: 短行程全程进入插值区, cos(ye) 衰减压线速
        → 行程更慢 → 插值权重更大 → 正反馈蠕动 ("前进途中多次减速").
        """
        nav = make_nav(max_lin=10.0, max_lin_acc=10.0, max_ang=10.0)
        # 对点方向 0, 最终 yaw 1.0 rad (<80° 不限幅), dist=0.2m
        # → w=clip(0.3/0.3)=1.0, 插值 ye=1.0 (若耦合会压线速; 解耦后满速)
        nav.drive_to((0.2, 0.0, 1.0), np.array([0.0, 0.0]), 0.0)
        self.assertAlmostEqual(nav.des_ang, 2.0 * SPEED * 1.0)   # 插值生效
        self.assertAlmostEqual(nav.des_lin, 2.0 * CRUISE_SPEED * 0.2)  # 满速

    def test_converges_before_arrival(self) -> None:
        """插值在 YAW_CONVERGE_DIST 内 100% 收敛 (到达时朝向已到位)。

        旧公式 w=1-dist/0.5: 到位判定 (pos_tol=0.06) 时 w≈0.88 有残余
        → 到位分支猛转 ("末尾扭动"); 新公式 dist≤0.20 即 w=1 无残余。
        近距 (dist<YAW_EXTEND_DIST) 再叠加延伸点衰减: 参考点渐变为
        机器人正前方, 到达时不再猛转。
        """
        nav = make_nav(max_ang=10.0)
        # dist=0.10 < YAW_CONVERGE_DIST → w=1: ye 完全转到最终 yaw;
        # 再乘延伸点衰减 0.10/YAW_EXTEND_DIST
        nav.drive_to((0.10, 0.0, 0.5), np.array([0.0, 0.0]), 0.0)
        self.assertAlmostEqual(
            nav.des_ang, 2.0 * SPEED * 0.5 * (0.10 / YAW_EXTEND_DIST))

    def test_wide_blend_not_clipped_below_80(self) -> None:
        """60°~80° 大角差完全转到位 (限幅放宽, 到达无残余猛转)。

        如 task2 step10 对点-最终差 ~62°: 旧限幅 60° 截断残余 → 到位后
        猛转再纠回; 放宽后插值全程生效, 到达时朝向已到位。
        dist=0.1 < YAW_EXTEND_DIST → 再乘延伸点衰减 (到达瞬间无转向)。
        """
        nav = make_nav(max_ang=10.0)
        # yaw_off=1.2 rad (68.8°) < YAW_BLEND_UNLIMITED: 不被截断
        nav.drive_to((0.1, 0.0, 1.2), np.array([0.0, 0.0]), 0.0)
        self.assertAlmostEqual(
            nav.des_ang, 2.0 * SPEED * 1.2 * (0.1 / YAW_EXTEND_DIST))


class TestNearExtendPoint(unittest.TestCase):
    """近距偏行修正参考延伸点 (2026-08-13)。

    dist < YAW_EXTEND_DIST (0.15 m) 时, 偏行目标从"目标点"线性过渡到
    "机器人正前方延伸点" (沿当前朝向, 偏行误差恒 0) — 距离误差可忽略,
    到达时线/角速度自然归零, 不再靠转向修正横向偏差。
    """

    def test_far_no_fade(self) -> None:
        """dist ≥ YAW_EXTEND_DIST: 不衰减 (原偏行修正不变)。"""
        nav = make_nav(max_ang=10.0)
        # 目标 (0.20, 0.02): dist=0.201 > 0.15, 最终 yaw = 对点方向
        ye_point = math.atan2(0.02, 0.20)
        nav.drive_to((0.20, 0.02, ye_point), np.array([0.0, 0.0]), 0.0)
        self.assertAlmostEqual(nav.des_ang, 2.0 * SPEED * ye_point)

    def test_near_fades_linear(self) -> None:
        """dist < YAW_EXTEND_DIST: ye 乘 dist/0.15 线性衰减到 0。"""
        nav = make_nav(max_ang=10.0)
        # 目标 (0.10, 0.03): dist=hypot(0.10,0.03)=0.1044, ye_point=atan2(0.03,0.10);
        # 最终 yaw = 对点方向 (yaw_off=0, 无预修正干扰)
        ye_point = math.atan2(0.03, 0.10)
        nav.drive_to((0.10, 0.03, ye_point), np.array([0.0, 0.0]), 0.0)
        dist = math.hypot(0.10, 0.03)
        self.assertAlmostEqual(
            nav.des_ang, 2.0 * SPEED * ye_point * (dist / YAW_EXTEND_DIST))

    def test_approaching_zero_no_correction(self) -> None:
        """dist→pos_tol 上沿: 衰减后命令接近 0 (到达即停不转)。"""
        nav = make_nav(max_ang=10.0)
        # 目标 (0.07, 0.02): dist=hypot(0.07,0.02)=0.0728 > pos_tol 0.06 (仍前进分支)
        ye_point = math.atan2(0.02, 0.07)
        nav.drive_to((0.07, 0.02, ye_point), np.array([0.0, 0.0]), 0.0)
        dist = math.hypot(0.07, 0.02)
        self.assertAlmostEqual(
            nav.des_ang, 2.0 * SPEED * ye_point * (dist / YAW_EXTEND_DIST))
        # 衰减后命令小于不衰减值, 且方向一致 (不反向)
        self.assertLess(nav.des_ang, 2.0 * SPEED * ye_point)
        self.assertGreater(nav.des_ang, 0.0)

    def test_line_speed_untouched(self) -> None:
        """线速只用对点方向 cos(ye_point), 不受延伸点衰减影响。"""
        nav = make_nav(max_lin=10.0, max_lin_acc=10.0, max_ang=10.0)
        ye_point = math.atan2(0.02, 0.10)
        nav.drive_to((0.10, 0.02, ye_point), np.array([0.0, 0.0]), 0.0)
        dist = math.hypot(0.10, 0.02)
        self.assertAlmostEqual(
            nav.des_lin, 2.0 * CRUISE_SPEED * dist * math.cos(ye_point))

    def test_overshoot_detect_uses_raw_ye_point(self) -> None:
        """过冲检测/迟滞判定仍用原始 ye_point (衰减不干扰判完成)。"""
        nav = make_nav()
        # 接近到 0.10m (目标在前方, 正常前进不完成)
        nav.drive_to((0.0, 0.0, 0.0), np.array([0.0, -0.10]), YAW_NORTH)
        self.assertFalse(nav._overshot)
        # 越过目标: 目标在身后 → 判据 2 判完成 (与衰减无关)
        _, _, arrived = nav.drive_to(
            (0.0, 0.0, 0.0), np.array([0.0, 0.11]), YAW_NORTH)
        self.assertTrue(arrived)

    def test_near_no_pure_turn(self) -> None:
        """近距 (dist < YAW_EXTEND_DIST) 不进入纯旋转。

        曾近距横向偏差使 |ye_point|>TURN_ON 时触发纯旋转 → 线速归零 +
        原地猛转 ("前进已停止时的错误旋转"); 现由前进分支 ye 衰减自然
        过渡, 过冲检测兜底判完成。
        """
        nav = make_nav(max_ang=10.0)
        # 目标 (0.12, 0.05): dist=0.13 < 0.15, ye_point=atan2(0.05,0.12)
        # ≈0.395 > TURN_ON (17°) — 旧逻辑会进纯旋转
        nav.drive_to((0.12, 0.05, math.atan2(0.05, 0.12)),
                     np.array([0.0, 0.0]), 0.0)
        self.assertFalse(nav._turning)          # 不进纯旋转
        self.assertGreater(nav.des_lin, 0.0)    # 继续前进 (不原地转)

    def test_near_exits_turning(self) -> None:
        """近距强制退出已置位的纯旋转状态 (防原地转身)。"""
        nav = make_nav(max_ang=10.0)
        # 远处大 ye 进纯旋转
        nav.drive_to((0.0, 1.0, YAW_NORTH), np.array([0.0, 0.0]), 0.0)
        self.assertTrue(nav._turning)
        # 近距 (模拟转到目标侧面): dist < 0.15 → 退出纯旋转, 走前进分支
        nav.drive_to((0.10, 0.04, math.atan2(0.04, 0.10)),
                     np.array([0.0, 0.0]), 0.0)
        self.assertFalse(nav._turning)
        self.assertGreater(nav.des_lin, 0.0)

    def test_far_large_yaw_still_turns(self) -> None:
        """远处 (dist ≥ YAW_EXTEND_DIST) 大偏航仍进纯旋转 (不受影响)。"""
        nav = make_nav()
        nav.drive_to((0.0, 1.0, YAW_NORTH), np.array([0.0, 0.0]), 0.0)
        self.assertTrue(nav._turning)
        self.assertEqual(nav.des_lin, 0.0)      # 纯旋转: 线速 0


class TestArrivalSettle(unittest.TestCase):
    """到位段平稳化 (2026-08-07): 清前进转弯残留 + 限速防过冲反向。

    现象: move_forward 结束\"错误偏转后纠正\" — ① 前进转弯 omega_f 残留
    让 PD 阻尼项反相 (到位瞬间反向微扭); ② 满速刹停滑行过冲 ~20° 使
    ye 反号 → 大幅\"先错偏转再纠正回\"。
    """

    def test_arrival_first_frame_resets_omega_f(self) -> None:
        """前进转弯残留 (omega_f>阈值) 在进入到位段首帧清零。"""
        nav = make_nav(max_ang=10.0)
        # 前进段持续大 omega (边走边转) → omega_f 收敛到 ~2.0
        for _ in range(10):
            nav.drive_to((1.0, 0.0, 0.0), np.array([0.0, 0.0]), 0.0,
                         omega=2.0)
        self.assertGreater(nav.omega_f, ARRIVAL_OMEGA_F_RESET)
        # 进入到位段: 首帧清零, 阻尼项不再反相
        nav.drive_to((0.0, 0.0, 0.0), np.array([0.0, 0.0]), 0.0)
        self.assertEqual(nav.omega_f, 0.0)

    def test_arrival_small_omega_f_kept(self) -> None:
        """旋转衰减期残留 (≤阈值) 保留: 阻尼帮停, 不清零。"""
        nav = make_nav(max_ang=10.0)
        # 到位段首帧 omega=0.3 → 滤波后 0.12 < 0.5, 保留
        nav.drive_to((0.0, 0.0, 0.0), np.array([0.0, 0.0]), 0.0,
                     omega=0.3)
        self.assertGreater(nav.omega_f, 0.0)

    def test_arrival_ang_limited(self) -> None:
        """到位分支角速度限幅 ARRIVAL_MAX_ANG (防满速猛转+滑行过冲)。"""
        nav = make_nav()
        # ye=0.5: 1.6*SPEED*0.5=2.0 > ARRIVAL_MAX_ANG → 限幅
        nav.drive_to((0.0, 0.0, 0.5), np.array([0.0, 0.0]), 0.0)
        self.assertAlmostEqual(nav.des_ang, ARRIVAL_MAX_ANG)

    def test_arrival_ang_same_sign_as_ye(self) -> None:
        """首帧 omega_f=0 → 命令与 ye 同号 (无阻尼反相微扭)。"""
        nav = make_nav()
        nav.drive_to((0.0, 0.0, 0.2), np.array([0.0, 0.0]), 0.0)
        self.assertGreater(nav.des_ang, 0.0)

    def test_arrival_omega_tol_regression(self) -> None:
        """回归: 到位判定仍用原始 omega (清零不影响判定)。"""
        nav = make_nav()
        # omega=0.20 > OMEGA_TOL → 未到位 (还在转)
        _, _, arrived = nav.drive_to(
            (0.0, 0.0, 0.0), np.array([0.0, 0.0]), 0.0, omega=0.20)
        self.assertFalse(arrived)
        # omega=0.10 ≤ OMEGA_TOL → 到位
        _, _, arrived = nav.drive_to(
            (0.0, 0.0, 0.0), np.array([0.0, 0.0]), 0.0, omega=0.10)
        self.assertTrue(arrived)


class TestArrivalNoYawCorrect(unittest.TestCase):
    """move_forward 到位段跳过 yaw 修正 (correct_yaw=False)。

    move_forward: 位置到位 + omega 收敛即判完成, 不转回目标 yaw
    (锁停稳后的朝向, 由后续 rotate / move_arm 接管); rotate 仍用
    默认 True (精调)。
    """

    def test_arrives_immediately_at_pos(self) -> None:
        """位置到位 + omega 收敛才完成。

        曾位置到位即判完成 — 完成瞬间 omega 残留时锁"滑行中间态"朝向,
        停稳后 idle 纠偏转回 = "停止后错误旋转"; 现等 omega ≤ OMEGA_TOL
        收敛再完成, 锁真正停稳后的朝向。
        """
        nav = make_nav()
        # omega=0.5 > OMEGA_TOL: 未完成, 输出纯角速度阻尼刹车 (无方向修正)
        _, _, arrived = nav.drive_to(
            (0.0, 0.0, YAW_NORTH), np.array([0.0, 0.0]), 0.0,
            omega=0.5, correct_yaw=False)
        self.assertFalse(arrived)
        self.assertEqual(nav.des_lin, 0.0)          # 无前进
        self.assertLess(nav.des_ang, 0.0)           # 反向阻尼刹车
        # omega 收敛 (≤ OMEGA_TOL): 完成, 命令归零
        _, _, arrived = nav.drive_to(
            (0.0, 0.0, YAW_NORTH), np.array([0.0, 0.0]), 0.0,
            omega=0.10, correct_yaw=False)
        self.assertTrue(arrived)
        self.assertEqual(nav.des_lin, 0.0)
        self.assertEqual(nav.des_ang, 0.0)

    def test_far_away_still_navigates(self) -> None:
        """前进段不受影响: 未到位前照常输出线/角速度期望。"""
        nav = make_nav()
        _, _, arrived = nav.drive_to(
            (1.0, 0.0, YAW_NORTH), np.array([0.0, 0.0]), 0.0,
            correct_yaw=False)
        self.assertFalse(arrived)
        # 对点方向 0 (yaw_off≥90° 不插值) → 纯前进
        self.assertGreater(nav.des_lin, 0.0)
        self.assertEqual(nav.des_ang, 0.0)

    def test_rotate_still_corrects(self) -> None:
        """默认 correct_yaw=True 保留到位段 yaw 修正 (rotate 依赖)。"""
        nav = make_nav()
        # 已到位但 yaw 偏差 0.5 > yaw_tol → 未到位, 走 yaw 纠偏分支
        _, _, arrived = nav.drive_to(
            (0.0, 0.0, 0.5), np.array([0.0, 0.0]), 0.0)
        self.assertFalse(arrived)
        # 模拟旋转收敛: 偏差 0.02 < yaw_tol 且 omega ≤ 死区 → 到位
        _, _, arrived = nav.drive_to(
            (0.0, 0.0, 0.5), np.array([0.0, 0.0]), 0.48, omega=0.05)
        self.assertTrue(arrived)


class TestDriveReverse(unittest.TestCase):
    """真倒车闭环 (与 TestDriveTo 对称, NavController 底盘控制统一)。"""

    def test_not_arrived_backward(self) -> None:
        """未走满: 负线速直退 (REVERSE_LIN), 超过 max_lin 被限幅。"""
        nav = make_nav()
        start = np.array([0.0, 0.0])
        lin, ang, arrived = nav.drive_reverse(
            start, 0.3, 0.0, np.array([0.0, 0.1]), 0.0)
        self.assertFalse(arrived)
        self.assertAlmostEqual(nav.des_lin, -min(REVERSE_LIN, nav.max_lin))
        self.assertEqual(nav.des_ang, 0.0)          # 朝向一致不纠偏
        self.assertEqual((lin, ang), (0.0, 0.0))    # 返回当前 (斜坡前) 速度

    def test_not_arrived_yaw_correction(self) -> None:
        """朝向偏了: 角速度纠偏, 线速仍为负 (不转身)。"""
        nav = make_nav()
        start = np.array([0.0, 0.0])
        _, _, arrived = nav.drive_reverse(
            start, 0.3, 0.0, np.array([0.0, 0.1]), -0.05)
        self.assertFalse(arrived)
        # ye = yaw - base_yaw = 0 - (-0.05) = +0.05 → 正纠偏 (增益乘 SPEED)
        self.assertAlmostEqual(nav.des_ang, 1.5 * SPEED * 0.05)

    def test_arrived_when_moved_enough(self) -> None:
        """里程计闭环: 位移 ≥ dist 即停, 请求方据此清除。"""
        nav = make_nav()
        start = np.array([0.0, 0.0])
        lin, ang, arrived = nav.drive_reverse(
            start, 0.3, 0.0, np.array([-0.0, -0.3]), 0.0)
        self.assertTrue(arrived)
        self.assertEqual((lin, ang), (0.0, 0.0))   # 停住


class TestOvershootDetect(unittest.TestCase):
    """过冲/掠过目标检测 (2026-08-11 v1 + v2)。

    现象: move_forward 到达判定是帧采样, 机器人越过/掠过目标点后 dist
    短暂回到 0.06~0.2m, 目标在身后 (ye_point≈±π) → 触发 _turning 纯
    旋转转身, 走回后再冲过头 → 反复循环 (160031 日志 TIMEOUT skip)。

    v1 修复 (leaving 判据) 只覆盖"过冲瞬间速度足够大"的场景: 近距线速
    低时每帧 dist 增量 <0.02m, 同帧 _turning 已抢先把线速归 0 → leaving
    永不满足。v2 改为置位型 _overshot 双判据:
      判据 1 (快速): 正在远离 + 曾接近 + 对点偏航超 TURN_ON
      判据 2 (兜底): 曾接近 + 目标在身后 (|ye|>π/2) + 仍近 (<0.5m)
    置位后同目标期间每帧直接判完成停车; 完成时锁目标朝向 (面向目标)。
    """

    def test_passed_target_behind_done(self) -> None:
        """越过目标: 曾接近到 0.10m, 滑行到 0.13m (目标在正后方) → 完成。"""
        nav = make_nav()
        # 接近过程 (目标在前方, 正常前进不完成)
        nav.drive_to((0.0, 0.0, 0.0), np.array([0.0, -1.0]), YAW_NORTH)
        _, _, arrived = nav.drive_to(
            (0.0, 0.0, 0.0), np.array([0.0, -0.10]), YAW_NORTH)
        self.assertFalse(arrived)
        # 越过: yaw=π/2 朝 +y, 目标在原点 = 正后方 → 该帧判完成且命令归零
        lin, ang, arrived = nav.drive_to(
            (0.0, 0.0, 0.0), np.array([0.0, 0.13]), YAW_NORTH)
        self.assertTrue(arrived)
        self.assertEqual(lin, 0.0)
        self.assertEqual(ang, 0.0)
        # 不再进入纯旋转分支
        self.assertFalse(nav._turning)
        self.assertTrue(nav._overshot)

    def test_turning_loop_breaks_after_glance(self) -> None:
        """核心回归: 增量不足 0.02m + 目标已身后 → 判据 2 兜底判完成。

        v1 失败场景: 0.10→0.11 (增量 0.01 < LEAVE_EPS) 不满足 leaving,
        同帧 |ye|≈π 触发 _turning 转身, 转身中 dist 不变 → leaving 永不
        满足 → 转身循环。v2 判据 2 (|ye|>π/2 且 dist<0.5) 直接判完成。
        """
        nav = make_nav()
        nav.drive_to((0.0, 0.0, 0.0), np.array([0.0, -0.10]), YAW_NORTH)
        _, _, arrived = nav.drive_to(
            (0.0, 0.0, 0.0), np.array([0.0, 0.11]), YAW_NORTH)
        self.assertTrue(arrived)
        self.assertTrue(nav._overshot)

    def test_overshot_persists_while_turning(self) -> None:
        """置位后保持: 转身中 dist 不变/远离时仍每帧判完成 (防循环)。"""
        nav = make_nav()
        # 判据 2 置位 (0.10 → 0.11 身后)
        nav.drive_to((0.0, 0.0, 0.0), np.array([0.0, -0.10]), YAW_NORTH)
        nav.drive_to((0.0, 0.0, 0.0), np.array([0.0, 0.11]), YAW_NORTH)
        self.assertTrue(nav._overshot)
        # 转身中: 位置不变, 角度在转 (目标方位角 - yaw 变化) → 仍判完成
        _, _, arrived = nav.drive_to(
            (0.0, 0.0, 0.0), np.array([0.0, 0.11]), 0.5)
        self.assertTrue(arrived)
        self.assertEqual(nav.des_lin, 0.0)
        self.assertEqual(nav.des_ang, 0.0)
        # 转身到一半: 继续完成 (不重新走回)
        _, _, arrived = nav.drive_to(
            (0.0, 0.0, 0.0), np.array([0.0, 0.30]), -1.2)
        self.assertTrue(arrived)

    def test_overshot_waits_omega_convergence(self) -> None:
        """过冲判完成前等 omega 收敛。

        曾过冲置位立即判完成 → 锁"转弯中间态"朝向 (过冲瞬间可能正在
        转身/侧掠修正中) → 停稳后 idle 纠偏转回 = 错误旋转; 现 omega
        > OMEGA_TOL 时输出纯阻尼刹车不判完成, 收敛后才完成。
        """
        nav = make_nav()
        nav.drive_to((0.0, 0.0, 0.0), np.array([0.0, -0.10]), YAW_NORTH)
        # 过冲 + omega=0.5 (还在转): 未完成, 输出阻尼刹车
        _, _, arrived = nav.drive_to(
            (0.0, 0.0, 0.0), np.array([0.0, 0.11]), YAW_NORTH, omega=0.5)
        self.assertFalse(arrived)
        self.assertEqual(nav.des_lin, 0.0)
        self.assertLess(nav.des_ang, 0.0)
        # omega 收敛 (≤ OMEGA_TOL): 判完成
        _, _, arrived = nav.drive_to(
            (0.0, 0.0, 0.0), np.array([0.0, 0.11]), YAW_NORTH, omega=0.10)
        self.assertTrue(arrived)

    def test_initially_behind_still_turns(self) -> None:
        """初始背对目标 (从未接近, _min_dist 大): 仍走纯旋转, 不误判。"""
        nav = make_nav()
        # 目标 (0,0), 机器人 (2.0,0), yaw=0 朝 +x → 目标在正后方
        _, _, arrived = nav.drive_to(
            (0.0, 0.0, 0.0), np.array([2.0, 0.0]), 0.0)
        self.assertFalse(arrived)
        self.assertTrue(nav._turning)          # 正常触发转身分支
        self.assertFalse(nav._overshot)

    def test_glance_overshoot_60deg(self) -> None:
        """侧掠 67.6° (超 TURN_ON 且 leaving 满足) → 判据 1 判完成。

        v1 的 BACK_ANGLE=114.6° 太窄, 侧掠 17°~114.6° 不判完成照样转身;
        v2 判据 1 用 TURN_ON (17°) 即可判完成。
        """
        nav = make_nav()
        nav.drive_to((0.0, 0.0, 0.0), np.array([0.0, -0.10]), YAW_NORTH)
        # 掠过: (0.13, 0.06) 距原点 0.143, 目标方位角 atan2(-0.06,-0.13)
        # = -2.71 rad, 与 yaw=π/2 差 -4.28 → wrap 到 +2.00 rad (>TURN_ON,
        # 目标在身后 114.6°), 且 0.143 > 0.10+0.02 → 判据 1 判完成
        lin, ang, arrived = nav.drive_to(
            (0.0, 0.0, 0.0), np.array([0.13, 0.06]), YAW_NORTH)
        self.assertTrue(arrived)
        self.assertEqual(lin, 0.0)
        self.assertEqual(ang, 0.0)

    def test_reset_heading_state_resets_overshot(self) -> None:
        """目标切换 (reset_heading_state) 重置最接近距离与过冲标志。"""
        nav = make_nav()
        nav.drive_to((0.0, 0.0, 0.0), np.array([0.0, -0.10]), YAW_NORTH)
        nav.drive_to((0.0, 0.0, 0.0), np.array([0.0, 0.11]), YAW_NORTH)
        self.assertTrue(nav._overshot)
        nav.reset_heading_state()
        self.assertEqual(nav._min_dist, float("inf"))
        self.assertFalse(nav._overshot)

    def test_odom_jitter_target_front_normal(self) -> None:
        """接近中 odom 抖动 (dist 微增) 但目标在前方 → 不触发。"""
        nav = make_nav()
        nav.drive_to((0.0, 0.0, 0.0), np.array([0.30, 0.0]), 0.0)
        # 抖动: 0.30 → 0.33 (仍满足 leaving, 但目标在前方 ye≈0)
        _, _, arrived = nav.drive_to((0.0, 0.0, 0.0), np.array([0.33, 0.0]), 0.0)
        self.assertFalse(arrived)
        self.assertFalse(nav._overshot)

    def test_leaving_eps_filters_odom_noise(self) -> None:
        """离开增量 ≤ OVERSHOOT_LEAVE_EPS 不触发判据 1 (滤 odom 噪声)。"""
        nav = make_nav()
        nav.drive_to((0.0, 0.0, 0.0), np.array([0.0, -0.10]), YAW_NORTH)
        # 抖动: 0.10 → 0.11 (增量 0.01 < 0.02), 但目标在前方 (ye 小)
        _, _, arrived = nav.drive_to(
            (0.0, 0.0, 0.0), np.array([0.0, -0.11]), YAW_NORTH)
        self.assertFalse(arrived)
        self.assertFalse(nav._overshot)

    def test_side_overshoot_completes(self) -> None:
        """侧掠过 (目标在侧后 >TURN_ON): 判据 1/2 同样判完成。"""
        nav = make_nav()
        nav.drive_to((0.0, 0.0, 0.0), np.array([0.0, -0.10]), YAW_NORTH)
        # 掠过: (0.10, 0.08) 距原点 0.128, 目标方位角 atan2(-0.08, -0.10)
        # = -2.47 rad, 与 yaw=π/2 差 -4.04 → wrap 到 +2.24 rad (>TURN_ON,
        # 目标在身后), 且 0.128 > 0.10+0.02 → 判完成
        lin, ang, arrived = nav.drive_to(
            (0.0, 0.0, 0.0), np.array([0.10, 0.08]), YAW_NORTH)
        self.assertTrue(arrived)
        self.assertEqual(lin, 0.0)
        self.assertEqual(ang, 0.0)


if __name__ == "__main__":
    unittest.main()
