"""test_sequence.py — control/sequence.py 单元测试。

验证 state_sequence.yaml 驱动的步骤执行器:
  - yaml 加载 / 步骤校验
  - trigger / enter_step / step_done / next 推进
  - perceive 步骤完成判定 (_targets)
  - settle 延迟 / timeout 强制推进
  - eval 表达式字段解析
"""
from __future__ import annotations

import math
import tempfile
import time
import types
import unittest
from pathlib import Path

import numpy as np

import control.manipulation as MaNip
import control.sequence as seq_mod
from control import pathfinding as Pf
from control.sequence import SequenceRunner, _resolve
from core.constants import SEQUENCE, SPEED

#: 项目根 (SEQUENCE 相对路径的解析基准)
ROOT = Path(__file__).resolve().parent.parent

#: 最小测试序列 (2 任务; 键与真实 yaml 一致: task0 / step 0 起始)
MINI_YAML = """
task0:
  0: {manip: perceive, target: 'target_body(0)'}
  1: {manip: move_forward, target: 'target_body(0)', offset: [0.0, -0.7], yaw: pi/2}
  2: {manip: hoist, target: shelf(1), offset_z: 0.06}

task1:
  0: {manip: raise_head_slide}
  1: {manip: rotate, target: endzone(), offset: [0.0, 0.0]}
  2: {manip: lower, settle: 0.5}
"""


class FakeArms:
    def __init__(self):
        self.fail_arms = set()      # 指定失败臂 → ik_arm 返回 None

    def to_base(self, p, xy, yaw):
        return np.asarray(p, float)

    def ik_arm(self, target, arm, rot, q_meas):
        if arm in self.fail_arms:
            return None
        return np.arange(6, dtype=float)

    def move_slide(self, *a):
        pass


class FakeNav:
    def __init__(self):
        self.cur_lin = 0.0
        self.cur_ang = 0.0
        self.des_lin = 0.0
        self.des_ang = 0.0
        self.max_lin = 0.45 * SPEED      # step_action idle 分支限幅引用
        self.max_ang = 1.2 * SPEED

    def drive_to(self, *a, **kw):
        return 0.0, 0.0, True

    def reset_heading_state(self):
        pass

    def drive_reverse(self, start_xy, dist, yaw, base_xy, base_yaw, omega=0.0):
        # 模拟真倒车闭环: 位移 ≥ dist 即停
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
    def publish(self, tc):
        pass

    def set_target(self, tc):
        pass

    def arms_done(self, tc, robot=None):
        return True

    def slide_head_done(self, tc, robot=None):
        # 模拟: 滑台/头已到位 (双臂误差不参与此判定)
        return True


class FakeRobot:
    def __init__(self, instructions=None):
        self.tc = np.zeros(19)
        self.base_xy = np.array([0.0, 1.0])
        self.base_yaw = math.pi / 2
        self.larm_meas = self.rarm_meas = np.zeros(6)
        self.arms, self.nav, self.pub = FakeArms(), FakeNav(), FakePub()
        self.nav_target = None
        self._lock_yaw = None
        self.reverse_req = None
        self.nav_done = True
        self.nav_pos_tol = 0.06
        self.held_center = None
        self._targets = {}
        self._perceive_color = ""
        # 模拟裁判指令 (target_body 由指令提供, 无固定布局回退)
        self._instructions = instructions if instructions is not None else [
            {"task": 1, "target_body": "box_pink",
             "place_world": [-2.63, 0.778, 0.403], "place_type": "shelf_point"}] * 3
        self.percep = type("P", (), {
            "lock": lambda *a: True, "box_world": np.array([1.0, 2.0, 0.9])})()
        self._debug = True
        # 注册场地/指令函数 (与 robot.py 相同, 见 control/pathfinding.py)
        Pf.register(self)


def make_runner(robot=None, yaml_text=MINI_YAML):
    robot = robot or FakeRobot()
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fp:
        fp.write(yaml_text)
        path = fp.name
    return SequenceRunner(robot, path), robot, path


class TestLoad(unittest.TestCase):
    def test_load_mini(self):
        seq, _, path = make_runner()
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        self.assertEqual(len(seq.tasks), 2)
        self.assertEqual(len(seq.tasks[0]), 3)
        self.assertEqual(seq.tasks[0][0].manip, "perceive")

    def test_unknown_manip(self):
        bad = "task0:\n  0: {manip: fly_away}\n"
        with self.assertRaises(ValueError):
            make_runner(yaml_text=bad)

    def test_unknown_field(self):
        bad = "task0:\n  0: {manip: lower, bogus: 1}\n"
        with self.assertRaises(ValueError):
            make_runner(yaml_text=bad)

    def test_missing_manip(self):
        bad = "task0:\n  0: {target: a}\n"
        with self.assertRaises(ValueError):
            make_runner(yaml_text=bad)


class TestSequenceConstant(unittest.TestCase):
    """验证 core.constants.SEQUENCE 决定默认序列文件。"""

    def test_default_path_aliases_constant(self):
        # DEFAULT_SEQUENCE_PATH 必须与 SEQUENCE 绑定同一对象 (同一文件)
        self.assertIs(seq_mod.DEFAULT_SEQUENCE_PATH, SEQUENCE)

    def test_constant_file_exists(self):
        self.assertTrue((ROOT / SEQUENCE).is_file(),
                        f"SEQUENCE 指向的文件不存在: {SEQUENCE}")

    def test_constant_file_loads(self):
        # 默认序列文件可被 SequenceRunner 直接加载 (不依赖 cwd)
        seq = SequenceRunner(FakeRobot(), path=str(ROOT / SEQUENCE))
        self.assertGreater(len(seq.tasks), 0)
        self.assertGreater(len(seq.tasks[0]), 0)

    def test_switch_constant_loads_speed_variant(self):
        # 切换 SEQUENCE 为其他 yaml → 加载不同序列 (文件存在即可加载)
        alt = ROOT / "state_sequence_speed1.yaml"
        if not alt.is_file():
            self.skipTest(f"缺少可选序列文件: {alt}")
        seq = SequenceRunner(FakeRobot(), path=str(alt))
        self.assertGreater(len(seq.tasks), 0)


class TestDrive(unittest.TestCase):
    def test_full_advance(self):
        seq, robot, path = make_runner()
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))

        # task0 step0 perceive: 进入后 update 锁定
        # (target_body(0) 从模拟指令获取 → 'box_pink')
        self.assertTrue(seq.trigger())
        seq.enter_step()
        seq.update()
        self.assertIn("box_pink", robot._targets)
        self.assertTrue(seq.step_done())

        # task0 step1 move_forward
        seq.next()
        self.assertTrue(seq.trigger())
        seq.enter_step()
        self.assertEqual(seq.current.manip, "move_forward")
        self.assertIsNotNone(robot.nav_target)
        MaNip.step_action(robot)          # 模拟主循环每帧驱动
        self.assertTrue(seq.step_done())

        # task0 step2 hoist (eval 表达式 shelf(1))
        seq.next()
        self.assertTrue(seq.trigger())
        seq.enter_step()
        self.assertEqual(seq.current.manip, "hoist")

        # task1
        seq.next()
        self.assertEqual(seq.task_idx, 1)
        self.assertEqual(seq.step_idx, 0)
        self.assertTrue(seq.trigger())
        seq.enter_step()
        self.assertEqual(seq.current.manip, "raise_head_slide")

    def test_all_done(self):
        seq, robot, path = make_runner()
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        seq.task_idx = len(seq.tasks)       # 直接跳到末尾
        self.assertTrue(seq.all_done)


class TestCompletion(unittest.TestCase):
    def test_settle_delay(self):
        seq, robot, path = make_runner()
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        # 跳到 task1 step2 (lower, settle=0.5)
        seq.task_idx = 1
        seq.step_idx = 2
        self.assertTrue(seq.trigger())
        seq.enter_step()
        # 动作已完成但 settle 未到 → 未完成
        self.assertFalse(seq.step_done())
        # 模拟等待
        seq.current.t0 = time.monotonic() - 0.6
        self.assertTrue(seq.step_done())

    def test_timeout(self):
        seq, robot, path = make_runner(yaml_text="task0:\n  0: {manip: lower, timeout: 2}\n")
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        self.assertTrue(seq.trigger())
        seq.enter_step()
        seq.current.t0 = time.monotonic() - 3.0
        self.assertTrue(seq.step_done())    # 超时强制推进

    def test_perceive_not_locked(self):
        class NoLockRobot(FakeRobot):
            def __init__(self):
                super().__init__()
                self.percep = type("P", (), {
                    "lock": lambda *a: False,
                    "box_world": None})()
        seq, robot, path = make_runner(robot=NoLockRobot())
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        self.assertTrue(seq.trigger())
        seq.enter_step()
        seq.update()                        # 扫描, 不锁定
        self.assertFalse(seq.step_done())

    def test_nav_step_ignores_arm_error(self):
        """导航步骤只判 nav_done: 双臂被惯性推偏 (arms_done=False) 不阻塞推进。

        真机回归: task0 step12 move_forward 期间左臂 lerr 增大到 0.12 rad
        不收敛 → 旧逻辑 actions_done 恒 False → 卡满超时。导航步骤语义 =
        底盘到位; 双臂姿态由后续 move_arm 重新求解拉回。
        """
        class ArmsErrPub(FakePub):
            def arms_done(self, tc, robot=None):
                return False                 # 双臂永远"未收敛"

        class NavRobot(FakeRobot):
            def __init__(self):
                super().__init__()
                self.pub = ArmsErrPub()

        seq, robot, path = make_runner(robot=NavRobot())
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        # task0 step1 = move_forward (nav_done=True); target_body(0) → 'box_pink'
        robot._targets["box_pink"] = np.array([1.0, 2.0, 0.9])
        seq.task_idx = 0
        seq.step_idx = 1
        self.assertTrue(seq.trigger())
        seq.enter_step()
        self.assertEqual(seq.current.manip, "move_forward")
        self.assertFalse(seq.step_done())    # 进入时 nav_done 被置 False
        MaNip.step_action(robot)             # 模拟主循环: drive_to → nav_done=True
        self.assertTrue(seq.step_done())     # nav_done=True 即完成 (双臂未收敛)

    def test_nav_step_waits_nav(self):
        """导航步骤 nav_done=False 时未完成 (底盘确实没到位)。"""
        class NavNotDone(FakeRobot):
            def __init__(self):
                super().__init__()
                self.nav_done = False

        seq, robot, path = make_runner(robot=NavNotDone())
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        robot._targets["box_pink"] = np.array([1.0, 2.0, 0.9])
        seq.task_idx = 0
        seq.step_idx = 1                     # move_forward
        self.assertTrue(seq.trigger())
        seq.enter_step()
        self.assertFalse(seq.step_done())
        robot.nav_done = True
        self.assertTrue(seq.step_done())

    def test_rotate_waits_yaw_converge(self):
        """rotate 步骤 nav_done 后还需 yaw 收敛到 _lock_yaw (0.005 rad)。

        真机回归: drive_to 的 yaw_tol=0.03 rad → 与到位值差 0.003 即判
        到位 → 步骤 0.04s 跳过, 渲染上朝向偏几度。收紧到死区级收敛。
        """
        seq, robot, path = make_runner()
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        # task1 step1 = rotate (MINI_YAML: rotate endzone)
        seq.task_idx = 1
        seq.step_idx = 1
        self.assertTrue(seq.trigger())
        seq.enter_step()
        self.assertEqual(seq.current.manip, "rotate")
        # 模拟 step_action: drive_to 到位 → nav_done=True, _lock_yaw 设置
        robot.nav_done = True
        robot._lock_yaw = float(robot.nav_target[2])
        # 但 yaw 还没真正转到 (差 > 0.005) → 未完成, 继续微转
        robot.base_yaw = robot._lock_yaw - 0.02
        self.assertFalse(seq.step_done())
        # yaw 收敛到死区级 → 完成
        robot.base_yaw = robot._lock_yaw
        self.assertTrue(seq.step_done())

    def test_slide_head_step_ignores_arm_error(self):
        """hoist/lower/raise_head_slide 只查滑台+头收敛, 跳过双臂误差。

        真机回归: hoist 期间双臂被箱子重力推离目标 (lerr 0.08 缓慢降到
        0.056) → 旧逻辑 actions_done 恒 False → 磨满超时。这些步骤不
        操作双臂, 双臂姿态由后续 move_arm 重新 IK 拉回。
        """
        class ArmsErrPub(FakePub):
            def arms_done(self, tc, robot=None):
                return False                 # 双臂永远"未收敛"

        class SlideRobot(FakeRobot):
            def __init__(self):
                super().__init__()
                self.pub = ArmsErrPub()      # slide_head_done 仍返回 True

        seq, robot, path = make_runner(robot=SlideRobot())
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        # task0 step2 = hoist (无 settle)
        seq.task_idx = 0
        seq.step_idx = 2
        self.assertTrue(seq.trigger())
        seq.enter_step()
        self.assertEqual(seq.current.manip, "hoist")
        self.assertTrue(seq.step_done())     # 滑台/头到位即完成 (双臂未收敛)

    def test_slide_head_step_waits_slide(self):
        """纯滑台步骤: 滑台未到位时未完成 (插值/实测未收敛)。"""
        class SlideNotDonePub(FakePub):
            def slide_head_done(self, tc, robot=None):
                return False                 # 滑台还在移动

        class SlideRobot(FakeRobot):
            def __init__(self):
                super().__init__()
                self.pub = SlideNotDonePub()

        seq, robot, path = make_runner(robot=SlideRobot())
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        seq.task_idx = 0
        seq.step_idx = 2                     # hoist
        self.assertTrue(seq.trigger())
        seq.enter_step()
        self.assertFalse(seq.step_done())
        # 滑台到位后完成
        robot.pub = FakePub()
        self.assertTrue(seq.step_done())


class TestResolve(unittest.TestCase):
    def test_resolve_expr(self):
        r = FakeRobot()
        self.assertEqual(_resolve(r, "pi/2"), math.pi / 2)
        self.assertEqual(_resolve(r, "np.array([1,2,3]).tolist()"), [1, 2, 3])

    def test_resolve_list_expr(self):
        """列表元素级表达式 (raw_rot: [pi/4+pi/2, 0, pi/2+pi/4])。"""
        r = FakeRobot()
        v = _resolve(r, ["pi/4+pi/2", 0, "pi/2+pi/4"])
        self.assertAlmostEqual(v[0], 3 * math.pi / 4)
        self.assertEqual(v[1], 0)
        self.assertAlmostEqual(v[2], 3 * math.pi / 4)

    def test_resolve_literal(self):
        r = FakeRobot()
        self.assertEqual(_resolve(r, "pink_box"), "pink_box")
        self.assertEqual(_resolve(r, 0.5), 0.5)
        self.assertEqual(_resolve(r, [1.0, 2.0]), [1.0, 2.0])


SMOLVLA_YAML = """
task0:
  0: {manip: smolvla, ckpt: ckpt/smolvla_arm/checkpoints/last,
      task: "Pick up the box in front", timeout: 90}
"""


class FakeSmolVLARunner:
    """Fake runner (不加载 lerobot): 记录调用序列 + 可编程 done。"""

    def __init__(self, robot):
        self.robot = robot
        self.calls = []            # start / tick / stop / done / preload
        self.done_ret = False
        self.last_kwargs = None
        self.preload_kwargs = None

    def start(self, ckpt="", task="", cfg_path=None):
        self.calls.append("start")
        self.last_kwargs = {"ckpt": ckpt, "task": task,
                            "cfg_path": cfg_path}

    def preload(self, ckpt="", task="", cfg_path=None):
        self.calls.append("preload")
        self.preload_kwargs = {"ckpt": ckpt, "task": task,
                               "cfg_path": cfg_path}

    def tick(self):
        self.calls.append("tick")

    def done(self):
        self.calls.append("done")
        return self.done_ret

    def stop(self):
        self.calls.append("stop")


class FailingSmolVLARunner(FakeSmolVLARunner):
    """模拟旧镜像 (无 lerobot): start 抛异常。"""

    def start(self, ckpt="", task="", cfg_path=None):
        raise RuntimeError("no lerobot in this image")


def make_smolvla_runner(robot=None, fail_start=False):
    """构造 smolvla 步骤的 SequenceRunner, patch SmolVLARunner 为 fake。

    返回 (seq, robot, path, patcher); 调用方负责 addCleanup(patcher.stop)。
    """
    from unittest import mock

    cls = FailingSmolVLARunner if fail_start else FakeSmolVLARunner
    patcher = mock.patch(
        "policy.smolvla.policy.SmolVLARunner", cls)
    patcher.start()
    seq, robot, path = make_runner(robot=robot, yaml_text=SMOLVLA_YAML)
    return seq, robot, path, patcher


class TestSmolvlaStep(unittest.TestCase):
    def test_load_accepts_smolvla(self):
        """smolvla 步骤合法加载 (字段校验放行 ckpt/task/cfg)。"""
        seq, _, path, patcher = make_smolvla_runner()
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        self.addCleanup(patcher.stop)
        self.assertEqual(seq.current.manip, "smolvla")
        self.assertEqual(seq.current.timeout, 90.0)

    def test_enter_starts_runner_with_kwargs(self):
        seq, _, path, patcher = make_smolvla_runner()
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        self.addCleanup(patcher.stop)
        self.assertTrue(seq.trigger())
        seq.enter_step()
        runner = seq._smolvla_runner_inst
        self.assertIsInstance(runner, FakeSmolVLARunner)
        # __init__ 已异步预加载 (preload 先于 start)
        self.assertEqual(runner.calls, ["preload", "start"])
        self.assertEqual(runner.last_kwargs["ckpt"],
                         "ckpt/smolvla_arm/checkpoints/last")
        self.assertEqual(runner.last_kwargs["task"],
                         "Pick up the box in front")

    def test_update_ticks_and_done_uses_runner(self):
        seq, _, path, patcher = make_smolvla_runner()
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        self.addCleanup(patcher.stop)
        self.assertTrue(seq.trigger())
        seq.enter_step()
        seq.update()
        self.assertEqual(seq._smolvla_runner_inst.calls,
                         ["preload", "start", "tick"])
        self.assertFalse(seq.step_done())
        seq._smolvla_runner_inst.done_ret = True
        self.assertTrue(seq.step_done())

    def test_next_stops_runner(self):
        seq, _, path, patcher = make_smolvla_runner()
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        self.addCleanup(patcher.stop)
        self.assertTrue(seq.trigger())
        seq.enter_step()
        seq.next()
        self.assertIn("stop", seq._smolvla_runner_inst.calls)

    def test_start_failure_falls_back_to_timeout(self):
        """旧镜像无 lerobot: start 失败不抛, 步骤由超时兜底推进。"""
        seq, _, path, patcher = make_smolvla_runner(fail_start=True)
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        self.addCleanup(patcher.stop)
        self.assertTrue(seq.trigger())
        seq.enter_step()                     # 不抛异常
        seq.update()                         # tick 空转不炸
        self.assertFalse(seq.step_done())    # 未超时
        seq.current.t0 = time.monotonic() - 91.0
        self.assertTrue(seq.step_done())     # 超时强推


ACT_YAML = """
task0:
  0: {manip: act, ckpt: ckpt/act_pick/checkpoints/last, timeout: 90}
"""


class FakeACTRunner:
    """Fake ACT runner (不加载 lerobot): 记录调用序列 + 可编程 done。"""

    def __init__(self, robot):
        self.robot = robot
        self.calls = []            # start / tick / stop / done / preload
        self.done_ret = False
        self.last_kwargs = None
        self.preload_kwargs = None

    def start(self, ckpt="", cfg_path=None):
        self.calls.append("start")
        self.last_kwargs = {"ckpt": ckpt, "cfg_path": cfg_path}

    def preload(self, ckpt="", cfg_path=None):
        self.calls.append("preload")
        self.preload_kwargs = {"ckpt": ckpt, "cfg_path": cfg_path}

    def tick(self):
        self.calls.append("tick")

    def done(self):
        self.calls.append("done")
        return self.done_ret

    def stop(self):
        self.calls.append("stop")


class FailingACTRunner(FakeACTRunner):
    """模拟旧镜像 (无 lerobot / ckpt 缺失): start 抛异常。"""

    def start(self, ckpt="", cfg_path=None):
        raise RuntimeError("no lerobot in this image")


def make_act_runner(robot=None, fail_start=False):
    """构造 act 步骤的 SequenceRunner, patch ACTRunner 为 fake。

    返回 (seq, robot, path, patcher); 调用方负责 addCleanup(patcher.stop)。
    """
    from unittest import mock

    cls = FailingACTRunner if fail_start else FakeACTRunner
    patcher = mock.patch("policy.act.policy.ACTRunner", cls)
    patcher.start()
    seq, robot, path = make_runner(robot=robot, yaml_text=ACT_YAML)
    return seq, robot, path, patcher


class TestActStep(unittest.TestCase):
    def test_load_accepts_act(self):
        """act 步骤合法加载 (字段校验放行 ckpt/cfg)。"""
        seq, _, path, patcher = make_act_runner()
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        self.addCleanup(patcher.stop)
        self.assertEqual(seq.current.manip, "act")
        self.assertEqual(seq.current.timeout, 90.0)

    def test_enter_starts_runner_with_kwargs(self):
        """enter 传参: 仅 ckpt/cfg, 无 task (与 smolvla 差异)。"""
        seq, _, path, patcher = make_act_runner()
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        self.addCleanup(patcher.stop)
        self.assertTrue(seq.trigger())
        seq.enter_step()
        runner = seq._act_runner_inst
        self.assertIsInstance(runner, FakeACTRunner)
        # __init__ 已异步预加载 (preload 先于 start)
        self.assertEqual(runner.calls, ["preload", "start"])
        self.assertEqual(runner.last_kwargs["ckpt"],
                         "ckpt/act_pick/checkpoints/last")
        self.assertEqual(runner.last_kwargs["cfg_path"], None)

    def test_update_ticks_and_done_uses_runner(self):
        seq, _, path, patcher = make_act_runner()
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        self.addCleanup(patcher.stop)
        self.assertTrue(seq.trigger())
        seq.enter_step()
        seq.update()
        self.assertEqual(seq._act_runner_inst.calls,
                         ["preload", "start", "tick"])
        self.assertFalse(seq.step_done())
        seq._act_runner_inst.done_ret = True
        self.assertTrue(seq.step_done())

    def test_next_stops_runner(self):
        seq, _, path, patcher = make_act_runner()
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        self.addCleanup(patcher.stop)
        self.assertTrue(seq.trigger())
        seq.enter_step()
        seq.next()
        self.assertIn("stop", seq._act_runner_inst.calls)

    def test_start_failure_falls_back_to_timeout(self):
        """act_put 未训练/ckpt 缺失: start 失败不抛, 超时兜底推进。"""
        seq, _, path, patcher = make_act_runner(fail_start=True)
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        self.addCleanup(patcher.stop)
        self.assertTrue(seq.trigger())
        seq.enter_step()                     # 不抛异常
        seq.update()                         # tick 空转不炸
        self.assertFalse(seq.step_done())    # 未超时
        seq.current.t0 = time.monotonic() - 91.0
        self.assertTrue(seq.step_done())     # 超时强推


#: 多 act 步骤序列 (pick → lower → put; task1 复用 pick)
ACT_TWO_YAML = """
task0:
  0: {manip: act, ckpt: ckpt/act_pick/checkpoints/last, timeout: 90}
  1: {manip: lower}
  2: {manip: act, ckpt: ckpt/act_put/checkpoints/last, timeout: 90}

task1:
  0: {manip: act, ckpt: ckpt/act_pick/checkpoints/last, timeout: 90}
"""


class TestPolicyPreload(unittest.TestCase):
    """policy 权重异步预加载 (sequence 调度层)。"""

    def _act_seq(self, yaml_text=ACT_TWO_YAML):
        from unittest import mock

        patcher = mock.patch("policy.act.policy.ACTRunner", FakeACTRunner)
        patcher.start()
        seq, robot, path = make_runner(yaml_text=yaml_text)
        return seq, path, patcher

    def _smolvla_seq(self, yaml_text):
        from unittest import mock

        patcher = mock.patch("policy.smolvla.policy.SmolVLARunner",
                             FakeSmolVLARunner)
        patcher.start()
        seq, robot, path = make_runner(yaml_text=yaml_text)
        return seq, path, patcher

    def test_init_preloads_first_policy(self):
        """序列加载即预加载第一个 policy 步骤权重。"""
        seq, path, patcher = self._act_seq()
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        self.addCleanup(patcher.stop)
        runner = seq._act_runner_inst
        self.assertIsNotNone(runner)
        self.assertEqual(runner.preload_kwargs["ckpt"],
                         "ckpt/act_pick/checkpoints/last")

    def test_next_preloads_next_ckpt(self):
        """离开 act 步骤后预加载下一个不同 ckpt (前一个用完即加载)。"""
        seq, path, patcher = self._act_seq()
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        self.addCleanup(patcher.stop)
        # step0 act(pick) 离开 → 跳过中间 lower → 预加载 step2 act(put)
        seq.task_idx = 0
        seq.step_idx = 0
        seq.next()
        self.assertEqual(seq._act_runner_inst.preload_kwargs["ckpt"],
                         "ckpt/act_put/checkpoints/last")

    def test_next_task_boundary_preloads(self):
        """任务末尾离开 → 在下一任务中找 policy 步骤预加载。"""
        seq, path, patcher = self._act_seq()
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        self.addCleanup(patcher.stop)
        # 推进到 task0 step2 (act put) 离开 → task1 step0 (act pick)
        seq.task_idx = 0
        seq.step_idx = 2
        seq.next()
        self.assertEqual(seq.task_idx, 1)
        self.assertEqual(seq._act_runner_inst.preload_kwargs["ckpt"],
                         "ckpt/act_pick/checkpoints/last")

    def test_no_policy_remaining_skips(self):
        """后续无 policy 步骤 → 不创建 runner / 不触发。"""
        seq, _, path = make_runner()          # MINI_YAML 无 policy 步骤
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        self.assertFalse(hasattr(seq, "_act_runner_inst"))
        self.assertFalse(hasattr(seq, "_smolvla_runner_inst"))
        seq.next()
        self.assertFalse(hasattr(seq, "_act_runner_inst"))
        self.assertFalse(hasattr(seq, "_smolvla_runner_inst"))

    def test_preload_failure_does_not_block(self):
        """preload 抛异常 → next() 正常推进 (不影响状态机)。"""
        from unittest import mock

        class BadPreloadRunner(FakeACTRunner):
            def preload(self, ckpt="", cfg_path=None):
                raise RuntimeError("preload boom")

        patcher = mock.patch("policy.act.policy.ACTRunner",
                             BadPreloadRunner)
        patcher.start()
        seq, _, path = make_runner(yaml_text=ACT_TWO_YAML)
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        self.addCleanup(patcher.stop)
        seq.task_idx = 0
        seq.step_idx = 0
        seq.next()                            # 不抛异常
        self.assertEqual(seq.step_idx, 1)

    def test_smolvla_preload_carries_task(self):
        """smolvla 预加载携带语言指令 (进入步骤时直接复用)。"""
        yaml_text = """
task0:
  0: {manip: smolvla, ckpt: ckpt/smolvla_arm/checkpoints/last,
      task: "Pick up the box in front", timeout: 90}
  1: {manip: smolvla, ckpt: ckpt/smolvla_arm/checkpoints/last,
      task: "Put down the box in hand", timeout: 90}
"""
        seq, path, patcher = self._smolvla_seq(yaml_text)
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        self.addCleanup(patcher.stop)
        runner = seq._smolvla_runner_inst
        self.assertEqual(runner.preload_kwargs["ckpt"],
                         "ckpt/smolvla_arm/checkpoints/last")
        self.assertEqual(runner.preload_kwargs["task"],
                         "Pick up the box in front")
        # 同 ckpt 不同 task: sequence 仍触发 (runner 内部幂等去重)
        seq.task_idx = 0
        seq.step_idx = 0
        seq.next()
        self.assertEqual(
            len([c for c in runner.calls if c == "preload"]), 2)
        self.assertEqual(runner.preload_kwargs["task"],
                         "Put down the box in hand")


class TestReloadAbort(unittest.TestCase):
    """SequenceRunner.reload / abort (agent 多轮任务 / 中断)。"""

    def test_reload_same_path_resets(self):
        """reload 重读同一文件 → 运行态重置 (task0/step0 重新开始)。"""
        seq, robot, path = make_runner()
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        # 推进到 task1 step1
        seq.task_idx = 1
        seq.step_idx = 1
        seq.reload()
        self.assertEqual(seq.task_idx, 0)
        self.assertEqual(seq.step_idx, 0)
        self.assertTrue(seq.new_step)
        self.assertEqual(len(seq.tasks), 2)
        self.assertFalse(seq.all_done)

    def test_reload_new_file(self):
        """reload 换新文件 (agent 渲染覆盖写后重载)。"""
        seq, robot, path = make_runner()
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        other_yaml = "task0:\n  0: {manip: raise_head_slide}\n"
        with tempfile.NamedTemporaryFile("w", suffix=".yaml",
                                         delete=False) as fp:
            fp.write(other_yaml)
            other = fp.name
        self.addCleanup(lambda: Path(other).unlink(missing_ok=True))
        seq.task_idx = 1
        seq.reload(other)
        self.assertEqual(len(seq.tasks), 1)
        self.assertEqual(seq.current.manip, "raise_head_slide")

    def test_reload_bad_file_keeps_old(self):
        """reload 坏文件 → 抛 ValueError 且原序列不变。"""
        seq, robot, path = make_runner()
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        with tempfile.NamedTemporaryFile("w", suffix=".yaml",
                                         delete=False) as fp:
            fp.write("task0:\n  0: {manip: fly_away}\n")   # 未知 manip
            bad = fp.name
        self.addCleanup(lambda: Path(bad).unlink(missing_ok=True))
        seq.task_idx = 1
        seq.step_idx = 1
        with self.assertRaises(ValueError):
            seq.reload(bad)
        # 原序列与原运行态保留
        self.assertEqual(len(seq.tasks), 2)
        self.assertEqual(seq.task_idx, 1)
        self.assertEqual(seq.step_idx, 1)

    def test_abort_clears_tasks(self):
        """abort → tasks 清空 → all_done=True (中断停下)。"""
        seq, robot, path = make_runner()
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        seq.task_idx = 0
        seq.step_idx = 0
        seq.abort()
        self.assertTrue(seq.all_done)
        self.assertEqual(len(seq.tasks), 0)
        # abort 后 reload 可恢复 (新任务)
        seq.reload(path)
        self.assertFalse(seq.all_done)
        self.assertEqual(len(seq.tasks), 2)


if __name__ == "__main__":
    unittest.main()
