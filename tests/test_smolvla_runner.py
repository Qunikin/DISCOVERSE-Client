"""test_smolvla_runner.py — policy/smolvla/policy.py 单元测试。

验证 SmolVLARunner 控制流 (不 spawn 真进程, 零 ROS/lerobot/torch 依赖):
  - start: 配置载入 / 子进程 spawn 与协议握手 (ready→start→loaded)
  - tick: 队空推理填队 / 逐帧写 tc (锁轮 + 冻结) / 动作收敛停止推理
  - done: 队列 + 收敛次数 + 双臂到位联合判定
  - stop/close: 恢复底盘保持 / 终止子进程
  - 图像: 订阅回调解码 (rgb8/bgr8) / 中心裁剪 640×480→480×480
  - _build_state: 26 维 (19 jq 含 wheel 0 + 3 base + 4 quat)
  - _build_body: n_cams × 480×480×3 uint8 定长体
"""
from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from policy.smolvla.policy import (
    SmolVLARunner,
    _crop_center,
    _resolve_ckpt,
)
from core.constants import IDX_GRIP_L, IDX_GRIP_R


# ═══════════════════════════════════════════════════════════════════════════════
# ── Fake 环境 (零 torch / lerobot / ROS 依赖) ─────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════


class FakeProc:
    """Fake 子进程通信: 记录消息 + 可编程响应。"""

    def __init__(self, chunk=None):
        self.chunk = np.full((4, 19), 0.3, float) if chunk is None \
            else np.asarray(chunk, float)
        self.sent = []            # (msg, body) 记录
        self._responses = []      # recv 队列
        self.closed = False
        self.started = False
        self.loaded = 0
        self.infer_calls = 0

    # 协议模拟: 收到 start → loaded; 收到 infer → action; ready 预置
    def recv(self):
        if self._responses:
            return self._responses.pop(0)
        # 默认响应: 按最近 send 的 cmd 生成
        if not self.sent:
            return {"status": "ready"}
        cmd = self.sent[-1][0].get("cmd")
        if cmd == "start":
            return {"status": "loaded", "chunk_size": 4}
        if cmd == "infer":
            return {"action": self.chunk.tolist()}
        return {"status": "stopped"}

    def send(self, msg, body=None):
        self.sent.append((msg, body))
        cmd = msg.get("cmd")
        if cmd == "start":
            self.started = True
        elif cmd == "infer":
            self.infer_calls += 1
            self._responses.append({"action": self.chunk.tolist()})
        elif cmd == "stop":
            self._responses.append({"status": "stopped"})

    def poll(self):
        return None

    def close(self):
        self.closed = True


class FakePub:
    def __init__(self):
        self.arms_ok = True

    def arms_done(self, tc, robot=None):
        return self.arms_ok


class FakeRobot:
    def __init__(self):
        self.tc = np.zeros(19)
        self.base_xy = np.array([1.0, 2.0])
        self.base_yaw = np.pi / 2
        self.slide_meas = 0.12
        self.head_meas = np.array([0.0, -0.4])
        self.larm_meas = np.zeros(6)
        self.rarm_meas = np.zeros(6)
        self.hold_base_position = False
        self.base_hold_target = None
        self.pub = FakePub()
        self.subs = []

    def create_subscription(self, msg_type, topic, cb, qos):
        self.subs.append((topic, cb))


class FakeImage:
    def __init__(self, h=480, w=640, enc="rgb8", fill=128):
        self.height = h
        self.width = w
        self.encoding = enc
        self.data = np.full((h, w, 3), fill, np.uint8).tobytes()


def _write_cfg(tmp: Path, **overrides) -> str:
    cfg = {
        "ckpt": "ckpt/smolvla_arm/checkpoints/last",
        "vlm_path": "ckpt/SmolVLM2-500M-Video-Instruct",
        "device": "cuda",
        "n_action_steps": 2,
        "cam_ids": [0, 1, 2],
        "cam_topics": {
            0: "/head_camera/color/image_raw",
            1: "/left_camera/color/image_raw",
            2: "/right_camera/color/image_raw",
        },
        "image_h": 480,
        "image_w": 480,
        "converge_tol": 0.10,
        "converge_min": 2,
        "min_exec_time": 0.0,   # 测试快路径 (时长判定专项测试另行验证)
        "max_exec_time": 5.0,
        "prefetch_level": 5,
    }
    cfg.update(overrides)
    import yaml

    path = tmp / "infer.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return str(path)


#: fake sensor_msgs.msg (无 ROS 环境单测用)
def _fake_sensor_msgs():
    msg_mod = types.ModuleType("sensor_msgs.msg")
    msg_mod.Image = type("Image", (), {})
    pkg_mod = types.ModuleType("sensor_msgs")
    pkg_mod.msg = msg_mod
    return {"sensor_msgs": pkg_mod, "sensor_msgs.msg": msg_mod}


# ═══════════════════════════════════════════════════════════════════════════════
# ── 测试 ───────────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════


class TestSmolVLARunner(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.robot = FakeRobot()
        self.cfg = _write_cfg(Path(self.tmp.name))
        fake_mods = _fake_sensor_msgs()
        self.mod_patch = patch.dict(sys.modules, fake_mods)
        self.mod_patch.start()
        self.addCleanup(self.mod_patch.stop)

    def _make_runner(self, chunk=None):
        proc = FakeProc(chunk=chunk)
        return self._make_runner_proc(proc)

    def _make_runner_proc(self, proc, cfg=None):
        # 模拟 hoist 后的命令值 (滑台/头目标): frozen = tc[2:5]
        self.robot.tc[2:5] = [0.12, 0.0, -0.4]
        runner = SmolVLARunner(self.robot, proc=proc)
        runner.start("ckpt/x", "Pick up the box in front",
                     cfg or self.cfg)
        # 注入三路图像: 推理线程 _wait_imgs 立即通过 (不触发 2s 超时)
        for cid in runner._cam_ids:
            runner._on_image(cid, FakeImage())
        return runner, proc

    def _wait_until(self, pred, timeout=5.0):
        """轮询等待异步推理线程满足条件 (推理是异步的)。"""
        import time
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if pred():
                return True
            time.sleep(0.02)
        return False

    def _wait_queue(self, runner, n=1, timeout=5.0):
        return self._wait_until(lambda: len(runner._queue) >= n, timeout)

    def _drive(self, runner, timeout=5.0):
        """驱动循环: tick 消费动作 + 唤醒推理, 直到 done()。

        异步推理 + prefetch 下 tick 只弹队首, 队列由推理线程填充;
        done() = 执行末端连续收敛 (通道1) / 时长兜底 (通道2)。
        """
        import time
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            runner.tick()
            if runner.done():
                return True
            time.sleep(0.02)
        return False

    # ── start ───────────────────────────────────────────────────────────

    def test_start_handshake_and_hold(self):
        runner, proc = self._make_runner()
        self.assertTrue(proc.started)
        start_msg = [m for m, _ in proc.sent if m["cmd"] == "start"][0]
        self.assertEqual(start_msg["ckpt"], str(Path("ckpt/x").resolve()))
        self.assertEqual(start_msg["task"], "Pick up the box in front")
        self.assertEqual(start_msg["n_cams"], 3)
        self.assertEqual(start_msg["img_h"], 480)
        self.assertEqual(start_msg["img_w"], 480)
        # 冻结滑台/头 = 进入时 tc 命令值 (对齐参考 target_control[2:5])
        np.testing.assert_allclose(runner._frozen, [0.12, 0.0, -0.4])
        self.assertTrue(self.robot.hold_base_position)
        np.testing.assert_allclose(self.robot.base_hold_target, [1.0, 2.0])
        self.assertEqual(runner._state, "running")

    def test_start_reuses_proc_same_ckpt(self):
        runner, proc = self._make_runner()
        with patch("policy.smolvla.policy.SmolVLAProc",
                   return_value=FakeProc()) as spawn:
            runner.start("ckpt/x", "Other task", self.cfg)
            spawn.assert_not_called()          # 同 ckpt 复用子进程
            self.assertEqual(runner._task, "Other task")
            runner.close()
            runner.start("ckpt/other", "Task", self.cfg)
            spawn.assert_called_once()         # close 后重建

    def test_start_failure_sets_failed_and_raises(self):
        class BadProc(FakeProc):
            def recv(self):
                if not self.sent:
                    return {"status": "ready"}
                return {"error": "load failed"}

        runner = SmolVLARunner(self.robot, proc=BadProc())
        with self.assertRaises(RuntimeError):
            runner.start("ckpt/x", "Pick", self.cfg)
        self.assertEqual(runner._state, "failed")
        self.assertTrue(runner.done())         # 失败 → 直接完成推进

    def test_start_resolves_ckpt_subdir(self):
        base = Path(self.tmp.name) / "last"
        (base / "pretrained_model").mkdir(parents=True)
        self.assertEqual(_resolve_ckpt(str(base)),
                         str(base / "pretrained_model"))

    # ── tick / 动作执行 (异步: 推理在线程中填队) ──────────────────────

    def test_tick_executes_queue_and_relocks(self):
        runner, proc = self._make_runner(chunk=np.full((4, 19), 0.5))
        # tick 唤醒推理线程 → 等队列 → 再 tick 消费队首
        runner.tick()
        self.assertTrue(self._wait_queue(runner, 1))
        self.assertGreaterEqual(proc.infer_calls, 1)
        runner.tick()
        np.testing.assert_allclose(self.robot.tc[5:], 0.5)
        np.testing.assert_allclose(self.robot.tc[0:2], 0.0)   # 锁轮
        # 冻结滑台/头: 命令值 (0.12, 0, -0.4)
        np.testing.assert_allclose(self.robot.tc[2:5], [0.12, 0.0, -0.4])
        # 队列持续消费, 低水位时推理线程自动续填 (prefetch)
        calls_before = proc.infer_calls
        for _ in range(4):
            runner.tick()
        self.assertTrue(self._wait_until(lambda: proc.infer_calls
                                         > calls_before))

    def test_convergence_then_done(self):
        """收敛即完成 (无 YOLO 判定): 执行末端连续收敛 → done。"""
        runner, proc = self._make_runner()
        with runner._lock:
            runner._infer_cnt = 2
        self.assertTrue(self._wait_until(
            lambda: runner._converge_cnt >= 2))
        self.assertTrue(runner.done())          # 收敛 → 直接完成

    def test_done_false_while_executing(self):
        runner, proc = self._make_runner()
        self.assertFalse(runner.done())        # 稳定次数未满足

    def test_done_converge_requires_min_exec_time(self):
        """收敛完成需执行时长 > min_exec_time (防初始误判)。"""
        import time
        self.cfg = _write_cfg(Path(self.tmp.name), min_exec_time=0.8,
                              converge_min=1)
        runner, proc = self._make_runner()
        self.assertTrue(self._wait_until(
            lambda: runner._converge_cnt >= 1))
        t0 = time.monotonic()
        self.assertFalse(runner.done())        # min_exec_time 内
        self.assertTrue(self._wait_until(runner.done, timeout=3.0))
        self.assertGreaterEqual(time.monotonic() - t0, 0.5)

    def test_done_max_exec_time_fallback(self):
        """通道2 兜底: 未收敛时超最长时长仍推进。"""
        self.cfg = _write_cfg(Path(self.tmp.name), min_exec_time=0.0,
                              max_exec_time=0.6, converge_min=99)
        runner, proc = self._make_runner()
        self.assertTrue(self._wait_until(runner.done, timeout=3.0))
        runner.close()

    def test_done_false_before_start(self):
        runner = SmolVLARunner(self.robot)
        self.assertFalse(runner.done())

    def test_infer_failure_marks_failed(self):
        class DeadProc(FakeProc):
            def send(self, msg, body=None):
                if msg.get("cmd") == "infer":
                    raise EOFError("proc exited")
                super().send(msg, body)

        runner = SmolVLARunner(self.robot, proc=DeadProc())
        runner.start("ckpt/x", "Pick", self.cfg)
        runner.tick()                            # 唤醒推理线程 → 失败
        self.assertTrue(self._wait_until(
            lambda: runner._state == "failed"))
        self.assertTrue(runner.done())
        self.assertIsNotNone(runner.error)       # 记录失败原因

    # ── stop / close ────────────────────────────────────────────────────

    def test_stop_restores_hold_and_clears(self):
        runner, proc = self._make_runner()
        runner.tick()
        runner.stop()
        self.assertFalse(self.robot.hold_base_position)
        self.assertEqual(runner._queue, [])
        self.assertEqual(runner._state, "idle")
        self.assertFalse(proc.closed)          # stop 保留子进程复用
        runner.tick()                          # idle 空转不炸

    def test_close_terminates_proc(self):
        runner, proc = self._make_runner()
        runner.close()
        self.assertTrue(proc.closed)

    # ── 图像 ────────────────────────────────────────────────────────────

    def test_on_image_decode_rgb8_and_bgr8(self):
        runner, proc = self._make_runner()
        runner._on_image(0, FakeImage(enc="rgb8", fill=10))
        np.testing.assert_allclose(runner._imgs[0][0, 0], [10, 10, 10])
        runner._on_image(1, FakeImage(enc="bgr8", fill=7))
        np.testing.assert_allclose(runner._imgs[1][0, 0], [7, 7, 7])
        # bgr8 特定通道: 验证翻转 (frombuffer 只读 → 先 copy)
        img = FakeImage(enc="bgr8", fill=0)
        arr = np.frombuffer(img.data, np.uint8).copy().reshape((480, 640, 3))
        arr[:, :, 0] = 1       # B
        arr[:, :, 2] = 3       # R
        img.data = arr.tobytes()
        runner._on_image(2, img)
        np.testing.assert_allclose(runner._imgs[2][0, 0], [3, 0, 1])

    def test_crop_center_480(self):
        img = np.zeros((480, 640, 3), np.uint8)
        img[:, 80:560, 0] = 99                     # 裁剪区标记
        crop = _crop_center(img, 480, 480)
        self.assertEqual(crop.shape, (480, 480, 3))
        np.testing.assert_allclose(crop[:, :, 0], 99)
        img2 = np.zeros((480, 480, 3), np.uint8)
        self.assertIs(_crop_center(img2, 480, 480), img2)

    # ── 观测组装 ────────────────────────────────────────────────────────

    def test_build_state_26dim(self):
        runner, proc = self._make_runner()
        state = runner._build_state()
        self.assertEqual(state.shape, (26,))
        np.testing.assert_allclose(state[0:2], 0.0)      # wheel
        self.assertAlmostEqual(state[2], 0.12)           # slide
        np.testing.assert_allclose(state[3:5], [0.0, -0.4])  # head
        # base: [1, 2, 0] + yaw=pi/2 → quat [cos(pi/4),0,0,sin(pi/4)]
        np.testing.assert_allclose(state[19:22], [1.0, 2.0, 0.0])
        half = np.pi / 4
        np.testing.assert_allclose(state[22:26],
                                   [np.cos(half), 0, 0, np.sin(half)])

    def test_build_state_grip_meas_prefers_jpos(self):
        """夹爪状态: 优先 jpos 实测 (0~1 量纲), 无反馈回退 tc 命令值。"""
        runner, proc = self._make_runner()
        # 停止推理线程填队覆盖 tc: 置 exhausted + 清队列
        with runner._lock:
            runner._exhausted = True
            runner._queue = []
        # 无 jpos → 回退 tc 命令值 (jq: grip_l=idx11, grip_r=idx18)
        self.robot.tc[IDX_GRIP_L] = 0.8
        self.robot.tc[IDX_GRIP_R] = 0.2
        state = runner._build_state()
        self.assertAlmostEqual(state[11], 0.8)     # grip_l 回退
        self.assertAlmostEqual(state[18], 0.2)     # grip_r 回退
        # 有 jpos → 实测值优先
        self.robot.jpos = {
            "left_arm_eef_gripper_joint": 0.3,
            "right_arm_eef_gripper_joint": 0.7,
        }
        state = runner._build_state()
        self.assertAlmostEqual(state[11], 0.3)
        self.assertAlmostEqual(state[18], 0.7)

    def test_done_min_exec_time_holds(self):
        """收敛完成需执行时长 > min_exec_time (防初始误判)。"""
        import time
        self.cfg = _write_cfg(Path(self.tmp.name), min_exec_time=0.8,
                              converge_min=1)
        runner, proc = self._make_runner()
        self.assertTrue(self._wait_until(
            lambda: runner._converge_cnt >= 1))
        t0 = time.monotonic()
        self.assertFalse(runner.done())        # min_exec_time 内
        self.assertTrue(self._wait_until(runner.done, timeout=3.0))
        self.assertGreaterEqual(time.monotonic() - t0, 0.5)

    def test_done_max_exec_time_fallback(self):
        """兜底: 未收敛时超最长时长仍推进。"""
        self.cfg = _write_cfg(Path(self.tmp.name), min_exec_time=0.0,
                              max_exec_time=0.6, converge_min=99)
        self.robot.jpos = {
            "left_arm_eef_gripper_joint": 0.1,
            "right_arm_eef_gripper_joint": 0.2,
        }
        runner, proc = self._make_runner()
        self.assertTrue(self._wait_until(runner.done, timeout=3.0))
        runner.close()

    def test_build_body_shape(self):
        runner, proc = self._make_runner()
        runner._on_image(0, FakeImage())
        runner._on_image(1, FakeImage())
        runner._on_image(2, FakeImage())
        body = runner._build_body()
        self.assertEqual(body.shape, (3, 480, 480, 3))
        self.assertEqual(body.dtype, np.uint8)
        # 无图兜底: 零帧不炸
        runner2 = SmolVLARunner(self.robot)
        runner2._cam_ids = [0]
        self.assertEqual(runner2._build_body().shape, (1, 480, 480, 3))

    def test_infer_sends_state_and_body(self):
        runner, proc = self._make_runner()
        runner._on_image(0, FakeImage(fill=7))
        runner.tick()
        self.assertTrue(self._wait_until(
            lambda: any(m.get("cmd") == "infer"
                        for m, _ in proc.sent)))
        msg, body = [x for x in proc.sent if x[0]["cmd"] == "infer"][-1]
        self.assertEqual(msg["cmd"], "infer")
        self.assertEqual(len(msg["state"]), 26)
        self.assertEqual(body.shape, (3, 480, 480, 3))

    def test_stop_joins_thread_and_restores_hold(self):
        """stop 停推理线程 + 恢复底盘保持 (子进程保留)。"""
        runner, proc = self._make_runner()
        runner.tick()
        self._wait_queue(runner)
        runner.stop()
        self.assertFalse(self.robot.hold_base_position)
        self.assertEqual(runner._queue, [])
        self.assertEqual(runner._state, "idle")
        self.assertFalse(proc.closed)          # stop 保留子进程复用
        self.assertIsNone(runner._infer_thread)  # 线程已 join
        runner.tick()                          # idle 空转不炸

    # ── 推理间隙冻结 (防动作拉回) ─────────────────────────────────────

    def test_tick_empty_queue_freezes_pose(self):
        """队空等待推理: 滑台/头冻结值 (目标连续不来回), 双臂实测,
        轮速 0。"""
        runner, proc = self._make_runner()
        # 停推理线程后恢复 running (无线程填队 → 队空状态可控)
        runner.stop()
        runner._state = "running"
        runner._queue = []
        # 注入反馈: 实测与 tc 目标不同 (真实 robot 中这些是查 jpos 的
        # property, FakeRobot 用实例变量模拟)
        self.robot.slide_meas = 0.30
        self.robot.head_meas = np.array([0.1, -0.2])
        self.robot.larm_meas = np.array([0.4 + i * 0.1 for i in range(6)])
        self.robot.rarm_meas = np.array([-0.4 - i * 0.1 for i in range(6)])
        self.robot.tc[:] = 0.5                 # 旧目标 (与实测不同)
        runner.tick()
        np.testing.assert_allclose(self.robot.tc[0:2], 0.0)      # 锁轮
        # 滑台/头: 冻结值 (进入时 tc 命令值), 非实测 — 目标连续不来回
        np.testing.assert_allclose(self.robot.tc[2:5], [0.12, 0.0, -0.4])
        np.testing.assert_allclose(
            self.robot.tc[5:11], [0.4 + i * 0.1 for i in range(6)])
        np.testing.assert_allclose(
            self.robot.tc[12:18], [-0.4 - i * 0.1 for i in range(6)])

    def test_tick_empty_queue_freeze_fallback_no_jpos(self):
        """无 jpos 反馈: 冻结写 meas 当前值 (真实 robot 回退 tc → 恒等),
        轮速锁定, 不异常。"""
        runner, proc = self._make_runner()
        runner.stop()
        runner._state = "running"
        runner._queue = []
        runner.tick()
        np.testing.assert_allclose(self.robot.tc[0:2], 0.0)      # 锁轮
        # meas 值被写入 (FakeRobot 实例变量即"当前值"; 真实回退 tc 恒等)
        self.assertAlmostEqual(self.robot.tc[2], self.robot.slide_meas)
        np.testing.assert_allclose(
            self.robot.tc[3:5], np.asarray(self.robot.head_meas, float))

    def test_convergence_uses_exec_end_not_chunk_end(self):
        """稳定计数用执行末端 (调用方传入), 非 chunk 末。"""
        chunk = np.zeros((4, 19), float)
        chunk[3] = 0.9                          # chunk 末大差
        chunk[1] = 0.05                         # 执行末端小差
        runner, proc = self._make_runner(chunk=chunk)
        # 直接驱动稳定计数 (单元级, 不依赖推理线程时序)
        runner._update_convergence_locked(chunk[1])   # 首轮不计数
        self.assertEqual(runner._converge_cnt, 0)
        runner._update_convergence_locked(chunk[1])   # 同值 → 稳定 +1
        self.assertEqual(runner._converge_cnt, 1)
        runner._update_convergence_locked(chunk[3])   # 大差 → 重置
        self.assertEqual(runner._converge_cnt, 0)

    def test_prefetch_splice_time_aligned(self):
        """拼接: 新队列 = chunk[elapsed:elapsed+n] — elapsed = 推理期间
        实际播完的步数 (触发时队列长 - 完成时剩余), 时间对齐 (单元级)。"""
        runner, proc = self._make_runner()      # n_action_steps=2
        chunk = np.zeros((30, 19), float)
        for i in range(30):
            chunk[i] = i * 0.1                   # 可辨识递增动作
        # 推理期间播完 3 步 (t0..t0+2) → 新队列从 chunk[3] 起
        spliced = runner._splice(chunk, elapsed=3)
        self.assertIsNotNone(spliced)
        self.assertEqual(len(spliced), 2)        # chunk[3:5]
        np.testing.assert_allclose(spliced[0][0], chunk[3][0])  # 0.3
        np.testing.assert_allclose(spliced[1][0], chunk[4][0])  # 0.4
        # 首轮 (队列空, 推理期间播 0 步) → 从 chunk[0] 起
        spliced0 = runner._splice(chunk, elapsed=0)
        self.assertIsNotNone(spliced0)
        np.testing.assert_allclose(spliced0[0][0], chunk[0][0])
        # 全过期: elapsed ≥ len(chunk) → None
        self.assertIsNone(runner._splice(chunk, elapsed=31))

    def test_splice_uses_elapsed_not_trigger_len(self):
        """集成 (prefetch 模式, 调试用): 预填 8 步时触发推理, 拼接从
        chunk[elapsed] 起 (elapsed=推理期间播完步数, 无 tick → 0),
        而非旧 bug 的 trigger_len=8 (跳过前 8 步动作 → 跳变)。"""
        import time

        cfg10 = _write_cfg(Path(self.tmp.name), prefetch_level=10,
                           n_action_steps=2)
        chunk = np.zeros((30, 19), float)
        for i in range(30):
            chunk[i] = i * 0.1
        runner, proc = self._make_runner_proc(FakeProc(chunk=chunk), cfg=cfg10)
        # 预填 8 步旧队列 (可辨识值): 8 ≤ prefetch_level=10 → 立即触发
        with runner._lock:
            runner._queue = [np.full(19, 0.5) for _ in range(8)]
        # 等待推理完成并覆盖队列 (无 tick 消费 → elapsed=0)
        self.assertTrue(self._wait_until(
            lambda: proc.infer_calls >= 2, timeout=2.0))
        with runner._lock:
            q = list(runner._queue)
        # 拼接 = chunk[elapsed=0 : 0+2] → 首步 0.0
        # 旧 bug: k=trigger_len=8 → chunk[8]=0.8 (跳过 8 步动作)
        self.assertEqual(len(q), 2)
        self.assertLess(float(q[0][0]), 0.8,
                        f"拼接起点错误: 首步={float(q[0][0])} (应 <0.8)")
        np.testing.assert_allclose(q[0][0], 0.0)
        runner.close()

    def test_sync_mode_infers_when_queue_empty(self):
        """同步模式 (prefetch_level=0, 默认): 队列有动作时不推理,
        队空才推理; 拼接 = chunk[0:n] 从头执行 (elapsed=0, 无跳变)。"""
        import time

        cfg0 = _write_cfg(Path(self.tmp.name), prefetch_level=0,
                          n_action_steps=2)
        chunk = np.zeros((30, 19), float)
        for i in range(30):
            chunk[i] = i * 0.1
        runner, proc = self._make_runner_proc(FakeProc(chunk=chunk), cfg=cfg0)
        # 首次: 队空 → 推理填队
        self.assertTrue(self._wait_until(lambda: proc.infer_calls >= 1))
        calls = proc.infer_calls
        # 队列有动作 (剩 1 步): 不触发推理
        runner.tick()
        time.sleep(0.2)
        self.assertEqual(proc.infer_calls, calls)
        # 消费完 → 队空 → 再推理; 拼接从头 (chunk[0]) — 与参考 select_action
        # 一致: 队列空才推理, 无拼接跳变
        runner.tick()
        self.assertTrue(self._wait_until(lambda: proc.infer_calls > calls))
        with runner._lock:
            q = list(runner._queue)
        np.testing.assert_allclose(q[0][0], 0.0)   # chunk[0] 从头执行
        runner.close()

    def test_convergence_exhausted_on_exec_end_match(self):
        """执行末端连续稳定 converge_min 次 → 收敛完成。"""
        chunk = np.zeros((4, 19), float)
        chunk[1] = 0.02                         # 执行末端小差
        chunk[3] = 0.9                          # chunk 末大差 (应被忽略)
        runner, proc = self._make_runner(chunk=chunk)
        self.assertTrue(self._drive(runner))     # 驱动至 done
        with runner._lock:
            self.assertGreaterEqual(runner._converge_cnt, 2)
        self.assertTrue(runner.done())


if __name__ == "__main__":
    unittest.main()
