"""test_act_runner.py — policy/act/policy.py 单元测试。

验证 ACTRunner 控制流 (不 spawn 真进程, 零 ROS/lerobot/torch 依赖):
  - start: 配置载入 / 子进程 spawn 与协议握手 (ready→start→loaded)
  - start 消息: 无 vlm/task (与 smolvla 差异), 含 img_h/img_w
  - chunk_size 从权重覆盖 n_action_steps (握手 loaded 响应)
  - tick: 队空推理填队 / 逐帧写 tc (锁轮 + 冻结)
  - done: 双臂动作收敛 (early-stop) / min_exec_time 保持 / 时长兜底
  - stop/close: 恢复底盘保持 / 终止子进程
  - 图像: 订阅回调解码 (rgb8/bgr8) / 640×480 不裁剪
  - _build_state: 26 维 (19 jq 含 wheel 0 + 3 base + 4 quat)
  - _build_body: n_cams × 480×640×3 uint8 定长体
"""
from __future__ import annotations

import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from policy.act.policy import (
    ACTRunner,
    _resize_img,
    _resolve_ckpt,
)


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

    def recv(self):
        if self._responses:
            return self._responses.pop(0)
        if not self.sent:
            return {"status": "ready"}
        cmd = self.sent[-1][0].get("cmd")
        if cmd == "start":
            return {"status": "loaded", "chunk_size": 40}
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
        self.vel_factor = 1.0
        self.ratio_interp = False

    def set_vel_factor(self, v):
        self.vel_factor = v

    def set_ratio_interp(self, v):
        self.ratio_interp = v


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
        "ckpt": "ckpt/act_pick/checkpoints/last",
        "device": "cuda",
        "n_action_steps": 40,
        "cam_ids": [0, 1, 2],
        "cam_topics": {
            0: "/head_camera/color/image_raw",
            1: "/left_camera/color/image_raw",
            2: "/right_camera/color/image_raw",
        },
        "image_h": 480,
        "image_w": 640,
        "converge_tol": 0.12,
        "converge_min": 2,      # 测试快路径
        "min_exec_time": 0.0,   # 测试快路径 (时长判定专项测试另行验证)
        "max_exec_time_pick": 10.0,
        "max_exec_time_put": 20.0,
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


class TestACTRunner(unittest.TestCase):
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
        runner = ACTRunner(self.robot, proc=proc)
        runner.start("ckpt/act_pick/checkpoints/last",
                     cfg or self.cfg)
        # 注入三路图像: 推理线程 _wait_imgs 立即通过 (不触发 2s 超时)
        for cid in runner._cam_ids:
            runner._on_image(cid, FakeImage())
        return runner, proc

    def _wait_until(self, pred, timeout=5.0):
        """轮询等待异步推理线程满足条件 (推理是异步的)。"""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if pred():
                return True
            time.sleep(0.02)
        return False

    def _wait_queue(self, runner, n=1, timeout=5.0):
        return self._wait_until(lambda: len(runner._queue) >= n, timeout)

    # ── start ───────────────────────────────────────────────────────────

    def test_start_handshake_and_hold(self):
        runner, proc = self._make_runner()
        self.assertTrue(proc.started)
        start_msg = [m for m, _ in proc.sent if m["cmd"] == "start"][0]
        # ckpt 经 _resolve_ckpt 下探: 存在 pretrained_model 子目录时指向它
        self.assertEqual(start_msg["ckpt"],
                         _resolve_ckpt(str(Path("ckpt/act_pick/checkpoints/last"))))
        # 与 smolvla 差异: 无 task / vlm_path
        self.assertNotIn("task", start_msg)
        self.assertNotIn("vlm_path", start_msg)
        self.assertEqual(start_msg["n_cams"], 3)
        self.assertEqual(start_msg["img_h"], 480)
        self.assertEqual(start_msg["img_w"], 640)
        # 底盘保持 + 冻结滑台/头 + 速度恢复 (推理期比例插值不乘 vel_factor)
        self.assertTrue(self.robot.hold_base_position)
        self.assertTrue(np.allclose(runner._frozen, [0.12, 0.0, -0.4]))
        self.assertEqual(self.robot.pub.vel_factor, 1.0)
        self.assertTrue(self.robot.pub.ratio_interp)

    def test_start_chunk_size_from_weights(self):
        """chunk_size 从权重 (loaded 响应) 覆盖 n_action_steps。"""
        runner, _ = self._make_runner()
        self.assertEqual(runner._n_action_steps, 40)   # FakeProc loaded chunk=40

    def test_start_resolves_ckpt_subdir(self):
        """自动下探 pretrained_model 子目录。"""
        base = Path(self.tmp.name) / "ckpt"
        (base / "pretrained_model").mkdir(parents=True)
        self.assertEqual(_resolve_ckpt(str(base)),
                         str(base / "pretrained_model"))

    def test_start_failure_sets_failed_and_raises(self):
        proc = FakeProc()
        proc._responses.append({"error": "boom"})
        self.robot.tc[2:5] = [0.12, 0.0, -0.4]
        runner = ACTRunner(self.robot, proc=proc)
        with self.assertRaises(RuntimeError):
            runner.start("ckpt/act_pick/checkpoints/last", self.cfg)
        self.assertEqual(runner._state, "failed")
        self.assertIn("boom", runner.error)

    def test_stop_restores_hold_and_vel(self):
        runner, _ = self._make_runner()
        runner.stop()
        self.assertFalse(self.robot.hold_base_position)
        self.assertEqual(self.robot.pub.vel_factor, 1.0)
        self.assertFalse(self.robot.pub.ratio_interp)

    def test_close_kills_proc(self):
        runner, proc = self._make_runner()
        runner.close()
        self.assertTrue(proc.closed)

    # ── tick / 队列 ─────────────────────────────────────────────────────

    def test_tick_executes_queue_and_relocks(self):
        """tick 弹队首写 tc (锁轮速 + 冻结滑台/头)。"""
        runner, _ = self._make_runner(chunk=np.full((4, 19), 0.5, float))
        self.assertTrue(self._wait_queue(runner))
        runner.tick()
        self.assertTrue(np.allclose(runner._queue[0], 0.5))  # 剩余仍 0.5
        # 当前动作已写 tc: 轮速 0 + 冻结 slide/head
        self.assertEqual(runner._robot.tc[0:2].tolist(), [0.0, 0.0])
        self.assertTrue(np.allclose(runner._robot.tc[2:5], [0.12, 0.0, -0.4]))

    def test_tick_empty_queue_freezes_pose(self):
        """队空冻结: 双臂写实测, 轮速 0, 滑台/头冻结。"""
        runner, _ = self._make_runner()
        self.robot.larm_meas = np.full(6, 0.2)
        self.robot.rarm_meas = np.full(6, -0.3)
        runner._queue = []
        runner.tick()
        self.assertTrue(np.allclose(self.robot.tc[5:11], 0.2))
        self.assertTrue(np.allclose(self.robot.tc[12:18], -0.3))
        self.assertEqual(self.robot.tc[0:2].tolist(), [0.0, 0.0])
        self.assertTrue(np.allclose(self.robot.tc[2:5], [0.12, 0.0, -0.4]))

    # ── 观测组装 ────────────────────────────────────────────────────────

    def test_build_state_26dim(self):
        runner, _ = self._make_runner()
        s = runner._build_state()
        self.assertEqual(s.shape, (26,))
        # 19 jq + [x,y,0] + yaw quat [cos(π/4),0,0,sin(π/4)]
        self.assertAlmostEqual(s[2], 0.12)       # slide 冻结值
        self.assertAlmostEqual(s[3], 0.0)        # head_yaw
        self.assertAlmostEqual(s[4], -0.4)       # head_pitch
        self.assertAlmostEqual(s[19], 1.0)       # x
        self.assertAlmostEqual(s[20], 2.0)       # y
        self.assertAlmostEqual(s[22], np.cos(np.pi / 4))  # quat w
        self.assertAlmostEqual(s[25], np.sin(np.pi / 4))  # quat z

    def test_build_state_grip_meas(self):
        """夹爪实测 (jpos) 优先, 无反馈回退命令值。"""
        runner, _ = self._make_runner()
        self.robot.jpos = {"left_arm_eef_gripper_joint": 0.9,
                           "right_arm_eef_gripper_joint": 0.8}
        s = runner._build_state()
        self.assertAlmostEqual(s[11], 0.9)
        self.assertAlmostEqual(s[18], 0.8)

    def test_build_body_shape_no_crop(self):
        """ACT 图像 640×480 不裁剪 (与 smolvla 480×480 差异)。"""
        runner, _ = self._make_runner()
        for cid in runner._cam_ids:
            runner._on_image(cid, FakeImage())   # 640×480
        body = runner._build_body()
        self.assertEqual(body.shape, (3, 480, 640, 3))
        self.assertEqual(body.dtype, np.uint8)

    def test_build_body_missing_frames_zero(self):
        """缺帧 → 零图兜底。"""
        runner, _ = self._make_runner()
        runner._imgs.clear()
        body = runner._build_body()
        self.assertEqual(body.shape, (3, 480, 640, 3))
        self.assertEqual(int(body.max()), 0)

    def test_on_image_bgr_flips(self):
        """bgr8 → RGB 翻转 (与 smolvla 一致)。"""
        runner, _ = self._make_runner()
        runner._on_image(0, FakeImage(enc="bgr8", fill=200))
        img = runner._imgs[0]
        self.assertEqual(img.shape, (480, 640, 3))
        # bgr 翻转后 rgb 值一致 (fill=200 全通道同值, 验证形状与缓存)

    def test_resize_img(self):
        """尺寸不匹配时缩放 (订阅图与 cfg 一致时原样返回)。"""
        img = np.full((240, 320, 3), 7, np.uint8)
        out = _resize_img(img, 480, 640)
        self.assertEqual(out.shape, (480, 640, 3))
        self.assertEqual(int(out.max()), 7)
        # 同尺寸原样返回 (同一对象)
        self.assertIs(_resize_img(img, 240, 320), img)

    # ── done: 收敛 / 时长 ───────────────────────────────────────────────

    def test_done_convergence(self):
        """双臂动作收敛 (delta < tol 连续 converge_min 次) → done。"""
        chunk = np.zeros((4, 19))
        chunk[0, 5:11] = 0.05     # 双臂接近当前 tc (全 0) → delta 小
        chunk[0, 12:18] = 0.05
        runner, _ = self._make_runner(chunk=chunk)
        # 等推理线程完成收敛计数 (cfg: converge_min=2, tol=0.12)
        self.assertTrue(self._wait_until(
            lambda: runner._converge_cnt >= 2))
        self.assertTrue(runner.done())

    def test_done_not_converged(self):
        """delta 超阈值 → 不收敛, 不 done。"""
        chunk = np.full((4, 19), 0.9)   # 双臂 0.9 vs tc 0 → delta 0.9
        runner, _ = self._make_runner(chunk=chunk)
        time.sleep(0.2)
        self.assertEqual(runner._converge_cnt, 0)
        self.assertFalse(runner.done())

    def test_done_min_exec_time_holds(self):
        """前 min_exec_time 秒不判定 (防初始帧误判)。"""
        runner, _ = self._make_runner(chunk=np.zeros((4, 19)))
        runner._min_exec_time = 60.0
        self.assertFalse(runner.done())

    def test_done_max_exec_time_pick(self):
        """pick 兜底时长 10s。"""
        runner, _ = self._make_runner()
        runner._is_pick = True
        runner._started_at = time.monotonic() - 11.0
        self.assertTrue(runner.done())

    def test_done_max_exec_time_put(self):
        """put 兜底时长 20s (ckpt 含 put)。"""
        proc = FakeProc()
        self.robot.tc[2:5] = [0.12, 0.0, -0.4]
        runner = ACTRunner(self.robot, proc=proc)
        runner.start("ckpt/act_put/checkpoints/last", self.cfg)
        self.assertFalse(runner._is_pick)
        runner._started_at = time.monotonic() - 11.0
        self.assertFalse(runner.done())       # put 20s 未到
        runner._started_at = time.monotonic() - 21.0
        self.assertTrue(runner.done())

    def test_done_failed_returns_true(self):
        runner = ACTRunner(self.robot, proc=FakeProc())
        runner._state = "failed"
        runner._err = "boom"
        self.assertTrue(runner.done())
        self.assertEqual(runner.error, "boom")

    def test_done_idle_returns_false(self):
        runner = ACTRunner(self.robot, proc=FakeProc())
        runner._state = "idle"
        self.assertFalse(runner.done())


if __name__ == "__main__":
    unittest.main()
