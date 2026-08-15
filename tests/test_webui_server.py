"""test_webui_server.py — frontend/webui 单元测试 (无真实 ROS/网络)。

覆盖:
  - WebUiHub: agent 桥接 (启用/未启用)、handle_command 分发、public_state
  - 日志 tail: _read_new_lines 增量读取 + 轮转复位
  - WsClient: 有界队列满时丢帧保事件、None 哨兵
  - FastAPI (TestClient): /api/health、/ (静态页)、/ws 命令 ack
"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from frontend.webui.hub import WebUiHub, WsClient, CHANNELS
from frontend.webui.server import create_app


class _FakeRobot:
    """记录 create_subscription 调用的 robot 桩。"""

    def __init__(self):
        self.subs = []

    def create_subscription(self, msg_type, topic, callback, qos):
        self.subs.append((topic, callback))


class TestHubAgentBridge(unittest.TestCase):
    def setUp(self):
        self.robot = _FakeRobot()

    def test_agent_disabled_without_controller(self):
        """无 agent_controller → agent_enabled=False, 提交/中断被拒。"""
        hub = WebUiHub(self.robot, None)
        self.assertFalse(hub.agent_enabled)
        self.assertFalse(hub.agent_submit("任务")["ok"])
        self.assertFalse(hub.agent_interrupt()["ok"])
        self.assertFalse(hub.public_state()["agent_enabled"])

    def test_agent_submit_bridges_controller(self):
        """agent_enabled → submit 转发 controller.submit 并回执。"""
        ctrl = mock.MagicMock()
        ctrl.submit.return_value = True
        ctrl.state = "idle"
        hub = WebUiHub(self.robot, ctrl)
        res = hub.agent_submit("把桌面的粉色盒子放到货架第4层")
        ctrl.submit.assert_called_once_with("把桌面的粉色盒子放到货架第4层")
        self.assertTrue(res["ok"])

    def test_agent_submit_rejected_when_running(self):
        ctrl = mock.MagicMock()
        ctrl.submit.return_value = False
        ctrl.state = "running"
        hub = WebUiHub(self.robot, ctrl)
        res = hub.agent_submit("任务")
        self.assertFalse(res["ok"])

    def test_agent_interrupt_bridges_controller(self):
        ctrl = mock.MagicMock()
        ctrl.request_interrupt.return_value = True
        hub = WebUiHub(self.robot, ctrl)
        self.assertTrue(hub.agent_interrupt()["ok"])
        ctrl.request_interrupt.assert_called_once()

    def test_hub_registers_state_callback(self):
        """构造时注册 on_state_change 回调 (状态变化实时广播)。"""
        ctrl = mock.MagicMock()
        ctrl.state = "idle"
        hub = WebUiHub(self.robot, ctrl)
        self.assertIsNotNone(ctrl.on_state_change)

    def test_state_callback_broadcasts_state_event(self):
        """controller 状态变化 → hub 广播 state 事件 (前端圆点/按钮更新)。"""
        ctrl = mock.MagicMock()
        ctrl.state = "idle"
        hub = WebUiHub(self.robot, ctrl)
        loop = mock.MagicMock()
        loop.call_soon_threadsafe.side_effect = lambda fn, *a: fn(*a)
        client = hub.add_client(mock.MagicMock(), loop)
        # 清掉连接时的初始 state 事件
        while not client.q.empty():
            client.q.get_nowait()
        ctrl.state = "running"
        hub._on_agent_state("running")
        ev = client.q.get_nowait()
        self.assertEqual(ev["type"], "state")
        self.assertEqual(ev["payload"]["agent_state"], "running")
        hub.remove_client(client)

    def test_handle_command_dispatch(self):
        hub = WebUiHub(self.robot, None)
        self.assertFalse(hub.handle_command("agent_submit", {"line": "x"})["ok"])
        self.assertTrue(hub.handle_command("ping", None)["ok"])
        self.assertFalse(hub.handle_command("bogus", None)["ok"])

    def test_public_state_agent_on(self):
        ctrl = mock.MagicMock()
        ctrl.state = "idle"
        hub = WebUiHub(self.robot, ctrl)
        st = hub.public_state()
        self.assertTrue(st["agent_enabled"])
        self.assertEqual(st["agent_state"], "idle")


class TestHubImageSinks(unittest.TestCase):
    def test_register_three_channels(self):
        """start() 注册三路相机订阅 (head/left/right)。"""
        robot = _FakeRobot()
        hub = WebUiHub(robot, None)
        with mock.patch.object(hub, "_start_thread"):
            hub.start()
        topics = [t for t, _ in robot.subs]
        self.assertEqual(len(topics), 3)
        for ch, (topic, _) in CHANNELS.items():
            self.assertIn(topic, topics)

    def test_start_idempotent(self):
        """start() 幂等: 第二次调用不重复注册/起线程。"""
        robot = _FakeRobot()
        hub = WebUiHub(robot, None)
        with mock.patch.object(hub, "_start_thread") as m:
            hub.start()
            hub.start()
        self.assertEqual(len(robot.subs), 3)
        self.assertEqual(m.call_count, 2)   # 每次 2 个线程

    def test_frame_callback_stores_raw(self):
        """ROS 回调只存零拷贝视图 (raw, encoding); 坏帧/未知编码跳过。

        关键约束: 回调与主循环同线程 (rclpy 单线程 executor), 只做
        frombuffer 微秒级工作 — 旋转/翻转在 _prepare_frame (编码线程)。
        """
        robot = _FakeRobot()
        hub = WebUiHub(robot, None)
        with mock.patch.object(hub, "_start_thread"):
            hub.start()
        head_cb = dict(robot.subs)[CHANNELS["head"][0]]

        # bgr8 → 存原始视图
        img = np.zeros((10, 10, 3), np.uint8)
        msg = mock.MagicMock()
        msg.height, msg.width, msg.encoding = 10, 10, "bgr8"
        msg.data = img.tobytes()
        head_cb(msg)
        raw, enc = hub._frames["head"]["raw"]
        self.assertEqual(enc, "bgr8")
        np.testing.assert_array_equal(raw, img)

        # rgb8 → 原样存 (翻转留编码线程)
        rgb = np.zeros((4, 4, 3), np.uint8)
        rgb[:, :, 0] = 200                       # R 通道
        msg = mock.MagicMock()
        msg.height, msg.width, msg.encoding = 4, 4, "rgb8"
        msg.data = rgb.tobytes()
        head_cb(msg)
        raw, enc = hub._frames["head"]["raw"]
        self.assertEqual(enc, "rgb8")
        self.assertEqual(int(raw[0, 0, 0]), 200)   # 未翻转

        # 未知编码/坏数据 → 跳过 (保持上一帧)
        prev = hub._frames["head"]["raw"]
        bad = mock.MagicMock()
        bad.height, bad.width, bad.encoding = 4, 4, "mono8"
        bad.data = b"x" * 16
        head_cb(bad)
        self.assertIs(hub._frames["head"]["raw"], prev)

    def test_prepare_frame_rotates_wrists(self):
        """腕部横置相机: left 逆时针 90°, right 顺时针 90° (编码线程)。"""
        hub = WebUiHub(_FakeRobot(), None)

        # 2x3 非对称图案, 旋转后形状 (3,2) 可验证方向
        img = np.zeros((2, 3, 3), np.uint8)
        img[0, :, :] = 200          # 顶行全红 (BGR 的 B)

        left = hub._prepare_frame("left", img, "bgr8")
        right = hub._prepare_frame("right", img, "bgr8")
        head = hub._prepare_frame("head", img, "bgr8")
        self.assertEqual(left.shape, (3, 2, 3))     # 已旋转 (非 2x3)
        self.assertEqual(right.shape, (3, 2, 3))
        # 逆时针: 原顶行 → 左列; 顺时针: 原顶行 → 右列
        self.assertEqual(int(left[0, 0, 0]), 200)   # left 顶行在左
        self.assertEqual(int(right[0, 1, 0]), 200)  # right 顶行在右
        self.assertIs(head, img)                    # head 不处理

        # rgb8 → 转 BGR (首通道翻转)
        rgb = np.zeros((4, 4, 3), np.uint8)
        rgb[:, :, 0] = 200
        out = hub._prepare_frame("head", rgb, "rgb8")
        self.assertEqual(int(out[0, 0, 2]), 200)   # BGR 的 B = 原 R

    def test_frame_loop_skips_encode_without_clients(self):
        """无客户端: 编码线程不编码 (省 CPU, 不抢主循环/推理)。"""
        robot = _FakeRobot()
        hub = WebUiHub(robot, None)
        with mock.patch.object(hub, "_start_thread"):
            hub.start()
        # 注入一帧 (模拟已收到图像)
        img = np.zeros((10, 10, 3), np.uint8)
        hub._frames["head"]["raw"] = (img, "bgr8")

        def _break(*a):
            raise KeyboardInterrupt   # 一轮后退出无限循环

        # 无客户端 → 不调用 imencode
        with mock.patch("cv2.imencode") as enc, \
                mock.patch("time.sleep", side_effect=_break):
            with self.assertRaises(KeyboardInterrupt):
                hub._frame_loop()
        enc.assert_not_called()

        # 有客户端 → 会编码
        hub._frames["head"]["last_ts"] = 0.0
        client = hub.add_client(mock.MagicMock(), mock.MagicMock())
        with mock.patch("cv2.imencode",
                        return_value=(True, np.array([1, 2, 3], np.uint8))) as enc, \
                mock.patch("time.sleep", side_effect=_break):
            with self.assertRaises(KeyboardInterrupt):
                hub._frame_loop()
            enc.assert_called()
        hub.remove_client(client)


class TestLogTail(unittest.TestCase):
    def test_read_new_lines_incremental(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "stdout.log")
        with open(path, "w", encoding="utf-8") as fp:
            fp.write("line1\nline2\n")
        offsets = {}
        lines = WebUiHub._read_new_lines(path, "stdout", offsets)
        self.assertEqual(lines, ["line1", "line2"])
        with open(path, "a", encoding="utf-8") as fp:
            fp.write("line3\n")
        lines = WebUiHub._read_new_lines(path, "stdout", offsets)
        self.assertEqual(lines, ["line3"])

    def test_read_new_lines_rotation_resets(self):
        """文件被截断重写 (size < offset) → 从头读。"""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "info.log")
        with open(path, "w", encoding="utf-8") as fp:
            fp.write("a" * 100 + "\n")
        offsets = {}
        WebUiHub._read_new_lines(path, "info", offsets)
        with open(path, "w", encoding="utf-8") as fp:
            fp.write("new\n")
        lines = WebUiHub._read_new_lines(path, "info", offsets)
        self.assertEqual(lines, ["new"])

    def test_read_missing_file_returns_empty(self):
        offsets = {}
        lines = WebUiHub._read_new_lines("/nonexistent/x.log", "x", offsets)
        self.assertEqual(lines, [])


class TestWsClientQueue(unittest.TestCase):
    def test_push_frame_and_event(self):
        loop = mock.MagicMock()
        loop.call_soon_threadsafe.side_effect = lambda fn, *a: fn(*a)
        client = WsClient(None, loop)
        client.push(("frame", 0, b"jpeg"))
        client.push({"type": "log", "payload": {"line": "hi"}})
        items = []
        while not client.q.empty():
            items.append(client.q.get_nowait())
        self.assertEqual(items[0][0], "frame")
        self.assertEqual(items[1]["type"], "log")



    def test_queue_full_drops_old_frames_keeps_event(self):
        """队列满: 丢最旧帧腾位给事件 (帧数有界 300)。"""
        loop = mock.MagicMock()
        loop.call_soon_threadsafe.side_effect = lambda fn, *a: fn(*a)
        client = WsClient(None, loop)
        for _ in range(300):
            client.push(("frame", 0, b"x"))
        client.push(("frame", 0, b"y"))          # 满 → 丢最旧帧
        client.push({"type": "log", "payload": {"line": "hi"}})
        items = []
        while not client.q.empty():
            items.append(client.q.get_nowait())
        types = [i[0] if isinstance(i, tuple) else i.get("type")
                 for i in items]
        self.assertIn("log", types)              # 事件未被挤掉
        self.assertEqual(types.count("frame"), 299)  # 300 满 + 事件挤掉 1 帧

    def test_none_sentinel(self):
        loop = mock.MagicMock()
        loop.call_soon_threadsafe.side_effect = lambda fn, *a: fn(*a)
        client = WsClient(None, loop)
        client.push(None)
        self.assertEqual(client.q.get_nowait(), None)


class TestFastAPI(unittest.TestCase):
    """TestClient 需要 fastapi + httpx (本地 webui-deps 后可用)。"""

    def setUp(self):
        try:
            from fastapi.testclient import TestClient  # noqa: PLC0415
        except Exception as exc:  # noqa: BLE001 - 依赖缺失时跳过
            self.skipTest(f"fastapi/httpx 不可用: {exc}")
        hub = WebUiHub(_FakeRobot(), None)
        self.app = create_app(hub)
        self.client = TestClient(self.app)

    def test_index_page(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("MMK2 控制台", r.text)

    def test_health(self):
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertTrue(data["ok"])
        self.assertFalse(data["agent_enabled"])

    def test_readme(self):
        """/api/readme 返回项目 README.md 文本。"""
        r = self.client.get("/api/readme")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertTrue(data["ok"])
        self.assertIn("README", data["text"])

    def test_task_guide(self):
        """/api/task_guide 返回任务模板说明文档。"""
        r = self.client.get("/api/task_guide")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertTrue(data["ok"])
        self.assertIn("taskA", data["text"])
        self.assertIn("举例任务", data["text"])

    def _recv_until(self, ws, want_type: str, max_tries: int = 5):
        """轮询接收直到指定类型事件 (连接时先推 state 事件)。"""
        for _ in range(max_tries):
            msg = ws.receive_json()
            if msg.get("type") == want_type:
                return msg
        self.fail(f"未收到 {want_type} 事件")

    def test_ws_ping_ack(self):
        with self.client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "ping", "payload": {}})
            msg = self._recv_until(ws, "ack")
            self.assertTrue(msg["payload"]["ok"])

    def test_ws_agent_submit_rejected_when_disabled(self):
        with self.client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "agent_submit", "payload": {"line": "任务"}})
            msg = self._recv_until(ws, "ack")
            self.assertFalse(msg["payload"]["ok"])

    def test_ws_receives_state_on_connect(self):
        """连接即收到 state 事件 (dict, 含 agent_enabled)。"""
        with self.client.websocket_connect("/ws") as ws:
            msg = self._recv_until(ws, "state")
            self.assertFalse(msg["payload"]["agent_enabled"])


if __name__ == "__main__":
    unittest.main()
