"""frontend/webui/hub.py — WebUI 中枢: 客户端管理 + 图像/日志/agent 桥接。

架构: WebUI 内嵌 client.py 进程 (uvicorn daemon 线程), 本类持有 robot
节点引用, 只做桥接, 不碰 ROS 状态机:

  图像  ROS 回调只存零拷贝视图 (与主循环同线程, 微秒级 frombuffer);
        旋转/翻转/JPEG 编码在独立编码线程 (有客户端才编码, ~10fps/路)。
  日志  tail 线程轮询 MANIP_LOG_DIR 下日志文件增量行 (限速防刷爆)。
  agent 桥接 AgentController.submit/request_interrupt; 状态变化经
        on_state_change 广播 state 事件 (前端圆点/按钮实时更新)。

线程安全: 所有跨线程状态用锁保护; 事件投递 call_soon_threadsafe
+ 有界队列 (满时优先丢最旧视频帧)。
"""
from __future__ import annotations

import asyncio
import os
import threading
import time
from typing import Dict, List

import numpy as np


#: 相机通道 → (话题, 帧首字节)
CHANNELS = {
    "head": ("/head_camera/color/image_raw", 0x00),
    "left": ("/left_camera/color/image_raw", 0x01),
    "right": ("/right_camera/color/image_raw", 0x02),
}

#: 日志文件 (名称, 文件名, 显示前缀)
_LOG_FILES = [
    ("info", "info.log", "[info] "),
    ("stdout", "stdout.log", "[stdout] "),
    ("manip", "manip.log", "[manip] "),
    ("policy", "policy.log", "[policy] "),
]

_FRAME_INTERVAL = 0.1        # 每路编码节流 (≈10fps)
_JPEG_QUALITY = 70
_TAIL_INTERVAL = 0.3         # 日志轮询间隔 (s)
_MAX_LOG_LINES_PER_SEC = 500


class WsClient:
    """每个浏览器连接一个实例; hub 从工作线程经 call_soon_threadsafe 投递。

    队列有界 (maxsize=300): 网络慢时优先丢最旧的视频帧 (可丢弃),
    JSON 事件尽量保留。
    """

    __slots__ = ("ws", "loop", "q")

    def __init__(self, ws, loop):
        self.ws = ws
        self.loop = loop
        self.q: asyncio.Queue = asyncio.Queue(maxsize=300)

    def push(self, item) -> None:
        """线程安全投递: 帧丢最旧, 事件保序丢弃新事件。"""
        try:
            self.loop.call_soon_threadsafe(self._put, item)
        except RuntimeError:
            pass  # loop 已关闭

    def _put(self, item) -> None:
        q = self.q
        if not q.full():
            q.put_nowait(item)
            return
        is_frame = isinstance(item, tuple) and item and item[0] == "frame"
        if is_frame:
            # 满: 依次丢最旧帧, 遇到事件放回队尾 (近似保序)
            for _ in range(q.qsize()):
                if not q.full():
                    break
                try:
                    old = q.get_nowait()
                except Exception:
                    break
                if not (isinstance(old, tuple) and old and old[0] == "frame"):
                    q.put_nowait(old)
                    break
        else:
            # 事件优先级高: 丢最旧一帧后仍满则丢弃本事件
            if q.full():
                for _ in range(q.qsize()):
                    try:
                        old = q.get_nowait()
                    except Exception:
                        break
                    if isinstance(old, tuple) and old and old[0] == "frame":
                        break
                    q.put_nowait(old)
            if not q.full():
                q.put_nowait(item)


class WebUiHub:
    """WebUI 中枢: 客户端集合 + 图像编码线程 + 日志 tail 线程 + agent 桥接。"""

    def __init__(self, robot, agent_controller=None) -> None:
        """robot: MaterialSortingClient 节点 (复用其订阅);
        agent_controller: AgentController (use_agent: true 时由 robot 注入)。
        是否启用 agent 只看 controller 是否注入 (use_agent 判断在 robot 层)。"""
        self.robot = robot
        self.agent_controller = agent_controller
        self.agent_enabled = agent_controller is not None
        self._clients: set = set()
        self._clients_lock = threading.Lock()
        self._frames: Dict[str, dict] = {
            ch: {"raw": None, "last_ts": 0.0} for ch in CHANNELS}
        self._stop = threading.Event()
        self._threads: List[threading.Thread] = []
        self._started = False
        self._frame_logged = False   # 首帧日志 (只打印一次, 排障用)
        if agent_controller is not None:
            # 状态变化 → 广播 state 事件 (前端圆点/按钮实时更新)
            agent_controller.on_state_change = self._on_agent_state

    def _on_agent_state(self, state: str) -> None:
        """AgentController 状态变化回调 → 广播 state 事件。"""
        self.emit({"type": "state", "payload": self.public_state()})

    # ── 启动/停止 ──────────────────────────────────────────────────────

    def start(self) -> None:
        """注册图像订阅 + 启动编码/tail 线程 (幂等)。"""
        if self._started:
            return
        self._started = True
        self._stop.clear()
        self._register_image_sinks()
        self._start_thread(self._frame_loop, "webui-frame")
        self._start_thread(self._tail_loop, "webui-tail")

    def stop(self) -> None:
        self._stop.set()

    def _start_thread(self, target, name: str) -> None:
        t = threading.Thread(target=target, daemon=True, name=name)
        self._threads.append(t)
        t.start()

    # ── 图像: ROS 订阅 (回调只存视图, 重活全在编码线程) ──────────────

    def _register_image_sinks(self) -> None:
        """在 robot 节点注册三路相机订阅 (无 cv_bridge 依赖)。"""
        for ch, (topic, _) in CHANNELS.items():
            self.robot.create_subscription(
                self._image_msg_type(), topic, self._make_cb(ch), 5)

    def _image_msg_type(self):
        try:
            from sensor_msgs.msg import Image  # noqa: PLC0415
            return Image
        except Exception:  # noqa: BLE001 - 无 ROS 环境 (测试桩)
            return None

    def _make_cb(self, channel: str):
        def cb(msg) -> None:
            """ROS 回调 (executor 线程): 只存零拷贝视图, 不做任何重活。

            与主循环 timer 同线程 (rclpy 单线程 executor) — 重解码/旋转/
            编码全部移到编码线程, 回调仅微秒级 frombuffer, 不抢主循环。
            """
            try:
                h, w = int(msg.height), int(msg.width)
                if msg.encoding not in ("bgr8", "rgb8"):
                    return
                img = np.frombuffer(msg.data, np.uint8).reshape((h, w, 3))
            except Exception:
                return
            self._frames[channel]["raw"] = (img, msg.encoding)
            if not self._frame_logged:
                self._frame_logged = True
                print(f"[webui] 收到首帧: {channel} {msg.encoding} {h}x{w}",
                      flush=True)
        return cb

    # ── 图像: 编码线程 ────────────────────────────────────────────────

    @staticmethod
    def _prepare_frame(channel: str, img, encoding: str):
        """解码后处理 (编码线程): rgb8→BGR + 腕部旋转 90°。

        腕部相机安装横置: 局部 +y 水平 → 画面绕光轴转 90°。
        左腕画面向左 (逆时针), 右腕向右 (顺时针), 与物理朝向对齐。
        """
        if encoding == "rgb8":
            img = img[:, :, ::-1].copy()        # → BGR 连续
        if channel == "left":
            img = np.rot90(img, k=1)            # 逆时针 90°
        elif channel == "right":
            img = np.rot90(img, k=-1)           # 顺时针 90°
        return img

    def _frame_loop(self) -> None:
        try:
            import cv2  # noqa: PLC0415 - 延迟导入 (编码线程内)
        except Exception as exc:  # noqa: BLE001 - 无 cv2 → 视频禁用
            print(f"[webui] cv2 不可用, 视频功能禁用: {exc}", flush=True)
            return
        while not self._stop.is_set():
            # 无客户端: 不编码 — 空转会持续吃 CPU, 与主循环/推理抢资源
            if self._has_clients():
                now = time.monotonic()
                for ch, info in self._frames.items():
                    raw = info["raw"]
                    if raw is None:
                        continue
                    if now - info["last_ts"] < _FRAME_INTERVAL:
                        continue
                    img, encoding = raw
                    try:
                        img = self._prepare_frame(ch, img, encoding)
                        ok, buf = cv2.imencode(
                            ".jpg", img,
                            [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY])
                    except Exception:
                        continue
                    if not ok:
                        continue
                    info["last_ts"] = now
                    self.broadcast_frame(CHANNELS[ch][1], buf.tobytes())
            time.sleep(0.02)

    def _has_clients(self) -> bool:
        with self._clients_lock:
            return bool(self._clients)

    # ── 日志: tail 线程 ───────────────────────────────────────────────

    def _tail_loop(self) -> None:
        """轮询日志目录各文件增量行 → log 事件 (限速防刷爆)。"""
        log_dir = os.environ.get("MANIP_LOG_DIR", "")
        offsets: Dict[str, int] = {}
        win_start = time.monotonic()
        win_count = 0
        throttled = False
        while not self._stop.is_set():
            if log_dir:
                for name, fname, prefix in _LOG_FILES:
                    path = os.path.join(log_dir, fname)
                    for line in self._read_new_lines(path, name, offsets):
                        now = time.monotonic()
                        if now - win_start > 1.0:
                            win_start = now
                            win_count = 0
                            throttled = False
                        win_count += 1
                        if win_count <= _MAX_LOG_LINES_PER_SEC:
                            self.emit_log(prefix + line)
                        elif not throttled:
                            throttled = True
                            self.emit_log("[webui] 日志输出过快, 已节流 (仅提示一次)")
            time.sleep(_TAIL_INTERVAL)

    @staticmethod
    def _read_new_lines(path: str, name: str,
                        offsets: Dict[str, int]) -> List[str]:
        """读文件自 offsets[name] 起的新增行; 轮转/缺失自动复位。"""
        try:
            with open(path, "rb") as fp:
                size = os.fstat(fp.fileno()).st_size
                off = offsets.get(name, 0)
                if size < off:
                    off = 0  # 文件轮转/截断
                fp.seek(off)
                data = fp.read()
                offsets[name] = fp.tell()
        except OSError:
            return []
        if not data:
            return []
        return data.decode("utf-8", "replace").splitlines()

    # ── agent 桥接 ────────────────────────────────────────────────────

    def agent_submit(self, line: str) -> dict:
        """WebUI 提交指令 → AgentController.submit。返回 {ok, message}。"""
        if not self.agent_enabled or self.agent_controller is None:
            return {"ok": False, "message": "Agent 功能未启用 (core.yaml use_agent: false)"}
        ok = self.agent_controller.submit(line)
        if ok:
            return {"ok": True, "message": "指令已提交"}
        state = self.agent_controller.state
        msg = ("任务执行中, 请先中断" if state == "running"
               else "控制器已退出")
        return {"ok": False, "message": msg}

    def agent_interrupt(self) -> dict:
        """WebUI 中断请求 → AgentController.request_interrupt。"""
        if not self.agent_enabled or self.agent_controller is None:
            return {"ok": False, "message": "Agent 功能未启用 (core.yaml use_agent: false)"}
        ok = self.agent_controller.request_interrupt()
        return {"ok": True, "message": "中断请求已发送"} if ok else \
            {"ok": False, "message": "当前无执行中的任务"}

    def public_state(self) -> dict:
        """状态摘要 (/api/health)。"""
        state = ""
        if self.agent_controller is not None:
            state = self.agent_controller.state
        return {
            "agent_enabled": self.agent_enabled,
            "agent_state": state,
            "use_webui": True,
        }

    def handle_command(self, cmd: str, payload) -> dict:
        """WebSocket 命令分发 (server 线程池调用)。"""
        payload = payload or {}
        if cmd == "agent_submit":
            return self.agent_submit(str(payload.get("line", "")))
        if cmd == "agent_interrupt":
            return self.agent_interrupt()
        if cmd == "ping":
            return {"ok": True, "message": "pong"}
        return {"ok": False, "message": f"未知命令: {cmd}"}

    # ── 客户端管理 ────────────────────────────────────────────────────

    def add_client(self, ws, loop) -> WsClient:
        client = WsClient(ws, loop)
        with self._clients_lock:
            self._clients.add(client)
        client.push({"type": "state", "payload": self.public_state()})
        return client

    def remove_client(self, client) -> None:
        with self._clients_lock:
            self._clients.discard(client)

    def emit_log(self, line: str) -> None:
        self.emit({"type": "log", "payload": {"line": line}})

    def emit(self, event: dict) -> None:
        with self._clients_lock:
            clients = list(self._clients)
        for c in clients:
            c.push(event)

    def broadcast_frame(self, channel: int, jpeg: bytes) -> None:
        with self._clients_lock:
            clients = list(self._clients)
        if not clients:
            return
        for c in clients:
            c.push(("frame", channel, jpeg))
