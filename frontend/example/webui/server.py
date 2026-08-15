"""FastAPI 服务器: 静态页面 + WebSocket 事件/帧广播 + DIAG 只读接口。

不修改 smolAgent 目录下任何文件;diag 目录只读展示。
"""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

STATIC_DIR = Path(__file__).resolve().parent / "static"

# 二进制帧首字节: 0x00=agentview, 0x02=sideview(0x01=wristview 已移除, 保留编号)
FRAME_AGENT = 0x00
FRAME_WRIST = 0x01
FRAME_SIDE = 0x02


class WsClient:
    """每个浏览器连接一个实例;controller 从工作线程经 call_soon_threadsafe 投递消息。

    队列有界(maxsize=300): 网络慢时优先丢最旧的视频帧(可丢弃),
    JSON 事件尽量保留;仍满则丢弃新消息,防止内存无界增长。
    """

    __slots__ = ("ws", "loop", "q")

    def __init__(self, ws, loop):
        self.ws = ws
        self.loop = loop
        self.q: asyncio.Queue = asyncio.Queue(maxsize=300)

    def push(self, item) -> None:
        self.loop.call_soon_threadsafe(self._put, item)

    def _put(self, item) -> None:
        q = self.q
        if not q.full():
            q.put_nowait(item)
            return
        # 已满: 依次丢掉最旧的帧腾位置;事件类消息在帧被丢完后兜底丢弃新帧
        is_frame = isinstance(item, tuple) and item and item[0] == "frame"
        if is_frame:
            for _ in range(q.qsize()):
                if not q.full():
                    break
                try:
                    old = q.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if not (isinstance(old, tuple) and old and old[0] == "frame"):
                    q.put_nowait(old)  # 旧事件放回队尾(近似保序)
                    break
                q.task_done()
        else:
            # 事件类消息优先级高: 丢最旧的一帧后仍满, 则丢弃本事件
            if q.full():
                for _ in range(q.qsize()):
                    try:
                        old = q.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    if isinstance(old, tuple) and old and old[0] == "frame":
                        q.task_done()
                        break
                    q.put_nowait(old)
            if not q.full():
                q.put_nowait(item)


async def _sender(client: WsClient) -> None:
    """消费客户端队列: 元组 ("frame", channel, jpeg) 走二进制帧,其余走 JSON 文本帧。"""
    try:
        while True:
            item = await client.q.get()
            if item is None:
                break
            if isinstance(item, tuple) and item and item[0] == "frame":
                _, channel, jpeg = item
                await client.ws.send_bytes(bytes([int(channel) & 0xFF]) + jpeg)
            else:
                await client.ws.send_text(json.dumps(item, ensure_ascii=False))
    except Exception:
        pass


def create_app(controller):
    app = FastAPI(title="smolAgent Web UI")
    diag_root = Path(controller.smolagent_dir) / "diag"

    @app.get("/")
    async def index():
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/api/health")
    async def health():
        return {"ok": True, **controller.public_state()}

    # ---------------------------------------------------------------- DIAG(只读)
    @app.get("/api/diag")
    async def list_diag(limit: int = 20):
        runs = []
        if diag_root.exists():
            for d in sorted(diag_root.iterdir(), reverse=True):
                if not d.is_dir():
                    continue
                entry = {"name": d.name, "mtime": d.stat().st_mtime}
                s = d / "summary.json"
                if s.exists():
                    try:
                        entry["summary"] = json.loads(s.read_text(encoding="utf-8"))
                    except Exception:
                        pass
                entry["has_frames"] = (d / "frames").exists()
                runs.append(entry)
                if len(runs) >= max(1, min(int(limit), 100)):
                    break
        return {"runs": runs}

    def _run_dir(name: str) -> Path | None:
        if not name or not re.fullmatch(r"[A-Za-z0-9_.\-]+", name):
            return None
        p = diag_root / name
        return p if p.is_dir() else None

    @app.get("/api/diag/{name}/summary")
    async def diag_summary(name: str):
        d = _run_dir(name)
        if d is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        s = d / "summary.json"
        if not s.exists():
            return JSONResponse({"error": "no summary"}, status_code=404)
        return json.loads(s.read_text(encoding="utf-8"))

    @app.get("/api/diag/{name}/log")
    async def diag_log(name: str, lines: int = 100):
        d = _run_dir(name)
        if d is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        f = d / "log.csv"
        if not f.exists():
            return JSONResponse({"error": "no log"}, status_code=404)
        text = f.read_text(encoding="utf-8", errors="replace").splitlines()
        n = max(1, min(int(lines), 1000))
        return {"lines": text[-n:]}

    @app.get("/api/diag/{name}/frames")
    async def diag_frames(name: str, limit: int = 12):
        d = _run_dir(name)
        if d is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        fd = d / "frames"
        if not fd.exists():
            return {"frames": []}
        files = sorted(p.name for p in fd.glob("*.png"))
        return {"frames": files[:max(1, min(int(limit), 50))]}

    @app.get("/api/diag/{name}/frames/{fname}")
    async def diag_frame(name: str, fname: str):
        d = _run_dir(name)
        if d is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        p = d / "frames" / fname
        if not p.is_file() or p.suffix.lower() != ".png":
            return JSONResponse({"error": "not found"}, status_code=404)
        return FileResponse(p)

    # ---------------------------------------------------------------- WebSocket
    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        client = WsClient(ws, asyncio.get_running_loop())
        controller.add_client(client)
        send_task = asyncio.create_task(_sender(client))
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                except Exception:
                    continue
                # submit 会启动工作线程并可能首次导入重型模块/编译图,
                # 放到线程池执行,避免阻塞事件循环与帧发送。
                res = await asyncio.to_thread(
                    controller.handle_command, msg.get("type"), msg.get("payload"))
                await ws.send_text(json.dumps(
                    {"type": "ack", "payload": res}, ensure_ascii=False))
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            controller.remove_client(client)
            client.push(None)
            send_task.cancel()

    return app
