"""frontend/webui/server.py — FastAPI 服务器: 静态页面 + WebSocket 帧/事件。

协议 (与 example/webui 一致):
  - 二进制帧: 首字节通道 (0x00=head 0x01=left 0x02=right) + JPEG 数据
  - JSON 文本帧: {"type": str, "payload": dict} 事件; 客户端 → 服务端
    命令经 ack 回执: {"type": "ack", "payload": {ok, message}}
"""
from __future__ import annotations

import asyncio
import json

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from frontend.webui.hub import WsClient


async def _sender(client: WsClient) -> None:
    """消费客户端队列: 元组 ("frame", channel, jpeg) 走二进制帧, 其余走 JSON。"""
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


def create_app(hub) -> FastAPI:
    """构建 FastAPI 应用 (静态页 + /api/health + /ws)。"""
    from pathlib import Path
    static_dir = Path(__file__).resolve().parent / "static"

    app = FastAPI(title="Material Sorting WebUI")

    @app.get("/")
    async def index():
        return FileResponse(static_dir / "index.html")

    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/api/health")
    async def health():
        return {"ok": True, **hub.public_state()}

    @app.get("/api/readme")
    async def readme():
        """项目 README.md 内容 (供前端文档弹层查看)。"""
        readme_path = Path(__file__).resolve().parent.parent.parent / "README.md"
        if not readme_path.exists():
            return {"ok": False, "message": "README.md 不存在"}
        try:
            text = readme_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return {"ok": False, "message": f"读取失败: {exc}"}
        return {"ok": True, "text": text}

    @app.get("/api/task_guide")
    async def task_guide():
        """Agent 任务模板说明 (agent/task/README.md, 前端指令说明弹层)。"""
        guide_path = (Path(__file__).resolve().parent.parent.parent
                      / "agent" / "task" / "README.md")
        if not guide_path.exists():
            return {"ok": False, "message": "任务说明文档不存在"}
        try:
            text = guide_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return {"ok": False, "message": f"读取失败: {exc}"}
        return {"ok": True, "text": text}

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        client = hub.add_client(ws, asyncio.get_running_loop())
        send_task = asyncio.create_task(_sender(client))
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                except Exception:
                    continue
                # 命令 (agent 规划/渲染) 可能耗时, 放线程池避免阻塞事件循环
                res = await asyncio.to_thread(
                    hub.handle_command, msg.get("type"), msg.get("payload"))
                await ws.send_text(json.dumps(
                    {"type": "ack", "payload": res}, ensure_ascii=False))
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            hub.remove_client(client)
            client.push(None)
            send_task.cancel()

    return app
