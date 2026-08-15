"""WebSocket 事件定义: 控制器 -> 前端 的 JSON 消息构造辅助。

事件统一形如 {"type": str, "payload": dict},由 server 转发为 JSON 文本帧。
视频帧不走这里,走二进制帧(首字节 0x00=agentview, 0x01=wristview + JPEG)。
"""
from __future__ import annotations


def log(line: str) -> dict:
    return {"type": "log", "payload": {"line": line}}


def plan_update(plan: list) -> dict:
    return {"type": "plan_update", "payload": {"plan": plan}}


def subtask_start(**kw) -> dict:
    return {"type": "subtask_start", "payload": kw}


def subtask_end(**kw) -> dict:
    return {"type": "subtask_end", "payload": kw}


def paused(current: dict | None) -> dict:
    return {"type": "paused", "payload": {"current": current}}


def run_finished(status: str, summary: list | None = None) -> dict:
    return {"type": "run_finished", "payload": {"status": status, "summary": summary or []}}


def state(s: dict) -> dict:
    return {"type": "state", "payload": s}


def error(message: str) -> dict:
    return {"type": "error", "payload": {"message": message}}
