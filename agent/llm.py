"""agent/llm.py — LLM 客户端 (langchain init_chat_model, OpenAI 兼容)。"""
from __future__ import annotations

import json
import re
from typing import Any, Iterator, Optional

from agent import config


def get_model():
    """懒加载 LLM 模型 (langchain ChatOpenAI, 阿里云百炼 OpenAI 兼容)。"""
    try:
        from langchain.chat_models import init_chat_model
    except ImportError as exc:  # pragma: no cover - 依赖缺失提示
        raise RuntimeError(
            "agent 需要 langchain: 请安装 (pip install .[agent]) 或使用 "
            "material_sorting:offline-client_v3 镜像") from exc
    return init_chat_model(
        config.LLM_MODEL,
        model_provider="openai",
        api_key=config.LLM_API_KEY,
        base_url=config.LLM_BASE_URL,
        temperature=config.LLM_TEMPERATURE,
    )


def chat_text(prompt: str, system: Optional[str] = None,
              retries: int = config.LLM_RETRIES) -> str:
    """单次文本对话 (重试 retries 次), 返回回复原文。"""
    model = get_model()
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            msgs = []
            if system:
                msgs.append({"role": "system", "content": system})
            msgs.append({"role": "user", "content": prompt})
            resp = model.invoke(msgs)
            return str(getattr(resp, "content", resp)).strip()
        except Exception as exc:  # noqa: BLE001 - 网络/限流统一重试
            last_err = exc
            if attempt < retries:
                print(f"[agent] LLM 调用失败 (第 {attempt + 1} 次重试): {exc}",
                      flush=True)
    raise RuntimeError(f"LLM 调用失败: {last_err}")


def chat_json(prompt: str, system: Optional[str] = None,
              retries: int = config.LLM_RETRIES) -> Any:
    """对话并要求返回 JSON (从回复中提取首个 {...} 或 [...] 块解析)。"""
    text = chat_text(prompt, system=system, retries=retries)
    for m in re_find_json(text):
        try:
            return json.loads(m)
        except json.JSONDecodeError:
            continue
    raise RuntimeError(
        f"LLM 回复无法解析为 JSON: {text[:200]!r} (原文已截断)")


def re_find_json(text: str) -> Iterator[str]:
    """从文本中提取候选 JSON 块 (括号配对, 容忍前后多余文字)。"""
    for m in _JSON_START_RE.finditer(text):
        depth = 0
        quote = None
        for i in range(m.start(), len(text)):
            ch = text[i]
            if quote:
                if ch == quote and text[i - 1] != "\\":
                    quote = None
                continue
            if ch in "\"'":
                quote = ch
            elif ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
                if depth == 0:
                    yield text[m.start():i + 1]
                    break


_JSON_START_RE = re.compile(r"[\[{]")
