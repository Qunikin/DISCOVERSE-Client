"""agent/llm.py — LLM 客户端 (langchain init_chat_model, OpenAI 兼容)。

主模型失败自动切换备用模型 (agent.yaml 的 llm_bak 可选配置):
  - 连接失败 (网络/限流/鉴权) → chat_text 内切换
  - 解析失败 (回复不是合法 JSON) → chat_json 内切换
备用也失败 → 抛错 (上层规则回退兜底)。
"""
from __future__ import annotations

import json
import re
from typing import Any, Iterator, Optional

from agent import config


def get_model(cfg: Optional[dict] = None):
    """懒加载 LLM 模型 (langchain ChatOpenAI, OpenAI 兼容)。

    cfg: 覆盖配置 (model/base_url/api_key/temperature);
    缺省用主模型 (config.LLM_*)。
    """
    try:
        from langchain.chat_models import init_chat_model
    except ImportError as exc:  # pragma: no cover - 依赖缺失提示
        raise RuntimeError(
            "agent 需要 langchain: 请安装 (pip install .[agent]) 或使用 "
            "material_sorting:client-final 镜像") from exc
    if cfg is None:
        return init_chat_model(
            config.LLM_MODEL,
            model_provider="openai",
            api_key=config.LLM_API_KEY,
            base_url=config.LLM_BASE_URL,
            temperature=config.LLM_TEMPERATURE,
        )
    return init_chat_model(
        cfg["model"],
        model_provider="openai",
        api_key=cfg.get("api_key", ""),
        base_url=cfg["base_url"],
        temperature=cfg.get("temperature", config.LLM_TEMPERATURE),
    )


def _invoke(model, prompt: str, system: Optional[str]) -> str:
    """单次调用并返回回复原文。"""
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    resp = model.invoke(msgs)
    return str(getattr(resp, "content", resp)).strip()


def chat_text(prompt: str, system: Optional[str] = None,
              retries: int = config.LLM_RETRIES,
              use_bak: bool = True) -> str:
    """单次文本对话: 主模型重试 → 失败切备用 (连接失败兜底)。

    use_bak=False: 只调指定模型 (chat_json 解析失败切换时用, 避免双重切换)。
    """
    last_err: Exception | None = None
    for name, cfg in (("主模型", None), ("备用模型", config.LLM_BAK)):
        if cfg is None and name == "备用模型":
            continue
        if not use_bak and name == "备用模型":
            break
        model = get_model(cfg)
        for attempt in range(retries + 1):
            try:
                return _invoke(model, prompt, system)
            except Exception as exc:  # noqa: BLE001 - 网络/限流统一重试
                last_err = exc
                if attempt < retries:
                    print(f"[agent] {name} 调用失败 (第 {attempt + 1} 次重试): "
                          f"{exc}", flush=True)
        if config.LLM_BAK is not None and name == "主模型":
            print("[agent] 主模型失败, 切换到备用模型", flush=True)
    raise RuntimeError(f"LLM 调用失败: {last_err}")


def chat_json(prompt: str, system: Optional[str] = None,
              retries: int = config.LLM_RETRIES) -> Any:
    """对话并要求返回 JSON: 主模型 → 调用/解析失败切备用模型重试。

    主模型连接失败: chat_text(use_bak=True) 内部已切备用;
    主模型返回非 JSON: 本函数捕获后显式切备用 (use_bak=False 单次调用)。
    """
    for name, cfg in (("主模型", None), ("备用模型", config.LLM_BAK)):
        if cfg is None and name == "备用模型":
            continue
        try:
            text = chat_text(prompt, system=system, retries=retries,
                             use_bak=(name == "主模型"))
            for m in re_find_json(text):
                try:
                    return json.loads(m)
                except json.JSONDecodeError:
                    continue
            raise RuntimeError(
                f"LLM 回复无法解析为 JSON: {text[:200]!r} (原文已截断)")
        except Exception as exc:  # noqa: BLE001 - 调用/解析失败统一切备用
            if config.LLM_BAK is not None and name == "主模型":
                print(f"[agent] 主模型失败 ({exc}), 切换到备用模型", flush=True)
            elif name == "备用模型":
                raise
    raise RuntimeError("LLM 回复无法解析为 JSON")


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
