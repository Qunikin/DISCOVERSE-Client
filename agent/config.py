"""agent/config.py — 配置加载器 (外部 agent/agent.yaml, 强制完整)。

agent.yaml 必须存在且包含全部必需键, 缺失/损坏直接抛 RuntimeError 
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

AGENT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = AGENT_DIR / "agent.yaml"

#: 必需键清单 (缺失任一键即报错)
_REQUIRED = {
    ("llm", "model"): str,
    ("llm", "base_url"): str,
    ("llm", "api_key"): str,
    ("llm", "temperature"): float,
    ("task", "dir"): str,
    ("task", "output_yaml"): str,
    ("interrupt", "key"): str,
    ("interrupt", "words"): list,
    ("interrupt", "exit_words"): list,
    ("retries", "llm"): int,
    ("retries", "plan"): int,
}


def _get(node: dict, keys: tuple) -> object:
    cur: object = node
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _load() -> dict:
    if not CONFIG_PATH.exists():
        raise RuntimeError(f"agent 配置缺失: {CONFIG_PATH} (请创建)")
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as fp:
            data = yaml.safe_load(fp) or {}
        if not isinstance(data, dict):
            raise ValueError("配置根不是映射")
    except Exception as exc:  # noqa: BLE001 - yaml 语法/IO 错误统一上抛
        raise RuntimeError(f"agent 配置解析失败: {CONFIG_PATH} ({exc})") from exc

    missing = [k for k in _REQUIRED if _get(data, k) is None]
    if missing:
        raise RuntimeError(
            f"agent 配置缺少必需键: {missing} (请检查 {CONFIG_PATH})")
    return data


_CFG = _load()

LLM_MODEL = _CFG["llm"]["model"]
LLM_BASE_URL = _CFG["llm"]["base_url"]
LLM_API_KEY = os.environ.get("LLM_API_KEY") or _CFG["llm"]["api_key"]
LLM_TEMPERATURE = float(_CFG["llm"]["temperature"])

#: 备用模型配置 (llm_bak 为可选键; 缺失 = 无备用, 主模型失败即报错)
LLM_BAK = None
_bak = _get(_CFG, ("llm_bak",))
if isinstance(_bak, dict) and _bak.get("model") and _bak.get("base_url"):
    LLM_BAK = {
        "model": str(_bak["model"]),
        "base_url": str(_bak["base_url"]),
        "api_key": str(_bak.get("api_key", "")),
        "temperature": float(_bak.get("temperature", LLM_TEMPERATURE)),
    }

TASK_DIR = AGENT_DIR / _CFG["task"]["dir"]
OUTPUT_YAML = _CFG["task"]["output_yaml"]

INTERRUPT_KEY = _CFG["interrupt"]["key"]
INTERRUPT_WORDS = tuple(_CFG["interrupt"]["words"])
EXIT_WORDS = tuple(_CFG["interrupt"]["exit_words"])

LLM_RETRIES = int(_CFG["retries"]["llm"])
PLAN_RETRIES = int(_CFG["retries"]["plan"])
