"""agent/renderer.py — 模板渲染: task/*.yaml 占位符替换 + 多任务拼接 + 原子写。

纯标准库 + 复用 control.sequence 的 manip/字段白名单 (无 langchain 依赖)。

占位符约定 (与 taskA~F 模板一致):
    <target_body>    → box_pink / box_yellow / box_brown   (裸标识符)
    <shelf(x)>       → shelf(1|2|3)                        (裸表达式)
    <shelf_left(x)>  → shelf_left(1|2|3)                   (taskC 专用)
    <shelf(y)>       → shelf(1|2|3)                        (taskF 目标层)
    <table(x)>       → "table('left'|'right')"             (带引号表达式)

渲染产物写前做 yaml 解析 + manip/字段白名单预校验 (与 SequenceRunner._make_step
同源), 防止把坏 yaml 交给状态机 (启动即 ValueError)。
"""
from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import yaml

# 复用状态机同一份 manip/字段白名单 (control.sequence 无 mujoco/ROS 依赖)
from control.sequence import _STEP_FUNCS

#: 模板文件名 → 所需参数 (渲染前按此校验参数齐全)
TEMPLATE_PARAMS: Dict[str, List[str]] = {
    "taskA": ["target_body", "level"],              # 桌面 → 货架
    "taskB": ["level", "target_body", "side"],      # 货架 → 桌面侧
    "taskC": ["target_body", "level"],              # 白障顶 → 货架侧
    "taskD": ["target_body", "side"],               # 桌面 → 桌面侧
    "taskE": [],                                    # 返回结束区
    "taskF": ["level", "target_body", "level_to"],  # 货架 → 货架
}

#: 参数合法值枚举 (planner/renderer 共用, 强校验)
BODY_CHOICES = ("box_pink", "box_yellow", "box_brown")
LEVEL_CHOICES = (1, 2, 3)
SIDE_CHOICES = ("left", "right")

#: 参数键 → (取值集合, 渲染函数)
_PARAM_RENDERERS = {
    "target_body": (BODY_CHOICES, lambda v: str(v)),
    "level":       (LEVEL_CHOICES, lambda v: f"shelf({int(v)})"),
    "level_to":    (LEVEL_CHOICES, lambda v: f"shelf({int(v)})"),
    "side":        (SIDE_CHOICES, lambda v: f"\"table('{v}')\""),
}

#: 占位符匹配: <target_body> / <shelf(x)> / <shelf_left(x)> / <shelf(y)> / <table(x)>
_PLACEHOLDER_RE = re.compile(r"<([a-z_]+(?:\([a-z]\))?)>")


def render_placeholder(kind: str, params: dict) -> str:
    """渲染单个占位符 (kind ∈ target_body/shelf(x)/shelf_left(x)/shelf(y)/table(x))。"""
    if kind == "target_body":
        return str(params["target_body"])
    if kind == "shelf(x)":
        return f"shelf({int(params['level'])})"
    if kind == "shelf_left(x)":
        return f"shelf_left({int(params['level'])})"
    if kind == "shelf(y)":
        return f"shelf({int(params['level_to'])})"
    if kind == "table(x)":
        return f"\"table('{params['side']}')\""
    raise ValueError(f"未知占位符: {kind}")


def render_task(template_text: str, params: dict) -> str:
    """渲染单任务模板文本: 替换全部占位符, 其余原样保留。"""
    return _PLACEHOLDER_RE.sub(
        lambda m: render_placeholder(m.group(1), params), template_text)


def parse_templates(task_dir: Path) -> Dict[str, dict]:
    """扫描 task 目录, 从文件首行 ``#*taskX ...`` 提取模板描述。

    仅收录 TEMPLATE_PARAMS 中注册的模板 (其余视为非任务模板忽略)。
    """
    out: Dict[str, dict] = {}
    for p in sorted(task_dir.glob("task*.yaml")):
        name = p.stem
        if name not in TEMPLATE_PARAMS:
            continue
        desc = ""
        with open(p, "r", encoding="utf-8") as fp:
            first = fp.readline().strip()
            if first.startswith("#*"):
                desc = first[2:].strip()
        placeholders = []
        if "target_body" in TEMPLATE_PARAMS[name]:
            placeholders.append("target_body")
        if "level" in TEMPLATE_PARAMS[name]:
            placeholders.append("shelf_left(x)" if name == "taskC" else "shelf(x)")
        if "level_to" in TEMPLATE_PARAMS[name]:
            placeholders.append("shelf(y)")
        if "side" in TEMPLATE_PARAMS[name]:
            placeholders.append("table(x)")
        out[name] = {"path": str(p), "desc": desc, "placeholders": placeholders}
    return out


def validate_params(template: str, params: dict) -> Optional[str]:
    """校验单任务参数: 齐全 + 值枚举合法。返回错误描述或 None。"""
    if template not in TEMPLATE_PARAMS:
        return f"未知模板: {template}"
    required = TEMPLATE_PARAMS[template]
    for key in required:
        if key not in params or params[key] in (None, ""):
            return f"模板 {template} 缺少参数 {key}"
    for key, value in params.items():
        if key not in required:
            return f"模板 {template} 含多余参数 {key}"
        choices, _ = _PARAM_RENDERERS[key]
        if key in ("level", "level_to"):
            try:
                ok = int(value) in choices
            except (TypeError, ValueError):
                ok = False
        else:
            ok = value in choices
        if not ok:
            return f"模板 {template} 参数 {key}={value!r} 不在合法值 {choices}"
    return None


def _validate_yaml(text: str, source: str) -> None:
    """写前预校验: yaml 可解析 + 每个 step 的 manip/字段命中白名单。

    与 control/sequence.py SequenceRunner._make_step 同源 (未知 manip /
    未知字段 → ValueError), 渲染层提前拦截, 避免启动即崩。
    """
    data = yaml.safe_load(text)
    if not isinstance(data, dict) or not data:
        raise ValueError(f"{source}: 渲染产物为空或非 yaml 映射")
    for tkey, steps in data.items():
        if not isinstance(steps, dict):
            raise ValueError(f"{source}: {tkey} 不是步骤映射")
        for skey, entry in steps.items():
            if not isinstance(entry, dict) or "manip" not in entry:
                raise ValueError(f"{source}: {tkey}[{skey}] 缺少 manip 字段")
            manip = str(entry["manip"])
            if manip not in _STEP_FUNCS:
                raise ValueError(f"{source}: {tkey}[{skey}] 未知 manip '{manip}'")
            _, allowed = _STEP_FUNCS[manip]
            unknown = set(entry) - allowed - {"manip", "settle", "timeout"}
            if unknown:
                raise ValueError(
                    f"{source}: {tkey}[{skey}] manip '{manip}' 不支持字段 {unknown}")


def render_multi(plan: List[dict], task_dir: Path, out_path: str) -> str:
    """渲染多任务计划 → 拼接重编号 (task0..N-1) → 原子写 out_path。

    plan: [{"template": "taskA", "params": {...}}, ...] (planner 校验过的)
    写前预校验 (yaml + 白名单), 失败抛 ValueError (调用方提示重输)。
    returns: 渲染后的完整文本。
    """
    blocks: List[str] = []
    for i, item in enumerate(plan):
        template = item["template"]
        params = item.get("params", {})
        err = validate_params(template, params)
        if err:
            raise ValueError(f"任务 {i + 1}: {err}")
        tpath = task_dir / f"{template}.yaml"
        if not tpath.exists():
            raise ValueError(f"任务 {i + 1}: 模板文件缺失 {tpath}")
        with open(tpath, "r", encoding="utf-8") as fp:
            text = fp.read()
        rendered = render_task(text, params)
        # 任务键重编号: task0 → task{i} (多任务连续执行)
        rendered = re.sub(r"^task\d+:", f"task{i}:", rendered, count=1,
                          flags=re.MULTILINE)
        blocks.append(rendered)

    # 合并: 首块保留模板头注释, 其余块去掉 #* 头注释行
    parts = []
    for i, block in enumerate(blocks):
        lines = block.splitlines()
        if i > 0:
            lines = [ln for ln in lines if not ln.strip().startswith("#*")]
        parts.append("\n".join(lines))
    text = "\n\n".join(parts).rstrip() + "\n"

    _validate_yaml(text, out_path)
    _atomic_write(out_path, text)
    return text


def _atomic_write(path: str, text: str) -> None:
    """原子写: 同目录 tmp + os.replace (崩溃不留下半截文件)。

    写后 chmod 0o666: 容器内 root 属主 → 宿主用户可读 (同 client.py
    日志目录 chmod 0o777 的做法, 否则容器重启后宿主读不了 yaml)。
    """
    path = os.path.abspath(path)
    d = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".agent_", suffix=".yaml.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            fp.write(text)
        os.chmod(tmp, 0o666)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
