"""agent/planner.py — LLM 规划: 语言指令 → 有序任务计划 (模板 + 参数)。

流程: 规则拆解多任务 → LLM 结构化 JSON → 强校验 (模板白名单/参数枚举) →
规则修正 (补充 LLM 漏拆的任务) → 校验失败重试 → 规则回退生成。

LLM 只负责"选模板 + 填参数", 不产生自由文本指令 — 与训练数据/场地函数
严格对齐 (参照 example/langchain_agent1.py 的白名单思路)。
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from agent import config
from agent import llm
from agent import renderer

_SYSTEM = (
    "你是移动操作机器人 MMK2 的任务规划器。用户会用中文描述搬运任务, "
    "你必须从给定的任务模板中选择最匹配的一个或多个, 并填入参数。"
    "只输出 JSON, 不要输出任何其他文字。"
)

# ── 规则拆解: 多任务指令 → 子任务列表 ──────────────────────────────────────

_SEPARATORS = ["然后", "接着", "之后", "再", "并且", "同时",
               "；", ";", ".", "、", "首先", "其次", "最后"]


def parse_multiple_tasks(user_input: str) -> List[str]:
    """将用户输入拆解为多个子任务 (支持连接词/序号/逗号+祈使动词)。"""
    user_input = user_input.strip()
    if not user_input:
        return []

    pattern = "|".join(re.escape(s) for s in _SEPARATORS)
    tasks = re.split(pattern, user_input)

    # 逗号 + 祈使动词 (把/将/请/让) → 新子任务 ("…，把…，把…")
    tmp = []
    for t in tasks:
        parts = re.split(r'[,，]\s*(?=把|将|请|让)', t)
        tmp.extend(parts)
    tasks = tmp

    # 只有一个任务时尝试句末标点分割
    if len(tasks) <= 1:
        tasks = re.split(r'[。？!！\n]', user_input)

    tasks = [t.strip(" ，。；;、\t\n") for t in tasks if t.strip()]
    return [t for t in tasks if len(t) > 1]


# ── 规则匹配 (模板/参数提取; 用于漏拆补充与失败回退) ──────────────────────

#: 模板关键词 (得分制)
TASK_KEYWORDS: Dict[str, List[str]] = {
    "taskA": ["放到货架", "搬到货架", "放货架", "上架", "移到货架"],
    "taskB": ["放到桌面", "搬到桌面", "拿到桌面", "拿下架", "取下"],
    "taskC": ["白障", "障碍物", "顶部"],
    "taskD": ["桌面右侧", "桌面左侧", "桌面侧"],
    "taskE": ["返回", "结束区", "回去"],
    "taskF": ["货架到货架", "转移货架", "移到货架"],
}

#: 颜色关键词
COLOR_KEYWORDS: Dict[str, List[str]] = {
    "box_pink": ["粉", "pink"],
    "box_yellow": ["黄", "yellow"],
    "box_brown": ["棕", "褐", "brown"],
}

#: 层数关键词 (level 是层板序号 = 用户说的层数 - 1)
LEVEL_KEYWORDS: Dict[int, List[str]] = {
    1: ["第二层", "第2层", "2层", "二层", "最底层"],
    2: ["第三层", "第3层", "3层", "三层"],
    3: ["第四层", "第4层", "4层", "四层"],
}

#: 方向关键词
SIDE_KEYWORDS: Dict[str, List[str]] = {
    "left": ["左"],
    "right": ["右"],
}


def extract_template_by_rules(task_text: str) -> Optional[str]:
    """规则判断子任务属于哪个模板 (得分制)。"""
    text = task_text.lower()
    scores: Dict[str, int] = {}
    for template, keywords in TASK_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text)
        if score:
            scores[template] = score

    # 白障顶部 → taskC 加权
    if "白障" in text or "顶部" in text:
        scores["taskC"] = scores.get("taskC", 0) + 3

    has_shelf = "货架" in text
    has_table = "桌面" in text or "桌子" in text

    # 起点判定 (taskB/D 都是"放到桌面", 靠起点区分)
    if has_table and any(kw in text for kw in ("放到桌面", "搬到桌面", "拿到桌面")):
        if has_shelf:
            scores["taskB"] = scores.get("taskB", 0) + 3   # 货架→桌面
        elif "桌面右" in text or "桌面左" in text or "桌面侧" in text:
            scores["taskD"] = scores.get("taskD", 0) + 3   # 桌面→桌面侧
        else:
            scores["taskB"] = scores.get("taskB", 0) + 1   # 默认桌面

    # 货架 → 货架 (需两个货架位置: "货架"≥2 次或含"货架到货架/转移")
    if has_shelf and not has_table and (
            text.count("货架") >= 2 or "货架到货架" in text):
        scores["taskF"] = scores.get("taskF", 0) + 2

    if not scores:
        return None
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else None


def extract_params_by_rules(task_text: str, template: str) -> Dict[str, Any]:
    """规则提取参数: 颜色/层数/方向。"""
    params: Dict[str, Any] = {}
    text = task_text.lower()

    for color_id, keywords in COLOR_KEYWORDS.items():
        if any(kw in text for kw in keywords):
            params["target_body"] = color_id
            break

    # 层数按出现顺序收集 (taskF 需要起点+终点)
    found = []
    for level, keywords in LEVEL_KEYWORDS.items():
        if any(kw in text for kw in keywords):
            found.append(level)
    if found:
        if template == "taskF":
            params["level"] = found[0]
            params["level_to"] = found[1] if len(found) > 1 else found[0]
        else:
            params["level"] = found[0]

    for side, keywords in SIDE_KEYWORDS.items():
        if any(kw in text for kw in keywords):
            params["side"] = side
            break

    return params


def generate_plan_by_rules(user_input: str) -> List[Dict[str, Any]]:
    """纯规则规划 (LLM 失败回退): 拆解 → 模板 → 参数 → 白名单校验。"""
    plan = []
    for task_text in parse_multiple_tasks(user_input):
        template = extract_template_by_rules(task_text)
        if not template:
            continue
        params = extract_params_by_rules(task_text, template)
        # 缺参补默认 (颜色 box_pink / 层数 2 / taskF 终点同起点)
        if "target_body" in renderer.TEMPLATE_PARAMS[template]:
            params.setdefault("target_body", "box_pink")
        if "level" in renderer.TEMPLATE_PARAMS[template]:
            params.setdefault("level", 2)
        if "level_to" in renderer.TEMPLATE_PARAMS[template]:
            params.setdefault("level_to", params.get("level", 2))
        if "side" in renderer.TEMPLATE_PARAMS[template]:
            params.setdefault("side", "left")
        if renderer.validate_params(template, params) is None:
            plan.append({"template": template, "params": params})
    if not plan:
        plan = [{"template": "taskE", "params": {}}]  # 兜底: 返回结束区
    return plan


def validate_and_fix_plan(plan: List[Dict[str, Any]],
                          user_input: str) -> List[Dict[str, Any]]:
    """LLM 规划后处理: 漏拆补充 + 非法模板/参数修正 (规则兜底)。"""
    sub_tasks = parse_multiple_tasks(user_input)
    expected = len(sub_tasks)

    if not plan:
        return generate_plan_by_rules(user_input)

    # 漏拆: LLM 只生成部分任务 → 规则补充
    if len(plan) < expected:
        rule_plan = generate_plan_by_rules(user_input)
        if len(rule_plan) == expected:
            print(f"[agent] LLM 漏拆任务 ({len(plan)}/{expected}), 规则补充",
                  flush=True)
            return rule_plan
        # 缺失位按子任务规则补
        for i in range(expected):
            if i >= len(plan):
                if i < len(sub_tasks):
                    template = extract_template_by_rules(sub_tasks[i])
                    if template:
                        plan.append({"template": template,
                                     "params": extract_params_by_rules(
                                         sub_tasks[i], template)})

    # 逐项修正 (非法模板/参数 → 规则重提)
    fixed = []
    for i, item in enumerate(plan):
        template = item.get("template", "")
        params = item.get("params", {})
        if template not in renderer.TEMPLATE_PARAMS and i < len(sub_tasks):
            template = extract_template_by_rules(sub_tasks[i]) or template
        if renderer.validate_params(template, params) is not None:
            if i < len(sub_tasks):
                params = extract_params_by_rules(sub_tasks[i], template)
        if renderer.validate_params(template, params) is None:
            fixed.append({"template": template, "params": params})
    plan = fixed or generate_plan_by_rules(user_input)

    # 修正后仍比期望少 → 规则补齐
    if len(plan) < expected:
        existing = {p["template"] for p in plan}
        for item in generate_plan_by_rules(user_input):
            if item["template"] not in existing:
                plan.append(item)
                existing.add(item["template"])
    return plan


def print_task_analysis(user_input: str, plan: List[Dict[str, Any]]) -> None:
    """打印任务分析 (子任务 ↔ 模板 ↔ 参数 对照)。"""
    tasks = parse_multiple_tasks(user_input)
    print("\n" + "=" * 60)
    print(f"共解析出 {len(tasks)} 个子任务, 生成 {len(plan)} 个模板:")
    print("=" * 60)
    for i in range(max(len(tasks), len(plan))):
        task_text = tasks[i] if i < len(tasks) else "[未解析]"
        template = plan[i]["template"] if i < len(plan) else "?"
        params = plan[i]["params"] if i < len(plan) else {}
        print(f"任务{i + 1}: {task_text}")
        print(f"  └─ 模板: {template} {params if params else ''}")
    print("=" * 60 + "\n")


# ── 模板目录 / prompt ─────────────────────────────────────────────────────────


def _template_catalog(task_dir) -> str:
    temps = renderer.parse_templates(task_dir)
    lines = []
    for name, info in sorted(temps.items()):
        params_desc = ", ".join(renderer.TEMPLATE_PARAMS[name]) or "无参数"
        lines.append(f"- {name}: {info['desc']} | 参数: {params_desc}")
    return "\n".join(lines)


def _param_guide() -> str:
    return (
        "参数取值约束:\n"
        "  target_body ∈ box_pink | box_yellow | box_brown (粉/黄/棕)\n"
        "  level ∈ 1 | 2 | 3       (可用层板序号: 第二层=1, 第三层=2, 第四层=3)\n"
        "  level_to ∈ 1 | 2 | 3    (taskF 目标层板序号, 同上)\n"
        "  side ∈ left | right     (桌面左/右侧)\n"
        "层号映射 (极易出错, 务必注意): level 是层板序号, 不是用户说的层数!\n"
        "  '第二层/第2层' → level 1; '第三层/第3层' → level 2; '第四层/第4层' → level 3\n"
        "  即 level = 用户说的层数 - 1。示例: '第4层' → level 3, '第2层' → level 1。\n"
    )


def _build_prompt(user_input: str, catalog: str) -> str:
    return (
        "以下是可用的任务模板:\n"
        f"{catalog}\n\n"
        f"{_param_guide()}\n"
        "用户任务(中文):\n"
        f"{user_input}\n\n"
        "请把用户任务拆解为 1 个或多个有序子任务, 每个子任务选择一个最匹配的模板。"
        "输出格式 (严格 JSON, 不要任何其他内容):\n"
        '{"tasks": [{"template": "taskA", "params": {"target_body": "box_pink", '
        '"level": 3}}]}\n'
        "示例 (输入 → 输出):\n"
        "  把桌面的粉色盒子放到货架第4层 → "
        '{"tasks": [{"template": "taskA", "params": {"target_body": "box_pink", "level": 3}}]}\n'
        "  把货架第3层的棕色盒子放到桌面左侧 → "
        '{"tasks": [{"template": "taskB", "params": {"level": 2, "target_body": "box_brown", "side": "left"}}]}\n'
        "  把桌面的黄色盒子放到货架第2层 → "
        '{"tasks": [{"template": "taskA", "params": {"target_body": "box_yellow", "level": 1}}]}\n'
        "规则:\n"
        "1. 子任务保持用户描述的执行顺序\n"
        "2. 模板与任务的对应: 桌面→货架=taskA; 货架→桌面侧=taskB; "
        "白障顶部→货架侧=taskC; 桌面→桌面侧=taskD; 返回结束区=taskE; "
        "货架→货架=taskF\n"
        "3. 用户未明确说明的参数, 按最合理的默认值 (例如只说'放到货架' "
        "默认 level=2)\n"
        "4. 参数必须使用上面给出的合法取值, 不要发明新值\n"
    )


def plan(user_input: str, task_dir=None,
         retries: int | None = None,
         use_rules_fallback: bool = True,
         verbose: bool = False) -> Optional[List[dict]]:
    """规划: 指令 → [{template, params}]。

    - LLM 输出经 validate_and_fix_plan 后处理 (漏拆补充/非法修正)
    - 校验不过自动重试; 最终失败 → 规则回退 (use_rules_fallback) 或 None
    """
    task_dir = task_dir or config.TASK_DIR
    retries = config.PLAN_RETRIES if retries is None else retries
    catalog = _template_catalog(task_dir)

    sub_tasks = parse_multiple_tasks(user_input)
    if verbose and len(sub_tasks) > 1:
        print(f"[agent] 检测到 {len(sub_tasks)} 个子任务", flush=True)

    for attempt in range(retries + 1):
        try:
            data = llm.chat_json(_build_prompt(user_input, catalog),
                                 system=_SYSTEM)
            tasks = data.get("tasks") if isinstance(data, dict) else None
            if not isinstance(tasks, list) or not tasks:
                raise ValueError("LLM 输出缺少非空 tasks 列表")
            plan_items = []
            for item in tasks:
                if not isinstance(item, dict):
                    raise ValueError("tasks 元素不是对象")
                template = str(item.get("template", ""))
                params = item.get("params") or {}
                if not isinstance(params, dict):
                    raise ValueError(f"{template} 的 params 不是对象")
                err = renderer.validate_params(template, params)
                if err:
                    raise ValueError(err)
                plan_items.append({"template": template, "params": params})
            plan_items = validate_and_fix_plan(plan_items, user_input)
            if verbose:
                print_task_analysis(user_input, plan_items)
            return plan_items
        except Exception as exc:  # noqa: BLE001 - LLM 输出不规范/网络错误统一重试
            print(f"[agent] 规划失败 (第 {attempt + 1}/{retries + 1} 次): {exc}",
                  flush=True)
            if attempt >= retries:
                if use_rules_fallback:
                    print("[agent] LLM 规划失败, 使用规则回退生成...", flush=True)
                    plan_items = generate_plan_by_rules(user_input)
                    if verbose:
                        print_task_analysis(user_input, plan_items)
                    return plan_items
                return None
    return None


def plan_to_text(plan: List[dict]) -> str:
    """计划 → 人类可读摘要 (日志/回显用)。"""
    parts = []
    for i, item in enumerate(plan, 1):
        p = item["params"]
        parts.append(f"{i}. {item['template']} {json.dumps(p, ensure_ascii=False)}")
    return "; ".join(parts)
