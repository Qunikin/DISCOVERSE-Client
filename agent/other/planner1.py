"""agent/planner.py — LLM 规划: 语言指令 → 有序任务计划 (模板 + 参数)。

流程: 模板清单 → LLM 结构化 JSON → 强校验 (模板白名单/参数枚举) →
校验失败重试 PLAN_RETRIES 次 → 仍失败 → 规则回退生成 → 调用方提示重输。

LLM 只负责"选模板 + 填参数", 不产生自由文本指令 — 与训练数据/场地函数
严格对齐 (参照 example/langchain_agent1.py 的白名单思路)。

新增功能:
1. 多任务拆解: parse_multiple_tasks() 将用户输入拆解为多个子任务
2. 规则后处理: validate_and_fix_plan() 修正 LLM 输出的错误
3. 规则回退: LLM 完全失败时使用纯规则生成规划
"""
from __future__ import annotations

import json
import re
from typing import List, Optional, Dict, Any

from agent import config
from agent import llm
from agent import renderer

_SYSTEM = (
    "你是移动操作机器人 MMK2 的任务规划器。用户会用中文描述搬运任务, "
    "你必须从给定的任务模板中选择最匹配的一个或多个, 并填入参数。"
    "只输出 JSON, 不要输出任何其他文字。"
)

# ============================================================
# 多任务拆解
# ============================================================

def parse_multiple_tasks(user_input: str) -> List[str]:
    """
    将用户输入解析为多个子任务列表
    
    支持的分隔符：
    - "然后"、"接着"、"之后"、"再"、"并且"、"同时"
    - 数字序号："1."、"2."、"一、"、"二、"
    - 逗号、句号等标点符号
    """
    user_input = user_input.strip()
    if not user_input:
        return []
    
    # 1. 先用分隔词分割
    separators = ["然后", "接着", "之后", "再", "并且", "同时", "；", ";", ".", "、", "首先", "其次", "最后"]
    pattern = "|".join([re.escape(s) for s in separators])
    tasks = re.split(pattern, user_input)
    
    # 2. 逗号 + 祈使动词 (把/将/请/让) → 新子任务
    tmp = []
    for t in tasks:
        parts = re.split(r'[,，]\s*(?=把|将|请|让)', t)
        tmp.extend(parts)
    tasks = tmp
    
    # 3. 如果分割后只有一个任务，尝试用句末标点分割
    if len(tasks) <= 1:
        tasks = re.split(r'[。？!！\n]', user_input)
        tasks = [t.strip(" ，。；;、\t\n") for t in tasks if t.strip()]
    
    # 清洗：去除空字符串、多余空格和首尾标点
    tasks = [t.strip(" ，。；;、\t\n") for t in tasks if t.strip()]
    
    # 过滤空任务和过短任务
    tasks = [t for t in tasks if len(t) > 1]
    
    return tasks


# ============================================================
# 规则匹配 (后处理/回退)
# ============================================================

# 任务关键词映射 (用于规则匹配)
TASK_KEYWORDS: Dict[str, List[str]] = {
    "taskA": ["桌面", "桌子", "桌上", "放到货架", "搬到货架", "放货架", "上架"],
    "taskB": ["货架", "放到桌面", "搬到桌面", "拿下架", "从货架", "取下", "拿到桌面"],
    "taskC": ["白障", "障碍物", "顶部", "白障顶部"],
    "taskD": ["桌面", "桌子", "桌面侧", "桌面右侧", "桌面左侧"],
    "taskE": ["返回", "结束", "回结束", "去结束", "回去"],
    "taskF": ["货架", "搬到货架", "转移货架", "货架到货架", "移到货架"],
}

# 颜色关键词
COLOR_KEYWORDS: Dict[str, List[str]] = {
    "box_pink": ["粉", "粉色", "粉红", "pink"],
    "box_yellow": ["黄", "黄色", "yellow"],
    "box_brown": ["棕", "棕色", "褐色", "brown"],
}

# 层数关键词
LEVEL_KEYWORDS: Dict[int, List[str]] = {
    1: ["第二层", "2层", "第2层", "二", "二层", "最底层"],
    2: ["第三层", "3层", "第3层", "三", "三层"],
    3: ["第四层", "4层", "第4层", "四", "四层"],
}

# 方向关键词
SIDE_KEYWORDS: Dict[str, List[str]] = {
    "left": ["左", "左侧", "左边"],
    "right": ["右", "右侧", "右边"],
}


def extract_template_by_rules(task_text: str) -> Optional[str]:
    """根据规则判断任务属于哪个模板"""
    task_text = task_text.lower()
    scores: Dict[str, int] = {t: 0 for t in TASK_KEYWORDS}
    
    for template, keywords in TASK_KEYWORDS.items():
        for kw in keywords:
            if kw in task_text:
                scores[template] += 1
    
    # 特殊判断：如果同时包含"货架"和"桌面"，需要区分 taskA/B/F
    has_shelf = "货架" in task_text
    has_table = "桌面" in task_text or "桌子" in task_text
    
    if has_shelf and has_table:
        # 如果同时包含，看具体表述
        if "放到货架" in task_text or "上架" in task_text:
            scores["taskA"] += 2
        elif "拿到桌面" in task_text or "下架" in task_text or "取下" in task_text:
            scores["taskB"] += 2
        elif "转移到" in task_text or "移动货架" in task_text:
            scores["taskF"] += 2
    
    # taskC 特殊判断：白障顶部
    if "白障" in task_text or "顶部" in task_text:
        scores["taskC"] += 3
    
    # 返回得分最高的模板
    if scores:
        best = max(scores, key=scores.get)
        if scores[best] > 0:
            return best
    return None


def extract_params_by_rules(task_text: str, template: str) -> Dict[str, Any]:
    """根据规则提取参数"""
    params: Dict[str, Any] = {}
    task_text_lower = task_text.lower()
    
    # 提取颜色
    found_color = False
    for color_id, keywords in COLOR_KEYWORDS.items():
        for kw in keywords:
            if kw in task_text_lower:
                params["target_body"] = color_id
                found_color = True
                break
        if found_color:
            break
    
    # 提取层数 (按出现顺序)
    found_levels = []
    for level, keywords in LEVEL_KEYWORDS.items():
        for kw in keywords:
            if kw in task_text_lower:
                found_levels.append(level)
                break
    
    if found_levels:
        if template == "taskF":
            # taskF 需要两个层数
            if len(found_levels) >= 2:
                params["level"] = found_levels[0]
                params["level_to"] = found_levels[1]
            elif len(found_levels) == 1:
                # 只有一个层数，使用默认值
                params["level"] = found_levels[0]
                params["level_to"] = found_levels[0]
        else:
            # 其他模板只需要一个层数
            params["level"] = found_levels[0]
    
    # 提取方向
    for side, keywords in SIDE_KEYWORDS.items():
        for kw in keywords:
            if kw in task_text_lower:
                params["side"] = side
                break
        if "side" in params:
            break
    
    
    return params


def generate_plan_by_rules(user_input: str) -> List[Dict[str, Any]]:
    """纯规则生成规划 (备用方案)"""
    tasks = parse_multiple_tasks(user_input)
    plan = []
    
    for task_text in tasks:
        template = extract_template_by_rules(task_text)
        if template:
            params = extract_params_by_rules(task_text, template)
            plan.append({"template": template, "params": params})
    
    # 如果规则也没匹配到，给默认任务 (返回结束区)
    if not plan:
        plan = [{"template": "taskE", "params": {}}]
    
    return plan


def validate_and_fix_plan(plan: List[Dict[str, Any]], user_input: str) -> List[Dict[str, Any]]:
    """
    验证并修正规划结果
    
    关键修复：如果 plan 长度小于拆解出的任务数，用规则补充缺失的任务
    """
    # 先拆解用户输入
    sub_tasks = parse_multiple_tasks(user_input)
    expected_count = len(sub_tasks)
    
    # 如果 plan 为空，直接用规则生成
    if not plan:
        return generate_plan_by_rules(user_input)
    
    # 如果 plan 长度小于期望的任务数，补充缺失的任务
    if len(plan) < expected_count:
        print(f"[agent] ⚠️ LLM 只生成了 {len(plan)} 个任务，期望 {expected_count} 个，用规则补充...", flush=True)
        
        # 用规则为每个子任务生成规划
        rule_plan = generate_plan_by_rules(user_input)
        
        # 如果规则生成的计划长度等于期望值，直接使用
        if len(rule_plan) == expected_count:
            return rule_plan
        
        # 否则，保留 LLM 生成的部分，用规则补充缺失的
        # 将 plan 转换为字典以便按索引访问
        plan_dict = {i: item for i, item in enumerate(plan)}
        
        # 用规则补充缺失的任务
        for i in range(expected_count):
            if i not in plan_dict:
                # 为第 i 个子任务用规则生成
                if i < len(sub_tasks):
                    task_text = sub_tasks[i]
                    template = extract_template_by_rules(task_text)
                    if template:
                        params = extract_params_by_rules(task_text, template)
                        plan_dict[i] = {"template": template, "params": params}
        
        # 按索引排序
        plan = [plan_dict[i] for i in range(expected_count) if i in plan_dict]
    
    # 检查并修正每个任务
    fixed_plan = []
    for i, item in enumerate(plan):
        template = item.get("template", "")
        params = item.get("params", {})
        
        # 检查模板是否合法
        if template not in renderer.TEMPLATE_PARAMS:
            # 尝试用规则修复
            if i < len(sub_tasks):
                task_text = sub_tasks[i]
                fixed_template = extract_template_by_rules(task_text)
                if fixed_template:
                    template = fixed_template
                    params = extract_params_by_rules(task_text, template)
                else:
                    continue
            else:
                continue
        
        # 检查参数是否完整/合法
        err = renderer.validate_params(template, params)
        if err:
            # 参数不合法，用规则重新提取
            if i < len(sub_tasks):
                params = extract_params_by_rules(sub_tasks[i], template)
        
        # 再次验证，如果仍然不合法则跳过
        err = renderer.validate_params(template, params)
        if err is None:
            fixed_plan.append({"template": template, "params": params})
    
    # 如果修正后仍然为空，用规则生成
    if not fixed_plan:
        return generate_plan_by_rules(user_input)
    
    # 如果修正后的计划长度仍然小于期望，用规则补充
    if len(fixed_plan) < expected_count:
        rule_plan = generate_plan_by_rules(user_input)
        if len(rule_plan) == expected_count:
            return rule_plan
        # 合并：已有 fixed_plan + 规则生成的补充
        existing_templates = {item["template"] for item in fixed_plan}
        for item in rule_plan:
            if item["template"] not in existing_templates:
                fixed_plan.append(item)
                existing_templates.add(item["template"])
    
    return fixed_plan


def print_task_analysis(user_input: str, plan: List[Dict[str, Any]]) -> None:
    """打印任务分析结果 (调试/可视化用)"""
    tasks = parse_multiple_tasks(user_input)
    
    # 取最大长度
    num_tasks = max(len(tasks), len(plan))
    
    print("\n" + "=" * 60)
    print(f"📋 共解析出 {len(tasks)} 个子任务，生成 {len(plan)} 个模板:")
    print("=" * 60)
    
    for i in range(num_tasks):
        task_text = tasks[i] if i < len(tasks) else "[未解析]"
        template = plan[i]["template"] if i < len(plan) else "?"
        params = plan[i]["params"] if i < len(plan) else {}
        
        print(f"任务{i+1}: {task_text}")
        print(f"  └─ 模板: {template}")
        if params:
            params_str = ", ".join([f"{k}={v}" for k, v in params.items()])
            print(f"     参数: {params_str}")
    print("=" * 60 + "\n")


# ============================================================
# 模板目录
# ============================================================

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
        "  level ∈ 1 | 2 | 3       (货架层: 第二/三/四层 → 1/2/3, 1 基索引)\n"
        "  level_to ∈ 1 | 2 | 3    (taskF 目标层)\n"
        "  side ∈ left | right     (桌面左/右侧)\n"
        "层号映射: 用户说'第2层/第二层/最底层'=1, '第3层'=2, '第4层'=3。\n"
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
        "规则:\n"
        "1. 子任务保持用户描述的执行顺序\n"
        "2. 模板与任务的对应: 桌面→货架=taskA; 货架→桌面侧=taskB; "
        "白障顶部→货架侧=taskC; 桌面→桌面侧=taskD; 返回结束区=taskE; "
        "货架→货架=taskF\n"
        "3. 用户未明确说明的参数, 按最合理的默认值 (例如只说'放到货架' "
        "默认 level=2)\n"
        "4. 参数必须使用上面给出的合法取值, 不要发明新值\n"
    )


# ============================================================
# 主入口
# ============================================================

def plan(user_input: str, task_dir=None,
         retries: int | None = None,
         use_rules_fallback: bool = True,
         verbose: bool = True) -> Optional[List[Dict[str, Any]]]:
    """
    规划: 指令 → [{template, params}]
    
    Args:
        user_input: 用户指令 (中文)
        task_dir: 模板目录 (默认 config.TASK_DIR)
        retries: LLM 重试次数 (默认 config.PLAN_RETRIES)
        use_rules_fallback: 是否在模型失败时使用规则回退 (默认 True)
        verbose: 是否打印任务分析 (默认 True)
    
    Returns:
        规划列表，失败返回 None
    """
    task_dir = task_dir or config.TASK_DIR
    retries = config.PLAN_RETRIES if retries is None else retries
    
    # 先拆解多任务 (用于后续分析和规则回退)
    sub_tasks = parse_multiple_tasks(user_input)
    if verbose and len(sub_tasks) > 1:
        print(f"[agent] 检测到 {len(sub_tasks)} 个子任务", flush=True)
    
    catalog = _template_catalog(task_dir)
    
    # 尝试 LLM 规划
    for attempt in range(retries + 1):
        try:
            data = llm.chat_json(_build_prompt(user_input, catalog),
                                 system=_SYSTEM, retries=0)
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
            
            # 验证并修正 (关键：会补充缺失的任务)
            plan_items = validate_and_fix_plan(plan_items, user_input)
            
            if verbose:
                print_task_analysis(user_input, plan_items)
            
            return plan_items
            
        except Exception as exc:
            print(f"[agent] 规划失败 (第 {attempt + 1}/{retries + 1} 次): {exc}",
                  flush=True)
            if attempt >= retries:
                if use_rules_fallback:
                    print("[agent] LLM 规划失败，使用规则回退生成...", flush=True)
                    plan_items = generate_plan_by_rules(user_input)
                    if verbose:
                        print_task_analysis(user_input, plan_items)
                    return plan_items
                return None
    
    return None


def plan_to_text(plan: List[Dict[str, Any]]) -> str:
    """计划 → 人类可读摘要 (日志/回显用)"""
    parts = []
    for i, item in enumerate(plan, 1):
        p = item["params"]
        parts.append(f"{i}. {item['template']} {json.dumps(p, ensure_ascii=False)}")
    return "; ".join(parts)