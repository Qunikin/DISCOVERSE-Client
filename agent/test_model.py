"""agent/test_model.py — 微调模型效果测试脚本 (真实 LLM 调用)。

用途: 对比/验证不同模型 (如微调模型 vs 原模型) 对各类中文指令的
规划输出质量。直接调用真实 API (需网络 + 有效 API Key), 打印每个
用例的原始回复与解析结果, 便于人工评估。

用法:
    # 全部用例 (6 个标准场景 + 2 个边界观察)
    python agent/test_model.py

    # 只跑单条指令 (任意中文)
    python agent/test_model.py "把货架第3层的棕色盒子放到桌面左侧"

    # 只打印原始回复 (不解析)
    python agent/test_model.py --raw "把桌面的黄色盒子放到货架第3层，然后把棕色盒子放到桌面右侧"

依赖: 已配置 agent/agent.yaml (LLM 模型/Key); 改模型名即可对比。
退出码: 0=全部标准用例通过, 1=有未通过 (边界用例仅观察不计分)。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 项目根 (agent 包所在): 保证 import agent 可用
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import llm, planner  # noqa: E402
import agent.planner as P  # noqa: E402

#: 测试用例集: (说明, 指令, 期望 [(模板, 参数子集), ...] 按任务顺序)
#: 期望参数只断言子集 (模型可能给出额外合理参数, 不允许则校验层会拦截)
CASES = [
    ("桌面粉盒 → 货架第4层",
     "把桌面的粉色盒子放到货架第4层",
     [("taskA", {"target_body": "box_pink", "level": 3})]),
    ("货架第3层棕盒 → 桌面左侧",
     "把货架第3层的棕色盒子放到桌面左侧",
     [("taskB", {"level": 2, "target_body": "box_brown", "side": "left"})]),
    ("返回结束区 (无参数)",
     "返回结束区",
     [("taskE", {})]),
    ("多任务: 黄盒→货架第3层, 棕盒→桌面右侧",
     "把桌面的黄色盒子放到货架第3层，然后把棕色盒子放到桌面右侧",
     [("taskA", {"target_body": "box_yellow", "level": 2}),
      ("taskD", {"target_body": "box_brown", "side": "right"})]),
    ("白障顶黄盒 → 货架第2层左侧",
     "把白障顶部的黄色盒子放到货架第2层的左侧",
     [("taskC", {"target_body": "box_yellow", "level": 1})]),
    ("货架第2层粉盒 → 货架第4层",
     "把货架第2层的粉色盒子放到货架第4层",
     [("taskF", {"level": 1, "target_body": "box_pink", "level_to": 3})]),
]

#: 边界用例 (观察用, 不判成败): 模型会把非法输入纠正为最近合法值;
#: 非法枚举的直接拦截由 tests/test_agent_planner.py 覆盖。
EDGE_CASES = [
    ("非法颜色 (模型应纠正)", "把绿色的盒子放到货架上"),
    ("非法层号 (模型应纠正)", "把桌面的粉色盒子放到货架第9层"),
]


def run_case(desc: str, instruction: str, want: list) -> bool:
    """单用例: 原始回复 + 解析结果 + 逐任务期望比对。返回是否通过。

    want: [(模板, 参数子集), ...] 按任务顺序; 参数只断言子集。
    """
    print(f"\n▶ {desc}\n  指令: {instruction}")
    try:
        raw = llm.chat_text(P._build_prompt(instruction, P._template_catalog(
            planner.config.TASK_DIR)), system=P._SYSTEM, retries=0)
    except Exception as exc:  # noqa: BLE001 - 网络/模型错误
        print(f"  ✗ LLM 调用失败: {exc}")
        return False
    plan = planner.plan(instruction, retries=0)
    print(f"  原始回复: {raw}")
    if plan is None:
        print("  解析结果: None (校验失败)")
        return False
    print(f"  解析结果: {json.dumps(plan, ensure_ascii=False)}")
    if len(plan) != len(want):
        print(f"  ✗ 期望 {len(want)} 个任务, 实际 {len(plan)}")
        return False
    ok = True
    for i, (item, (tpl, params)) in enumerate(zip(plan, want)):
        if item["template"] != tpl:
            print(f"  ✗ 任务{i + 1}: 期望模板 {tpl}, 实际 {item['template']}")
            ok = False
            continue
        for k, v in params.items():
            if item["params"].get(k) != v:
                print(f"  ✗ 任务{i + 1} ({tpl}): 期望参数 {k}={v},"
                      f" 实际 {item['params'].get(k)}")
                ok = False
    if ok:
        print("  ✓ 通过")
    return ok


def run_single(instruction: str, show_raw: bool = False) -> None:
    """单条指令快速测试 (不校验期望值)。"""
    print(f"\n指令: {instruction}")
    raw = llm.chat_text(
        P._build_prompt(instruction, P._template_catalog(planner.config.TASK_DIR)),
        system=P._SYSTEM, retries=0)
    print(f"原始回复: {raw}")
    if show_raw:
        return
    plan = planner.plan(instruction, retries=1)
    print(f"解析结果: {plan if plan is not None else 'None (校验失败)'}")


def main() -> int:
    parser = argparse.ArgumentParser(description="微调模型效果测试 (真实 LLM)")
    parser.add_argument("instruction", nargs="?", default=None,
                        help="单条中文指令 (缺省跑全部用例)")
    parser.add_argument("--raw", action="store_true",
                        help="只打印原始回复, 不解析")
    args = parser.parse_args()

    print("=" * 64)
    print(f"模型: {llm.config.LLM_MODEL}")
    print(f"Base: {llm.config.LLM_BASE_URL}")
    print("=" * 64)

    if args.instruction:
        run_single(args.instruction, show_raw=args.raw)
        return 0

    passed = 0
    total = len(CASES)
    for desc, ins, want in CASES:
        if run_case(desc, ins, want):
            passed += 1
    print(f"\n{'=' * 64}")
    print(f"正常用例: {passed}/{total} 通过")
    for desc, ins in EDGE_CASES:
        plan = planner.plan(ins, retries=0)
        print(f"  边界 {desc}: 输出 {plan if plan else 'None'}")
    print("=" * 64)
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
