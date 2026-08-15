"""agent/test_rules.py — 测试规则后处理和多任务拆解

用法:
    python agent/test_rules.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# 项目根
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import planner1 as planner


def test_parse_multiple_tasks():
    """测试多任务拆解"""
    test_cases = [
        ("把桌面的粉色盒子放到货架第4层", 1),
        ("把货架第3层的棕色盒子放到桌面左侧", 1),
        ("返回结束区", 1),
        ("把桌面的黄色盒子放到货架第3层，然后把棕色盒子放到桌面右侧", 2),
        ("把白障顶部的黄色盒子放到货架第2层的左侧", 1),
        ("把货架第2层的粉色盒子放到货架第4层", 1),
        ("把桌面的粉色盒子放到货架第3层，接着把货架第2层的棕色盒子放到桌面左侧", 2),
        ("首先把桌面的粉色盒子放到货架第3层，然后返回结束区", 2),
        ("把桌面的粉色盒子放到货架第3层。把货架第2层的棕色盒子放到桌面左侧", 2),
    ]
    
    print("\n" + "=" * 60)
    print("测试多任务拆解")
    print("=" * 60)
    
    for user_input, expected_count in test_cases:
        tasks = planner.parse_multiple_tasks(user_input)
        status = "✓" if len(tasks) == expected_count else "✗"
        print(f"{status} 输入: {user_input[:30]}...")
        print(f"   拆解为 {len(tasks)} 个任务: {tasks}")
        print()


def test_rule_extraction():
    """测试规则提取"""
    test_cases = [
        ("把桌面的粉色盒子放到货架第4层", "taskA", {"target_body": "box_pink", "level": 3}),
        ("把货架第3层的棕色盒子放到桌面左侧", "taskB", {"level": 2, "target_body": "box_brown", "side": "left"}),
        ("返回结束区", "taskE", {}),
        ("把桌面的黄色盒子放到货架第3层", "taskA", {"target_body": "box_yellow", "level": 2}),
        ("把白障顶部的黄色盒子放到货架第2层的左侧", "taskC", {"target_body": "box_yellow", "level": 1}),
        ("把货架第2层的粉色盒子放到货架第4层", "taskF", {"level": 1, "target_body": "box_pink", "level_to": 3}),
        ("把绿色盒子放到货架上", "taskA", {"target_body": "box_yellow", "level": 2}),  # 默认
        ("把桌面的粉色盒子放到货架第9层", "taskA", {"target_body": "box_pink", "level": 2}),  # 修正非法层
    ]
    
    print("\n" + "=" * 60)
    print("测试规则提取")
    print("=" * 60)
    
    for user_input, expected_template, expected_params in test_cases:
        template = planner.extract_template_by_rules(user_input)
        if template:
            params = planner.extract_params_by_rules(user_input, template)
        else:
            params = {}
        
        template_ok = template == expected_template
        params_ok = all(params.get(k) == v for k, v in expected_params.items())
        status = "✓" if (template_ok and params_ok) else "✗"
        
        print(f"{status} 输入: {user_input}")
        print(f"   期望: {expected_template} {expected_params}")
        print(f"   实际: {template} {params}")
        print()


def test_full_plan():
    """完整规划测试 (包含 LLM 调用或规则回退)"""
    test_cases = [
        "把桌面的粉色盒子放到货架第4层",
        "把货架第3层的棕色盒子放到桌面左侧",
        "返回结束区",
        "把桌面的黄色盒子放到货架第3层，然后把棕色盒子放到桌面右侧",
        "把白障顶部的黄色盒子放到货架第2层的左侧",
        "把货架第2层的粉色盒子放到货架第4层",
        "把绿色盒子放到货架上",  # 非法颜色 → 规则修正
        "把桌面的粉色盒子放到货架第9层",  # 非法层数 → 规则修正
        "把桌面的粉色盒子放到货架第3层，然后把货架第2层的棕色盒子放到桌面左侧，最后返回结束区",
    ]
    
    print("\n" + "=" * 60)
    print("完整规划测试 (use_rules_fallback=True)")
    print("=" * 60)
    
    for user_input in test_cases:
        print(f"\n▶ 输入: {user_input}")
        plan_result = planner.plan(user_input, retries=0, use_rules_fallback=True, verbose=True)
        print(f"  最终结果: {plan_result}")
        print()


def main():
    print("=" * 60)
    print("规则后处理测试套件")
    print("=" * 60)
    
    test_parse_multiple_tasks()
    test_rule_extraction()
    test_full_plan()
    
    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)


if __name__ == "__main__":
    main()