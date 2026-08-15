"""test_agent_planner.py — agent/planner.py 单元测试 (FakeLLM, 无网络)。

通过 monkeypatch agent.planner.llm.chat_json 返回固定 JSON, 验证:
  - 正常规划解析 / 多任务拆解与漏拆补充
  - 模板未知 / 参数越界 / 缺失 → 规则修正或规则回退 (不返回非法任务)
  - LLM 输出非 JSON / 缺 tasks → 重试后规则回退 (use_rules_fallback=False 时 None)
  - 重试次数限制 / 规则拆解与参数提取
"""
from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

from agent import planner

ROOT = Path(__file__).resolve().parent.parent
TASK_DIR = ROOT / "agent" / "task"


class TestPlan(unittest.TestCase):
    def setUp(self):
        self._patcher = mock.patch.object(planner.llm, "chat_json")
        self.mock_chat = self._patcher.start()
        self.addCleanup(self._patcher.stop)

    def test_ok_single(self):
        self.mock_chat.return_value = {
            "tasks": [{"template": "taskA",
                       "params": {"target_body": "box_pink", "level": 3}}]}
        out = planner.plan("把桌面的粉色盒子放到货架第4层",
                           task_dir=TASK_DIR, retries=0)
        self.assertEqual(out, [{"template": "taskA",
                                "params": {"target_body": "box_pink",
                                           "level": 3}}])

    def test_ok_multi_keeps_order(self):
        self.mock_chat.return_value = {
            "tasks": [
                {"template": "taskA",
                 "params": {"target_body": "box_pink", "level": 2}},
                {"template": "taskE", "params": {}},
            ]}
        out = planner.plan("把粉色盒子放到货架第3层, 然后返回结束区",
                           task_dir=TASK_DIR, retries=0)
        self.assertEqual([t["template"] for t in out], ["taskA", "taskE"])

    def test_llm_missing_subtask_filled_by_rules(self):
        """LLM 漏拆 (只输出第一个) → 规则补充第二个任务。"""
        self.mock_chat.return_value = {
            "tasks": [{"template": "taskA",
                       "params": {"target_body": "box_yellow", "level": 3}}]}
        out = planner.plan("把桌面的黄色盒子放到货架第3层，然后把棕色盒子放到桌面右侧",
                           task_dir=TASK_DIR, retries=0)
        self.assertEqual([t["template"] for t in out], ["taskA", "taskD"])
        self.assertEqual(out[1]["params"].get("target_body"), "box_brown")
        self.assertEqual(out[1]["params"].get("side"), "right")

    def test_unknown_template_fixed_by_rules(self):
        """非法模板 → 规则修正 (非 None)。"""
        self.mock_chat.return_value = {
            "tasks": [{"template": "taskZ", "params": {}}]}
        out = planner.plan("把桌面的粉色盒子放到货架第4层",
                           task_dir=TASK_DIR, retries=0)
        self.assertIsNotNone(out)
        self.assertEqual(out[0]["template"], "taskA")

    def test_bad_param_fixed_by_rules(self):
        """非法参数 → 规则修正 (非 None)。"""
        self.mock_chat.return_value = {
            "tasks": [{"template": "taskA",
                       "params": {"target_body": "box_green", "level": 3}}]}
        out = planner.plan("把绿色的盒子放到货架上", task_dir=TASK_DIR, retries=0)
        # 绿色无法映射 → 规则兜底: taskA + 默认颜色 box_pink
        self.assertIsNotNone(out)
        self.assertEqual(out[0]["template"], "taskA")
        self.assertEqual(out[0]["params"]["target_body"], "box_pink")

    def test_missing_params_fixed_by_rules(self):
        """参数缺失 → 规则补充。"""
        self.mock_chat.return_value = {
            "tasks": [{"template": "taskA", "params": {}}]}
        out = planner.plan("把桌面的粉色盒子放到货架第4层",
                           task_dir=TASK_DIR, retries=0)
        self.assertIsNotNone(out)
        params = out[0]["params"]
        self.assertEqual(params.get("target_body"), "box_pink")
        self.assertEqual(params.get("level"), 3)

    def test_non_json_retries_then_rules_fallback(self):
        """LLM 全失败 → 规则回退生成 (use_rules_fallback=False 时 None)。"""
        self.mock_chat.side_effect = RuntimeError("network down")
        out = planner.plan("把桌面的粉色盒子放到货架第4层",
                           task_dir=TASK_DIR, retries=2)
        self.assertEqual(self.mock_chat.call_count, 3)  # retries+1
        self.assertIsNotNone(out)                       # 规则回退
        # 关闭回退 → None
        out = planner.plan("任务", task_dir=TASK_DIR, retries=2,
                           use_rules_fallback=False)
        self.assertIsNone(out)

    def test_invalid_then_valid_uses_retry(self):
        """第一次输出非法, 第二次合法 → 重试后成功。"""
        self.mock_chat.side_effect = [
            {"tasks": [{"template": "taskA", "params": {}}]},  # 缺参数
            {"tasks": [{"template": "taskE", "params": {}}]},
        ]
        out = planner.plan("返回结束区", task_dir=TASK_DIR, retries=1)
        self.assertEqual(out, [{"template": "taskE", "params": {}}])
        self.assertEqual(self.mock_chat.call_count, 2)

    def test_prompt_contains_catalog(self):
        self.mock_chat.return_value = {"tasks": [{"template": "taskE",
                                                  "params": {}}]}
        planner.plan("返回结束区", task_dir=TASK_DIR, retries=0)
        prompt = self.mock_chat.call_args[0][0]
        for name in ("taskA", "taskB", "taskC", "taskD", "taskE", "taskF"):
            self.assertIn(name, prompt)


class TestParseMultipleTasks(unittest.TestCase):
    """规则拆解多任务 (不依赖 LLM)。"""

    def test_single(self):
        self.assertEqual(
            len(planner.parse_multiple_tasks("把桌面的粉色盒子放到货架第4层")), 1)

    def test_separator_words(self):
        tasks = planner.parse_multiple_tasks(
            "把桌面的黄色盒子放到货架第3层，然后把棕色盒子放到桌面右侧")
        self.assertEqual(len(tasks), 2)
        self.assertIn("棕色盒子", tasks[1])

    def test_comma_imperative(self):
        tasks = planner.parse_multiple_tasks(
            "把桌面的粉色盒子放到货架第3层,把货架第2层的棕色盒子放到桌面左侧")
        self.assertEqual(len(tasks), 2)

    def test_punctuation_split(self):
        tasks = planner.parse_multiple_tasks(
            "把桌面的粉色盒子放到货架第3层。把货架第2层的棕色盒子放到桌面左侧")
        self.assertEqual(len(tasks), 2)

    def test_sequence_words(self):
        tasks = planner.parse_multiple_tasks(
            "首先把桌面的粉色盒子放到货架第3层，然后返回结束区")
        self.assertEqual(len(tasks), 2)


class TestRuleExtraction(unittest.TestCase):
    """规则模板/参数提取 (不依赖 LLM)。"""

    def test_extract_template(self):
        self.assertEqual(
            planner.extract_template_by_rules("把桌面的粉色盒子放到货架第4层"),
            "taskA")
        self.assertEqual(
            planner.extract_template_by_rules("把货架第3层的棕色盒子放到桌面左侧"),
            "taskB")
        self.assertEqual(
            planner.extract_template_by_rules("把白障顶部的黄色盒子放到货架第2层的左侧"),
            "taskC")
        self.assertEqual(
            planner.extract_template_by_rules("返回结束区"), "taskE")
        self.assertEqual(
            planner.extract_template_by_rules("把货架第2层的粉色盒子放到货架第4层"),
            "taskF")

    def test_extract_params_level_mapping(self):
        """层数映射: 第N层 → level=N-1 (与 LLM prompt 一致)。"""
        params = planner.extract_params_by_rules(
            "把货架第3层的棕色盒子放到桌面左侧", "taskB")
        self.assertEqual(params["level"], 2)
        params = planner.extract_params_by_rules(
            "把桌面的粉色盒子放到货架第4层", "taskA")
        self.assertEqual(params["level"], 3)

    def test_extract_params_taskf(self):
        params = planner.extract_params_by_rules(
            "把货架第2层的粉色盒子放到货架第4层", "taskF")
        self.assertEqual(params["level"], 1)
        self.assertEqual(params["level_to"], 3)

    def test_generate_plan_by_rules(self):
        plan = planner.generate_plan_by_rules(
            "把桌面的黄色盒子放到货架第3层，然后把棕色盒子放到桌面右侧")
        self.assertEqual([p["template"] for p in plan], ["taskA", "taskD"])

    def test_generate_plan_empty_fallback(self):
        plan = planner.generate_plan_by_rules("乱七八糟")
        self.assertEqual(plan, [{"template": "taskE", "params": {}}])


class TestPlanToText(unittest.TestCase):
    def test_summary(self):
        text = planner.plan_to_text(
            [{"template": "taskA",
              "params": {"target_body": "box_pink", "level": 3}}])
        self.assertIn("taskA", text)
        self.assertIn("box_pink", text)


if __name__ == "__main__":
    unittest.main()
