"""test_agent_renderer.py — agent/renderer.py 单元测试。

验证:
  - 单任务渲染结果与 debug/tmpA~F.yaml 一致 (占位符替换正确性)
  - 多任务拼接重编号 (task0..N-1) + 非首块去掉 #* 头注释
  - 原子写 / 写前 yaml + 字段白名单预校验
  - 参数校验 (缺失/多余/越界)
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agent import renderer
from agent.renderer import (
    BODY_CHOICES,
    LEVEL_CHOICES,
    SIDE_CHOICES,
    render_multi,
    render_task,
    validate_params,
)

#: 项目根 (agent/task 相对路径基准)
ROOT = Path(__file__).resolve().parent.parent
TASK_DIR = ROOT / "agent" / "task"

#: 渲染参数 ↔ 期望关键 target 值 (验证占位符替换正确性;
#: debug 示例是人工微调版 (table('r') 缩写/数值微调), 不做逐字 diff)
TMP_CASES = {
    "taskA": {"params": {"target_body": "box_pink", "level": 3},
              "expect": ["target: box_pink", "target: shelf(3)"]},
    "taskB": {"params": {"level": 2, "target_body": "box_brown", "side": "right"},
              "expect": ["target: box_brown", "target: shelf(2)",
                         '"table(\'right\')"']},
    "taskC": {"params": {"target_body": "box_yellow", "level": 1},
              "expect": ["target: box_yellow", "target: shelf_left(1)"]},
    "taskD": {"params": {"target_body": "box_pink", "side": "right"},
              "expect": ["target: box_pink", '"table(\'right\')"']},
    "taskF": {"params": {"level": 2, "target_body": "box_brown", "level_to": 3},
              "expect": ["target: box_brown", "target: shelf(2)",
                         "target: shelf(3)"]},
}

#: 渲染产物结构行 (忽略全部 # 注释, debug 示例注释内容不同)
def _struct_lines(text: str) -> list:
    """保留 taskN 之后的全部结构行 (去掉 # 注释与空行)。"""
    return [ln for ln in text.splitlines()
            if ln.strip() and not ln.strip().startswith("#")]


class TestRenderTask(unittest.TestCase):
    """单任务渲染: 占位符替换为期望 target 值。"""

    def test_all_templates_targets(self):
        for template, case in TMP_CASES.items():
            with self.subTest(template=template):
                tpath = TASK_DIR / f"{template}.yaml"
                rendered = render_task(tpath.read_text(encoding="utf-8"),
                                       case["params"])
                struct = "\n".join(_struct_lines(rendered))
                for expect in case["expect"]:
                    self.assertIn(expect, struct,
                                  f"{template} 渲染缺少 {expect}")
                # 结构行内无残留占位符
                for ln in _struct_lines(rendered):
                    self.assertNotIn("<target_body>", ln)
                    self.assertNotIn("<shelf", ln)
                    self.assertNotIn("<table", ln)

    def test_no_placeholder_left(self):
        tpath = TASK_DIR / "taskA.yaml"
        rendered = render_task(
            tpath.read_text(encoding="utf-8"),
            {"target_body": "box_yellow", "level": 1})
        # 结构行内不允许残留占位符 (注释行含 <粉/黄/棕> 等中文枚举, 忽略)
        for ln in _struct_lines(rendered):
            self.assertNotIn("<target_body>", ln)
            self.assertNotIn("<shelf", ln)
            self.assertNotIn("<table", ln)


class TestValidateParams(unittest.TestCase):
    def test_ok(self):
        self.assertIsNone(validate_params("taskA", {"target_body": "box_pink",
                                                    "level": 2}))
        self.assertIsNone(validate_params("taskE", {}))
        self.assertIsNone(validate_params("taskB", {"level": 3,
                                                    "target_body": "box_yellow",
                                                    "side": "left"}))

    def test_unknown_template(self):
        self.assertIn("未知模板", validate_params("taskZ", {}))

    def test_missing_param(self):
        self.assertIn("缺少参数", validate_params("taskA", {"target_body": "box_pink"}))

    def test_extra_param(self):
        self.assertIn("多余参数", validate_params("taskE", {"side": "left"}))

    def test_bad_enum(self):
        self.assertIn("不在合法值", validate_params(
            "taskA", {"target_body": "box_green", "level": 1}))
        self.assertIn("不在合法值", validate_params(
            "taskA", {"target_body": "box_pink", "level": 9}))
        self.assertIn("不在合法值", validate_params(
            "taskD", {"target_body": "box_pink", "side": "up"}))

    def test_choices_coverage(self):
        self.assertEqual(set(BODY_CHOICES), {"box_pink", "box_yellow", "box_brown"})
        self.assertEqual(set(LEVEL_CHOICES), {1, 2, 3})
        self.assertEqual(set(SIDE_CHOICES), {"left", "right"})


class TestRenderMulti(unittest.TestCase):
    """多任务拼接 + 重编号 + 原子写 + 预校验。"""

    def _render(self, plan, out_path):
        return render_multi(plan, TASK_DIR, out_path)

    def test_single_task_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "state_sequence_agent.yaml")
            plan = [{"template": "taskA",
                     "params": {"target_body": "box_pink", "level": 3}}]
            self._render(plan, out)
            self.assertTrue(Path(out).exists())
            # 单任务仍为 task0 (与 tmpA 结构一致)
            data = Path(out).read_text(encoding="utf-8")
            self.assertIn("task0:", data)
            self.assertNotIn("task1:", data)

    def test_multi_task_renumber(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "state_sequence_agent.yaml")
            plan = [
                {"template": "taskA",
                 "params": {"target_body": "box_pink", "level": 3}},
                {"template": "taskE", "params": {}},
            ]
            self._render(plan, out)
            data = Path(out).read_text(encoding="utf-8")
            self.assertIn("task0:", data)
            self.assertIn("task1:", data)
            # task1 块来自 taskE (rotate endzone)
            self.assertIn("endzone()", data)
            # 非首块 #* 头注释已去掉 (仅保留 task0 块头注释)
            self.assertEqual(data.count("#*"), 1)

    def test_render_is_idempotent_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "state_sequence_agent.yaml")
            plan1 = [{"template": "taskA",
                      "params": {"target_body": "box_pink", "level": 1}}]
            plan2 = [{"template": "taskA",
                      "params": {"target_body": "box_brown", "level": 2}}]
            self._render(plan1, out)
            self._render(plan2, out)
            # 结构行只含 plan2 的 target (注释行含 box_pink 枚举, 忽略)
            struct = "\n".join(_struct_lines(
                Path(out).read_text(encoding="utf-8")))
            self.assertIn("target: box_brown", struct)
            self.assertIn("target: shelf(2)", struct)
            self.assertNotIn("target: box_pink", struct)

    def test_invalid_plan_rejected_before_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "state_sequence_agent.yaml")
            plan = [{"template": "taskA",
                     "params": {"target_body": "box_green", "level": 3}}]
            with self.assertRaises(ValueError):
                self._render(plan, out)
            self.assertFalse(Path(out).exists())   # 未写盘

    def test_unknown_manip_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "state_sequence_agent.yaml")
            # 直接构造含未知 manip 的 yaml 文本 → 校验须拦截
            text = ("task0:\n"
                    "  0: {manip: fly_away, target: box_pink}\n")
            with self.assertRaises(ValueError):
                renderer._validate_yaml(text, "unit-test")


class TestParseTemplates(unittest.TestCase):
    def test_catalog_covers_a_f(self):
        temps = renderer.parse_templates(TASK_DIR)
        self.assertEqual(set(temps), {"taskA", "taskB", "taskC", "taskD",
                                      "taskE", "taskF"})
        # taskC 必须用 shelf_left 占位符
        self.assertIn("shelf_left(x)", temps["taskC"]["placeholders"])
        # taskF 有目标层占位符
        self.assertIn("shelf(y)", temps["taskF"]["placeholders"])
        # 描述已从 #* 注释提取
        self.assertIn("桌面", temps["taskA"]["desc"])


if __name__ == "__main__":
    unittest.main()
