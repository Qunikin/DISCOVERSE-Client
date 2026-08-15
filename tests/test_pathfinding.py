"""test_pathfinding.py — control/pathfinding.py 单元测试。

验证场地/指令函数:
  - 指令解析 (target_body / place_world / place_type)
  - 未收到指令时固定布局回退
  - register() 注册到 EVAL_REGISTRY (yaml 表达式可调用)
  - 命名与服务端 /material/instruction JSON 字段一致
"""
from __future__ import annotations

import unittest

from control import pathfinding as Pf
from control.sequence import _resolve


class FakeRobot:
    def __init__(self, instructions=None):
        self._instructions = instructions
        self._targets = {}


class TestConstants(unittest.TestCase):
    def test_mirror_server(self):
        """场地常量对齐服务端 material_sorting_server.py。"""
        self.assertEqual(Pf.START_XY, (-0.70, 0.55))
        self.assertEqual(Pf.SHELF_XY, (-2.63, 0.778))
        self.assertEqual(Pf.SHELF_BOARD_ZS, [0.498, 0.827, 1.156])
        # 盒子半高 (mjcf: 盒中心 z = 支撑面 + 半高 0.095)
        self.assertEqual(Pf.BOX_HALF_Z, 0.095)
        # TABLE 与 control/pathfinding.py 标定同步 (2026-08-06 真机标定更新)
        self.assertEqual(Pf.TABLE, (-0.54, 2.315, 0.834))
        # 桌侧槽位 x 对齐服务端 TABLE_SIDE_X
        self.assertEqual(Pf.TABLE_SIDE_X, {"left": -1.00, "right": -0.18})

    def test_body_color(self):
        self.assertEqual(Pf.BODY_COLOR["box_pink"], "pink")
        self.assertEqual(Pf.BODY_COLOR["box_brown"], "brown")
        self.assertEqual(Pf.BODY_COLOR["box_yellow"], "yellow")


#: 模拟服务端指令 (字段名与 /material/instruction JSON 一致)
INSTR = [
    {"task": 1, "instruction": "pick box_pink to shelf",
     "target_kind": "cuboid_box", "target_body": "box_pink",
     "target_color": "pink", "place_type": "shelf_point",
     "place_world": [-2.63, 0.778, 0.403], "place_radius": 0.05},
    {"task": 2, "instruction": "pick box_brown to table",
     "target_kind": "cuboid_box", "target_body": "box_brown",
     "target_color": "brown", "place_type": "table_point",
     "place_world": [-1.00, 2.20, 0.929], "place_radius": 0.05},
    {"task": 3, "instruction": "pick box_yellow to shelf prop side",
     "target_kind": "cuboid_box", "target_body": "box_yellow",
     "target_color": "yellow", "place_type": "shelf_prop_side",
     "place_world": [-2.55, 1.58, 0.498], "place_radius": 0.05},
]


class TestInstruction(unittest.TestCase):
    def setUp(self):
        self.robot = FakeRobot(INSTR)

    def test_target_body(self):
        self.assertEqual(Pf.target_body(self.robot, 0), "box_pink")
        self.assertEqual(Pf.target_body(self.robot, 1), "box_brown")
        self.assertEqual(Pf.target_body(self.robot, 2), "box_yellow")

    def test_place_world(self):
        self.assertEqual(Pf.place_world(self.robot, 0), [-2.63, 0.778, 0.403])
        self.assertEqual(Pf.place_world(self.robot, 1), [-1.00, 2.20, 0.929])

    def test_place_type(self):
        self.assertEqual(Pf.place_type(self.robot, 0), "shelf_point")
        self.assertEqual(Pf.place_type(self.robot, 1), "table_point")
        self.assertEqual(Pf.place_type(self.robot, 2), "shelf_prop_side")


class TestNoInstruction(unittest.TestCase):
    """未收到指令 → 返回 None (盒子/放置点由 YOLO 与指令提供)。"""

    def setUp(self):
        self.robot = FakeRobot(None)

    def test_target_body_none(self):
        self.assertIsNone(Pf.target_body(self.robot, 0))
        self.assertIsNone(Pf.target_body(self.robot, 1))
        self.assertIsNone(Pf.target_body(self.robot, 2))

    def test_place_world_none(self):
        self.assertIsNone(Pf.place_world(self.robot, 0))
        self.assertIsNone(Pf.place_world(self.robot, 1))

    def test_place_type_none(self):
        self.assertIsNone(Pf.place_type(self.robot, 0))
        self.assertIsNone(Pf.place_type(self.robot, 1))
        self.assertIsNone(Pf.place_type(self.robot, 2))

    def test_shelf_layers(self):
        """shelf(i): z = 层板顶 + 盒子半高 (该层盒子中心), 1 基, 越界回退第 1 层。"""
        self.assertEqual(Pf.shelf(1), [Pf.SHELF_XY[0], Pf.SHELF_XY[1],
                                       Pf.SHELF_BOARD_ZS[0] + Pf.BOX_HALF_Z])
        self.assertEqual(Pf.shelf(2), [Pf.SHELF_XY[0], Pf.SHELF_XY[1],
                                       Pf.SHELF_BOARD_ZS[1] + Pf.BOX_HALF_Z])
        self.assertEqual(Pf.shelf(3), [Pf.SHELF_XY[0], Pf.SHELF_XY[1],
                                       Pf.SHELF_BOARD_ZS[2] + Pf.BOX_HALF_Z])
        self.assertEqual(Pf.shelf(9), Pf.shelf(1))     # 越界回退

    def test_table(self):
        """table(): 桌子中心; table(l/r): 左/右侧槽位。"""
        self.assertEqual(Pf.table(), list(Pf.TABLE))
        self.assertEqual(Pf.table("l"), [-1.00, Pf.TABLE[1], Pf.TABLE[2]])
        self.assertEqual(Pf.table("left"), Pf.table("l"))
        self.assertEqual(Pf.table("r"), [-0.18, Pf.TABLE[1], Pf.TABLE[2]])
        self.assertEqual(Pf.table("right"), Pf.table("r"))
        self.assertEqual(Pf.table("xx"), list(Pf.TABLE))   # 未知回退中心


class TestRegister(unittest.TestCase):
    def test_register_eval_names(self):
        """register 后 yaml 表达式可调用 (经 MaNip.EVAL_REGISTRY)。"""
        robot = FakeRobot(INSTR)
        Pf.register(robot)
        # 用 sequence._resolve 验证表达式求值 (与 yaml 运行时一致)
        self.assertEqual(_resolve(robot, "target_body(0)"), "box_pink")
        self.assertEqual(_resolve(robot, "place_type(2)"),
                         "shelf_prop_side")
        pw = _resolve(robot, "place_world(0)")
        self.assertEqual(pw, [-2.63, 0.778, 0.403])
        self.assertEqual(_resolve(robot, "endzone()"),
                         [Pf.ENDZONE_XY[0], Pf.ENDZONE_XY[1], 0.0])
        self.assertEqual(_resolve(robot, "shelf(2)"),
                         [Pf.SHELF_XY[0], Pf.SHELF_XY[1],
                          Pf.SHELF_BOARD_ZS[1] + Pf.BOX_HALF_Z])
        self.assertEqual(_resolve(robot, "table()"), list(Pf.TABLE))
        self.assertEqual(_resolve(robot, "table('l')"),
                         [Pf.TABLE_SIDE_X["left"], Pf.TABLE[1], Pf.TABLE[2]])
        self.assertEqual(_resolve(robot, "table('r')"),
                         [Pf.TABLE_SIDE_X["right"], Pf.TABLE[1], Pf.TABLE[2]])

    def test_targets_query(self):
        robot = FakeRobot(None)
        Pf.register(robot)
        robot._targets["box_pink"] = [1.0, 2.0, 3.0]
        self.assertAlmostEqual(
            _resolve(robot, "targets('box_pink')[0] - 0.7"), 0.3)
        self.assertIsNone(_resolve(robot, "targets('missing')"))


if __name__ == "__main__":
    unittest.main()
