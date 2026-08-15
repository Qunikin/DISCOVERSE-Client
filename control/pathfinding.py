"""pathfinding.py — 场地几何 + 裁判指令目标函数 (yaml eval 注入注册表)。

- 场地常量镜像赛题服务端布局, 真机标定差异以注释标注。
- 目标/放置点函数由 robot.py 初始化时 ``register(robot)`` 注册到
  ``control.manipulation.EVAL_REGISTRY``, state_sequence.yaml 直接调用。
- 命名对齐服务端 /material/instruction 字段; 盒子位置由 YOLO 感知获取,
  放置点由指令提供, 无固定布局回退。
"""
from __future__ import annotations

from typing import Optional

# ═══════════════════════════════════════════════════════════════════════════════
# ── 场地常量 (镜像服务端 material_sorting_server.py) ─────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

#: 出发/结束区中心 (服务端 START_XY; 机器人朝北 +Y 面向原料桌)
START_XY = (-0.70, 0.55)
ENDZONE_XY = START_XY

#: 货架中心 (x, y) — 服务端 SHELF_XY
SHELF_XY = (-2.63, 0.778)
#: 层板顶面 z (client 真机标定值; 1 基索引, shelf(i) 用)
SHELF_BOARD_ZS = [0.498, 0.827, 1.156]
#: 盒子半高 (mjcf: 盒中心 z = 支撑面 + 半高 0.095)
BOX_HALF_Z = 0.095
#: 货架层上左/右槽位 y 偏移 (相对层中心; 机器人面向货架时 左=-Y 右=+Y)
SHELF_SIDE_DY = 0.24

#: 桌子中心 [x, y, z] (白正方体位置; z = 桌面高度)
TABLE = (-0.54, 2.315, 0.834)
#: 桌侧彩色盒槽位 x 
TABLE_SIDE_X = {"left": -1.00, "right": -0.18}

#: body 名 → 颜色 (perceive 自动推导用)
BODY_COLOR = {"box_pink": "pink", "box_brown": "brown", "box_yellow": "yellow"}


# ═══════════════════════════════════════════════════════════════════════════════
# ── 场地函数 ──────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def endzone() -> list:
    """结束区中心 [x, y, z]。"""
    return [ENDZONE_XY[0], ENDZONE_XY[1], 0.0]


def shelf(i: int = 1) -> list:
    """货架层中心 [x, y, z]: z = 第 i 层层板顶面 + 盒子半高 (该层盒子的中心高度;
    1 基索引, 越界回退第 1 层)。"""
    idx = (int(i) - 1) if 1 <= int(i) <= len(SHELF_BOARD_ZS) else 0
    return [SHELF_XY[0], SHELF_XY[1], float(SHELF_BOARD_ZS[idx]) + BOX_HALF_Z]


def shelf_left(i: int = 1) -> list:
    """货架第 i 层左侧槽位 [x, y, z]: y = 层中心 - SHELF_SIDE_DY。
    (机器人面向货架时的左侧; 等价 shelf(i)+[0,-SHELF_SIDE_DY,0])。"""
    pos = shelf(i)
    return [pos[0], pos[1] - SHELF_SIDE_DY, pos[2]]


def table(side: Optional[str] = None) -> list:
    """桌子中心/桌侧槽位 [x, y, z]。
    side=None: 桌子中心;side='l'/'left': 左侧槽位;side='r'/'right': 右侧槽位。
    未知 side 回退桌子中心。
    """
    x = TABLE[0]
    if side is not None:
        key = str(side).lower()
        key = {"l": "left", "r": "right"}.get(key, key)
        x = TABLE_SIDE_X.get(key, TABLE[0])
    return [x, TABLE[1], TABLE[2]]


# ═══════════════════════════════════════════════════════════════════════════════
# ── 指令函数 (robot._instructions 由 ros/io._on_instruction 填充) ────────────
# ═══════════════════════════════════════════════════════════════════════════════

def _instruction(robot, idx: int) -> Optional[dict]:
    ins = getattr(robot, "_instructions", None)
    if ins is not None and 0 <= idx < len(ins):
        return ins[idx]
    return None


def target_body(robot, idx: int) -> Optional[str]:
    """指令第 idx 个任务的 target_body (服务端字段, 即感知缓存键)。

    未收到指令或缺失时返回 None (盒子位置由 YOLO 感知提供)。
    """
    tb = (_instruction(robot, idx) or {}).get("target_body")
    return str(tb) if tb else None


def place_world(robot, idx: int) -> Optional[list]:
    """指令第 idx 个任务的放置点世界坐标 [x, y, z] (服务端字段)。

    未收到指令或缺失时返回 None (放置点由指令提供)。
    """
    pw = (_instruction(robot, idx) or {}).get("place_world")
    return [float(pw[0]), float(pw[1]), float(pw[2])] if pw and len(pw) >= 3 else None


def place_type(robot, idx: int) -> Optional[str]:
    """指令第 idx 个任务的 place_type (服务端字段, 如 'shelf_point')。

    未收到指令或缺失时返回 None (放置类型由指令提供)。
    """
    pt = (_instruction(robot, idx) or {}).get("place_type")
    return str(pt) if pt else None


def targets(robot, key: str) -> Optional[list]:
    """感知缓存查询 (等价 robot._targets[key]), 未锁定返回 None。"""
    t = getattr(robot, "_targets", {}).get(key)
    return None if t is None else [float(t[0]), float(t[1]), float(t[2])]


# ═══════════════════════════════════════════════════════════════════════════════
# ── 注册 (robot.py 初始化调用一次) ───────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def register(robot) -> None:
    """把全部函数注册到 MaNip.EVAL_REGISTRY, yaml 表达式可直接调用。"""
    # 延迟导入: 避免与 manipulation.py (引用本模块常量) 循环导入
    import control.manipulation as MaNip

    MaNip.register_eval_func("endzone", endzone)
    MaNip.register_eval_func("shelf", shelf)
    MaNip.register_eval_func("shelf_left", shelf_left)
    MaNip.register_eval_func("table", table)
    MaNip.register_eval_func("target_body", lambda i: target_body(robot, int(i)))
    MaNip.register_eval_func("place_world", lambda i: place_world(robot, int(i)))
    MaNip.register_eval_func("place_type", lambda i: place_type(robot, int(i)))
    MaNip.register_eval_func("targets", lambda k: targets(robot, str(k)))


# ═══════════════════════════════════════════════════════════════════════════════
# ── 导出 ──────────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

__all__ = [
    "register",
    "endzone",
    "shelf",
    "shelf_left",
    "table",
    "target_body",
    "place_world",
    "place_type",
    "targets",
    "BODY_COLOR",
    "START_XY",
    "SHELF_XY",
    "SHELF_BOARD_ZS",
    "BOX_HALF_Z",
    "TABLE",
    "TABLE_SIDE_X",
]
