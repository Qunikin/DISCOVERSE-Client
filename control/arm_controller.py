"""arm_controller.py — MMK2 机械臂 IK 控制。

对外接口 (供 robot.py 使用): to_base / ik_arm / move_slide。
常量为默认标定值 (robot.py 传空 cfg); 真机标定参数见
manipulation.py / pathfinding.py。
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from control.libs.mmk2_kdl import MMK2Kdl

#: 左臂姿态旋转 (世界系 → 臂系)
LEFT_A_ROT = np.array([
    [0.99890619, 0.04294831, 0.01848963],
    [-0.0203026, 0.04216758, 0.99890425],
    [0.04212158, -0.99818703, 0.04299342]])

#: 右臂姿态旋转 (世界系 → 臂系)
RIGHT_A_ROT = np.array([
    [0.99890619, -0.04294831, 0.01848963],
    [0.0203026, 0.04216758, -0.99890425],
    [0.04212158, 0.99818703, 0.04299342]])


class ArmController:
    """双臂 IK: 世界系目标 → 关节角解。"""

    def __init__(self, kdl: MMK2Kdl, tc: np.ndarray, cfg: dict) -> None:
        self.kdl = kdl
        self.tc = tc                          # 19 维目标控制 (共享引用)
        ik_cfg = cfg.get("ik", {})
        self.slide_range = ik_cfg.get("slide_range", [-0.04, 0.87])

    @property
    def slide(self) -> float:
        """当前滑台位置 (tc[2])。"""
        return float(self.tc[2])

    def to_base(self, world_pt: np.ndarray, base_xy: np.ndarray,
                base_yaw: float) -> np.ndarray:
        """世界坐标 → base_link 坐标。"""
        d = np.asarray(world_pt, float) - np.array([base_xy[0], base_xy[1], 0.0])
        c, s = math.cos(-base_yaw), math.sin(-base_yaw)
        return np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]])

    def ik_arm(self, target: np.ndarray, arm: str,
               rot: np.ndarray, q_meas: np.ndarray) -> Optional[np.ndarray]:
        """单臂逆运动学求解 — 纯求解, 成功才返回解 (不写 self.tc)。

        由调用方 (manipulation.move_arm) 全部成功后才一次性写入 tc —
        失败帧 tc 完全不动, 无振荡目标。

        Returns: 6 维关节角 (成功) 或 None (不可达/异常)。
        """
        T = np.eye(4)
        T[:3, :3] = rot
        T[:3, 3] = np.asarray(target, float)
        ref = np.zeros(7)
        ref[0] = self.slide
        ref[1:] = q_meas
        try:
            if arm == "l":
                sol = self.kdl.inverse_kinematics(
                    T_left=T, T_right=None, ref_pos=ref, target_height=self.slide)
                if sol:
                    return np.asarray(sol[0])[1:7]
            else:
                sol = self.kdl.inverse_kinematics(
                    T_left=None, T_right=T, ref_pos=ref, target_height=self.slide)
                if sol:
                    return np.asarray(sol[0])[1:7]
        except Exception:
            pass
        return None

    def move_slide(self, target: float,
                   tgt_l: Optional[np.ndarray] = None,
                   tgt_r: Optional[np.ndarray] = None,
                   held_center: Optional[np.ndarray] = None) -> None:
        """移动滑台并同步臂端目标 Z (夹持物随滑台升降)。"""
        ns = float(np.clip(target, *self.slide_range))
        dz = float(self.tc[2] - ns)
        self.tc[2] = ns
        if tgt_l is not None:
            tgt_l[2] += dz
        if tgt_r is not None:
            tgt_r[2] += dz
        if held_center is not None:
            held_center[2] += dz

