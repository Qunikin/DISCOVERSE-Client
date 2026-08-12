"""transforms.py — 坐标系变换与旋转常量 (纯函数, 零 ROS 依赖)。

  - ``raw_off`` (机器人系: 前/左/上) → 世界系偏移 ``_xform_offset``
  - ``raw_rot`` (arm_base 系 zyx euler) → base_link 系旋转矩阵
    ``_rot_from_raw``: R = R_fp2armbase @ ACTION_ROT[side] @ Rzyx(raw_rot)
  - 左臂镜像: offset 侧向取反 ``_mirror_lateral``; rot euler 镜像
    ``_mirror_rot``

基准: raw_rot 与 raw_off 同为机器人系, 不受 base_yaw 影响。
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from control.arm_controller import LEFT_A_ROT, RIGHT_A_ROT

#: 世界系 → 臂系固定姿态 (真机标定, 阶段 0 选型保留)
ROT_FIXED = {"l": LEFT_A_ROT, "r": RIGHT_A_ROT}

#: client 链固定变换旋转部分 (SpineKdl / Spine2ArmKdl, 见 libs/mmk2_kdl.py)
_R_SPINE = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
_R_SPINE2ARM = {
    "l": np.array([[-np.sqrt(2) / 2, 0, np.sqrt(2) / 2],
                   [np.sqrt(2) / 2, 0, np.sqrt(2) / 2],
                   [0, 1, 0]]),
    "r": np.array([[np.sqrt(2) / 2, 0, -np.sqrt(2) / 2],
                   [np.sqrt(2) / 2, 0, np.sqrt(2) / 2],
                   [0, -1, 0]]),
}

#: 预定义动作旋转 (arm_base 系), raw_rot 非 None 时叠加
_SQRT2 = math.sqrt(2) / 2
_ACTION_ROT = {
    "l": np.array([
        [0., _SQRT2, _SQRT2],
        [1., 0., 0.],
        [0., _SQRT2, -_SQRT2],
    ]),
    "r": np.array([
        [0., -_SQRT2, _SQRT2],
        [-1., 0., 0.],
        [0., -_SQRT2, -_SQRT2],
    ]),
}


def _wrap(a: float) -> float:
    """角度归一化到 (-pi, pi]。"""
    return (a + math.pi) % (2 * math.pi) - math.pi


def _xform_offset(raw_off, yaw: float) -> list:
    """raw_off (机器人系: 前/左/上) → 世界系 offset。"""
    wx, wy, wz = raw_off
    c, s = math.cos(yaw), math.sin(yaw)
    fwd, lat = -wx, -wy
    return [fwd * c - lat * s, fwd * s + lat * c, wz]


def _mirror_lateral(off, yaw: float) -> list:
    """侧向取反 (双臂镜像)。"""
    c, s = math.cos(yaw), math.sin(yaw)
    fwd = off[0] * c + off[1] * s
    lat = -off[0] * s + off[1] * c
    return [fwd * c - (-lat) * s, fwd * s + (-lat) * c, off[2]]


def _mirror_rot(rot) -> list:
    """旋转镜像: euler 角 [-r0, r1, -r2] (输入须为 zyx euler 列表)。"""
    return [-rot[0], rot[1], -rot[2]]


def _rot_from_raw(raw_rot, side: str) -> np.ndarray:
    """raw_rot (arm_base 系, 与朝向无关) → base_link 系旋转矩阵。

    R = R_fp2armbase @ ACTION_ROT[side] @ Rzyx(raw_rot); 同姿态任意
    base_yaw 下矩阵相同 (yaml 同姿态同值)。
    """
    a_rot = Rotation.from_euler("zyx", raw_rot).as_matrix()
    rot_ik = _ACTION_ROT[side] @ a_rot
    return _R_SPINE @ _R_SPINE2ARM[side] @ rot_ik
