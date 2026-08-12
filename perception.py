"""perception.py — YOLO 检测 → 锁定目标箱子世界坐标。

处理流程:
    ingest       过滤目标颜色的 Detection3D 消息, 存入滑动缓冲区
    lock         中值滤波锁定目标世界坐标 (top 视图 / front 视图)
"""
from __future__ import annotations

from collections import deque
from typing import Deque, Optional

import numpy as np

#: 盒子半深 (front 视图时沿视线方向补偿)
BOX_HALF_DEPTH = 0.08
#: 锁定所需最少检测样本数 (触发式检测下样本新鲜, 1 帧即可锁定)
LOCK_MIN_SAMPLES = 1


class Perception:
    """从 /material/detections 缓冲区锁定目标盒子。"""

    def __init__(self) -> None:
        #: 最近 60 帧检测点缓冲
        self.buf: Deque[np.ndarray] = deque(maxlen=60)
        #: 已锁定的目标盒子世界坐标 (None = 未锁定)
        self.box_world: Optional[np.ndarray] = None

    def reset(self) -> None:
        """清空缓冲与锁定状态 (新任务 / 新指令时调用)。"""
        self.buf.clear()
        self.box_world = None

    def ingest(self, msg, target_color: str, _base_xy) -> None:
        """过滤目标颜色的 Detection3D 消息, 存入缓冲区。"""
        for d in msg.detections:
            if not d.results:
                continue
            if str(d.results[0].hypothesis.class_id) != target_color:
                continue
            p = d.results[0].pose.pose.position
            self.buf.append(np.array([p.x, p.y, p.z]))

    def lock(self, grasp_height: float, pick_view: str,
             top_z_offset: float, base_xy: np.ndarray,
             min_samples: int = LOCK_MIN_SAMPLES) -> bool:
        """从缓冲区用中值滤波锁定目标世界坐标。

        返回: True 如果成功锁定 (结果写入 self.box_world)。
        """
        if len(self.buf) < min_samples:
            return False
        pts = np.array(self.buf)
        best = pts[np.argsort(np.abs(pts[:, 2] - grasp_height))[0]]
        near = pts[np.linalg.norm(pts - best, axis=1) < 0.15]
        det = np.median(near, axis=0)

        if pick_view == "top":
            self.box_world = np.array(
                [det[0], det[1], det[2] - top_z_offset])
        else:
            v = det[:2] - base_xy
            v /= (np.linalg.norm(v) + 1e-9)
            self.box_world = np.array([
                det[0] + v[0] * BOX_HALF_DEPTH,
                det[1] + v[1] * BOX_HALF_DEPTH,
                det[2]])
        return True

    def latest(self) -> Optional[np.ndarray]:
        """最近一次检测的世界坐标 (None = 无检测)。"""
        if not self.buf:
            return None
        return np.asarray(self.buf[-1], float)

    def box_lifted(self, base_z: float, threshold: float,
                   window: int = 3) -> bool:
        """目标盒子相对 base_z 抬升超过阈值 (抓取成功判定)。

        对齐参考实现 _check_pick: 盒子抬离初始表面 > 阈值视为抱起。
        window: 取最近 N 个检测点的中位数 (抗单帧深度噪声/遮挡误报)。
        """
        if not self.buf:
            return False
        pts = np.asarray(list(self.buf)[-window:], float)
        return float(np.median(pts[:, 2])) - base_z > threshold
