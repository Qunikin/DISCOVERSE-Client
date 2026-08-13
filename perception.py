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
        """过滤目标颜色的 Detection3D 消息, 存入缓冲区。

        buf 元素为 [x, y, z, conf]: 置信度随样本记录, 供 lock 按
        "最高置信度优先"选择目标 (settle 期间多次检测取最可靠的一次)。
        """
        for d in msg.detections:
            if not d.results:
                continue
            if str(d.results[0].hypothesis.class_id) != target_color:
                continue
            p = d.results[0].pose.pose.position
            conf = float(getattr(d.results[0].hypothesis, "score", 0.0))
            self.buf.append(np.array([p.x, p.y, p.z, conf]))

    def lock(self, grasp_height: float, pick_view: str,
             top_z_offset: float, base_xy: np.ndarray,
             min_samples: int = LOCK_MIN_SAMPLES) -> bool:
        """从缓冲区锁定目标世界坐标 — 最高置信度样本优先。

        以置信度最高的检测为中心, 取其 0.15 m 邻域样本做中值滤波
        (抗单帧深度噪声); 同置信度时选 z 最接近抓取高度的样本。
        返回: True 如果成功锁定 (结果写入 self.box_world)。
        """
        if len(self.buf) < min_samples:
            return False
        pts = np.array(self.buf)                       # N×4: [x, y, z, conf]
        # 主排序: 置信度降序; 次级: z 距抓取高度升序 (同 conf 时选高度更近)
        order = np.lexsort((np.abs(pts[:, 2] - grasp_height), -pts[:, 3]))
        best = pts[order[0]]
        near = pts[np.linalg.norm(pts[:, :3] - best[:3], axis=1) < 0.15]
        det = np.median(near[:, :3], axis=0)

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
        return np.asarray(self.buf[-1][:3], float)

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
