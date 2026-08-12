"""test_perception.py — 感知锁定逻辑 (fake Detection3D 消息)。"""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from perception import Perception


def make_detection(color: str, x: float, y: float, z: float):
    """构造最小可用的 Detection3DArray 消息替身。

    层级对应真实消息: results[0].pose.pose.position。
    """
    return SimpleNamespace(detections=[
        SimpleNamespace(
            results=[SimpleNamespace(
                hypothesis=SimpleNamespace(class_id=color),
                pose=SimpleNamespace(
                    pose=SimpleNamespace(
                        position=SimpleNamespace(x=x, y=y, z=z))),
            )],
        )
    ])


def seed_buffer(p: Perception, color: str = "pink", n: int = 6) -> None:
    """填入 n 帧围绕 (1.0, 2.0, 0.85) 的检测。"""
    base_xy = np.array([0.0, 0.0])
    for i in range(n):
        msg = make_detection(color,
                             1.0 + 0.01 * i, 2.0 - 0.01 * i, 0.85 + 0.005 * i)
        p.ingest(msg, color, base_xy)


class TestIngest(unittest.TestCase):
    def test_filters_color(self) -> None:
        p = Perception()
        p.ingest(make_detection("pink", 1.0, 2.0, 0.8), "pink", np.zeros(2))
        p.ingest(make_detection("brown", 9.0, 9.0, 9.0), "pink", np.zeros(2))
        self.assertEqual(len(p.buf), 1)
        np.testing.assert_allclose(p.buf[0], [1.0, 2.0, 0.8])

    def test_skips_empty_results(self) -> None:
        p = Perception()
        empty = SimpleNamespace(detections=[SimpleNamespace(results=[])])
        p.ingest(empty, "pink", np.zeros(2))
        self.assertEqual(len(p.buf), 0)


class TestLock(unittest.TestCase):
    def test_requires_min_frames(self) -> None:
        """无样本不锁定; 1 帧即可锁定 (推理被 GPU 争抢 ~2.5s/次,
        降阈值避免二次推理拖慢 perceive)。"""
        p = Perception()
        self.assertFalse(p.lock(0.85, "top", 0.05, np.zeros(2)))

    def test_lock_single_frame(self) -> None:
        """单个新鲜样本即可锁定 (最快路径, perceive ≈ 1 次推理)。"""
        p = Perception()
        seed_buffer(p, n=1)
        self.assertTrue(p.lock(0.85, "top", 0.05, np.zeros(2)))

    def test_lock_top_view(self) -> None:
        p = Perception()
        seed_buffer(p, n=6)
        self.assertTrue(p.lock(0.85, "top", 0.05, np.zeros(2)))
        np.testing.assert_allclose(p.box_world[:2], [1.0, 2.0], atol=0.03)
        # top 视图: z 减去 top_z_offset
        self.assertAlmostEqual(p.box_world[2], 0.85 - 0.05, delta=0.02)

    def test_lock_front_view(self) -> None:
        p = Perception()
        seed_buffer(p, n=6)
        self.assertTrue(p.lock(0.85, "front", 0.05, np.zeros(2)))
        # front 视图: 沿视线方向补偿 BOX_HALF_DEPTH=0.08
        self.assertGreater(p.box_world[0], 1.0)
        self.assertAlmostEqual(p.box_world[2], 0.85, delta=0.02)

    def test_reset_clears(self) -> None:
        p = Perception()
        seed_buffer(p, n=6)
        p.lock(0.85, "top", 0.05, np.zeros(2))
        p.reset()
        self.assertEqual(len(p.buf), 0)
        self.assertIsNone(p.box_world)


if __name__ == "__main__":
    unittest.main()
