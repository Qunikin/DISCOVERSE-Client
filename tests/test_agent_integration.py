"""test_agent_integration.py — robot.py agent 模式 (USE_AGENT=1) 集成测试。

复用 test_robot 的 rclpy/message stub 机制 (import 时安装);
动态改写 robot / ros.io 的 USE_AGENT 常量 → 走 _agent_tick 分支。

验证:
  - agent 模式不订阅 /material/instruction
  - 启动即停车等待 (占位序列被 abort, 不自动执行)
  - task_pending → reload + pub.enable + 清感知缓存
  - 序列推进到 all_done → notify_done → 回 IDLE (多轮)
  - 中断 → seq.abort + 锁当前朝向 (nav_target 设置) + notify_done
"""
from __future__ import annotations

import contextlib
import io
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from tests.test_robot import (
    ClientCase,
    _joint_msg,
    _odom_msg,
    robot_mod,
)


class AgentCase(ClientCase):
    """agent 模式客户端: 固定 AGENT_MODE=True + 渲染输出重定向 tmp。"""

    AGENT_MODE = True

    def setUp(self) -> None:
        self._agent_tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._agent_tmp.cleanup)
        self._out = str(Path(self._agent_tmp.name) / "seq_agent.yaml")

        import agent.config as ac
        self._patchers = [
            mock.patch.object(ac, "OUTPUT_YAML", self._out),
            # 不启动真实 input 线程 (daemon input 会阻塞测试)
            mock.patch("agent.controller.AgentController.start"),
        ]
        for p in self._patchers:
            p.start()
        self.addCleanup(self._stop_patchers)
        super().setUp()
        self._ctrl = self.client._agent_controller

    def _stop_patchers(self) -> None:
        for p in self._patchers:
            p.stop()

    def _ready(self) -> None:
        """注入里程计/关节反馈 (主循环前置条件)。"""
        self.client._on_odom(_odom_msg())
        self.client._on_joint_state(_joint_msg())
        self.client._yolo_ready = True

    def _submit(self):
        """模拟 controller 已渲染新任务 (task_pending=True)。"""
        with self._ctrl._cv:
            self._ctrl._task_pending = True
            self._ctrl._state = "running"

    def _run_until_done(self, max_ticks: int = 40) -> None:
        """反复 tick 直到全部任务完成且 controller 回 IDLE。"""
        for _ in range(max_ticks):
            self.client._tick()
            if (self.client._seq.all_done
                    and self._ctrl.state == "idle"):
                return
            time.sleep(0.01)
        self.fail("任务未在限时内完成并回 IDLE")


class TestAgentInit(AgentCase):
    def test_no_instruction_subscription(self) -> None:
        """agent 模式不订阅 /material/instruction (指令来自终端)。"""
        topics = [t for t, _ in self.client.subs]
        self.assertNotIn("/material/instruction", topics)
        self.assertIn("/material/detections", topics)  # 感知仍订阅

    def test_agent_controller_started(self) -> None:
        self.assertIsNotNone(self._ctrl)
        # 占位序列已 abort → 启动不执行任务
        self.assertTrue(self.client._seq.all_done)

    def test_startup_parks(self) -> None:
        """有反馈但无任务 → 停车 (零速) + 发布禁用 + 回 IDLE。"""
        self._ready()
        self.client._tick()
        self.assertEqual(self.client.nav.des_lin, 0.0)
        self.assertEqual(self.client.nav.des_ang, 0.0)
        self.assertFalse(self.client.pub._enabled)
        self.assertEqual(self._ctrl.state, "idle")


class TestAgentRun(AgentCase):
    def test_pending_reloads_and_enables(self) -> None:
        """task_pending → reload (加载最新渲染) + pub.enable + 清缓存。"""
        self._ready()
        self.client._targets["box_pink"] = [1.0, 2.0]  # 旧缓存
        self._submit()
        self.client._tick()
        self.assertFalse(self._ctrl.task_pending())     # 已消费
        self.assertTrue(self.client.pub._enabled)
        self.assertEqual(self.client._targets, {})      # 感知缓存已清
        self.assertFalse(self.client._seq.all_done)     # 已加载新任务

    def test_run_to_completion_notifies_idle(self) -> None:
        """加载 → 推进 → all_done → notify_done 回 IDLE (多轮可再提交)。"""
        self._ready()
        self._submit()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self._run_until_done()
        self.assertTrue(self.client._seq.all_done)
        self.assertEqual(self._ctrl.state, "idle")
        self.assertIn("任务执行完毕", buf.getvalue())

    def test_second_round_after_done(self) -> None:
        """完成后再次提交 → 再次加载执行 (多轮循环)。"""
        self._ready()
        self._submit()
        with contextlib.redirect_stdout(io.StringIO()):
            self._run_until_done()
        # 第二轮
        self._submit()
        with contextlib.redirect_stdout(io.StringIO()):
            self.client._tick()
        self.assertFalse(self.client._seq.all_done)
        self.assertEqual(self._ctrl.state, "running")


class TestAgentInterrupt(AgentCase):
    def test_interrupt_aborts_and_holds_heading(self) -> None:
        """中断 → 剩余任务取消 (abort) + rotate 锁当前朝向 + 回 IDLE。"""
        self._ready()
        self._submit()
        with contextlib.redirect_stdout(io.StringIO()):
            self.client._tick()            # 加载 (进入执行)
        # 执行中收到中断
        with self._ctrl._cv:
            self._ctrl._interrupt = True
        with contextlib.redirect_stdout(io.StringIO()):
            self.client._tick()
        self.assertTrue(self.client._seq.all_done)      # abort
        self.assertEqual(self._ctrl.state, "idle")      # 回 IDLE
        # 锁朝向: rotate 目标 = 当前位置, 期望 yaw = 指向当前朝向前方
        # (base_yaw=0 → 目标点 (2.0, 2.0) → yaw=atan2(0,1)=0 → 锁当前朝向)
        self.assertIsNotNone(self.client.nav_target)
        tx, ty, yaw = self.client.nav_target
        self.assertAlmostEqual(tx, 1.0, places=6)       # 当前位置 x
        self.assertAlmostEqual(ty, 2.0, places=6)       # 当前位置 y
        self.assertAlmostEqual(yaw, 0.0, places=6)      # 期望朝向 = 当前 yaw

    def test_interrupt_holding_keeps_pub_enabled(self) -> None:
        """中断稳住阶段: pub 保持启用 (锁朝向命令能发出去, 底盘不漂移)。

        回归: 旧实现中断后 all_done 分支立即 pub.disable() → 发布门控
        禁用零发布 → rotate/lock_yaw 纠偏命令发不出 → 底盘漂移。
        """
        self._ready()
        self._submit()
        with contextlib.redirect_stdout(io.StringIO()):
            self.client._tick()            # 加载 (进入执行)
        with self._ctrl._cv:
            self._ctrl._interrupt = True
        with contextlib.redirect_stdout(io.StringIO()):
            self.client._tick()            # 中断帧
        self.assertTrue(self.client._agent_holding)     # 进入稳住阶段
        self.assertTrue(self.client.pub._enabled)       # pub 未被禁用
        with contextlib.redirect_stdout(io.StringIO()):
            self.client._tick()            # 后续帧持续驱动锁朝向
        self.assertTrue(self.client.pub._enabled)

    def test_interrupt_new_task_exits_holding(self) -> None:
        """新任务提交 → 退出稳住阶段 (reload 正常执行)。"""
        self._ready()
        with self._ctrl._cv:
            self._ctrl._interrupt = True
        with contextlib.redirect_stdout(io.StringIO()):
            self.client._tick()
        self.assertTrue(self.client._agent_holding)
        self._submit()
        with contextlib.redirect_stdout(io.StringIO()):
            self.client._tick()
        self.assertFalse(self.client._agent_holding)    # 退出稳住
        self.assertFalse(self.client._seq.all_done)

    def test_interrupt_then_new_task(self) -> None:
        """中断后仍可提交新任务 (reload 恢复)。"""
        self._ready()
        with self._ctrl._cv:
            self._ctrl._interrupt = True
        with contextlib.redirect_stdout(io.StringIO()):
            self.client._tick()
        self.assertTrue(self.client._seq.all_done)
        self._submit()
        with contextlib.redirect_stdout(io.StringIO()):
            self.client._tick()
        self.assertFalse(self.client._seq.all_done)


if __name__ == "__main__":
    unittest.main()
