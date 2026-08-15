"""test_agent_controller.py — agent/controller.py 单元测试。

不依赖真实 input 阻塞 / 真实 LLM / 真实 pynput:
  - mock planner.plan / renderer.render_multi / sys.stdin
  - 验证状态机流转: IDLE → RUNNING (pending) → notify_done 回 IDLE → 多轮
  - 中断标志消费与复位
  - pynput 降级 (import 失败 → 不崩溃)
"""
from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from agent.controller import AgentController, IDLE, RUNNING, EXITED

ROOT = Path(__file__).resolve().parent.parent


class TestAgentController(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = str(Path(self.tmp.name) / "state_sequence_agent.yaml")
        self.ctrl = AgentController(out_path=self.out)

    # ── 状态机流转 (不启动线程, 直接驱动内部方法) ──
    def test_initial_state_idle(self):
        self.assertEqual(self.ctrl.state, IDLE)

    def test_submit_success_pending_and_running(self):
        with mock.patch.object(self.ctrl, "_read_line_idle",
                               return_value="把桌面的粉色盒子放到货架第4层"), \
                mock.patch("agent.controller.planner.plan",
                           return_value=[{"template": "taskA",
                                          "params": {"target_body": "box_pink",
                                                     "level": 3}}]), \
                mock.patch("agent.controller.renderer.render_multi",
                           return_value=""):
            self.ctrl._submit_task("把桌面的粉色盒子放到货架第4层")
        self.assertTrue(self.ctrl.task_pending())
        self.assertEqual(self.ctrl.state, RUNNING)

    def test_submit_failure_stays_idle(self):
        """规划失败 → 不置 pending, 保持 IDLE。"""
        with mock.patch("agent.controller.planner.plan", return_value=None):
            self.ctrl._submit_task("乱七八糟的指令")
        self.assertFalse(self.ctrl.task_pending())
        self.assertEqual(self.ctrl.state, IDLE)

    def test_submit_render_error_stays_idle(self):
        """渲染失败 (ValueError) → 不置 pending, 保持 IDLE。"""
        with mock.patch("agent.controller.planner.plan",
                        return_value=[{"template": "taskA", "params": {}}]), \
                mock.patch("agent.controller.renderer.render_multi",
                           side_effect=ValueError("bad yaml")):
            self.ctrl._submit_task("任务")
        self.assertFalse(self.ctrl.task_pending())
        self.assertEqual(self.ctrl.state, IDLE)

    def test_notify_loaded_clears_pending(self):
        self.test_submit_success_pending_and_running()
        self.ctrl.notify_loaded()
        self.assertFalse(self.ctrl.task_pending())
        self.assertEqual(self.ctrl.state, RUNNING)

    def test_notify_done_returns_idle(self):
        """执行完毕 → 回 IDLE, 可再次提交 (多轮循环)。"""
        self.test_submit_success_pending_and_running()
        self.ctrl.notify_loaded()
        self.ctrl.notify_done()
        self.assertEqual(self.ctrl.state, IDLE)
        # 第二轮
        with mock.patch("agent.controller.planner.plan",
                        return_value=[{"template": "taskE", "params": {}}]), \
                mock.patch("agent.controller.renderer.render_multi",
                           return_value=""):
            self.ctrl._submit_task("返回结束区")
        self.assertTrue(self.ctrl.task_pending())

    # ── 中断 ──
    def test_interrupt_consume_once(self):
        with mock.patch.object(self.ctrl, "_set_interrupt") as m:
            pass
        self.ctrl._set_interrupt("stdin")
        self.assertTrue(self.ctrl.interrupt_requested())
        # 消费后复位
        self.assertFalse(self.ctrl.interrupt_requested())

    def test_poll_stdin_interrupt(self):
        with mock.patch("sys.stdin", new_callable=mock.MagicMock) as stdin:
            stdin.fileno.return_value = 0
            with mock.patch("select.select", return_value=([stdin], [], [])):
                with mock.patch("builtins.input", side_effect=EOFError):
                    stdin.readline.return_value = "stop\n"
                    self.ctrl._poll_stdin_interrupt()
        self.assertTrue(self.ctrl.interrupt_requested())

    def test_poll_stdin_no_line_no_interrupt(self):
        with mock.patch("select.select", return_value=([], [], [])):
            self.ctrl._poll_stdin_interrupt()
        self.assertFalse(self.ctrl.interrupt_requested())

    # ── pynput 降级 ──
    def test_pynput_unavailable_degrades_gracefully(self):
        """import pynput 失败 → 不抛异常, 后续继续用 stdin。"""
        with mock.patch("builtins.__import__",
                        side_effect=ImportError("no X")):
            self.ctrl._try_enable_pynput()
        self.assertIsNone(self.ctrl._hotkey)
        self.assertTrue(self.ctrl._pynput_failed)

    def test_pynput_failed_only_tries_once(self):
        """失败后 poll_interrupt 不再重复尝试 (提示只出现一次)。"""
        with mock.patch("builtins.__import__",
                        side_effect=ImportError("no X")):
            self.ctrl._try_enable_pynput()
        with mock.patch.object(self.ctrl, "_try_enable_pynput") as m:
            self.ctrl.poll_interrupt()
            self.ctrl.poll_interrupt()
            m.assert_not_called()

    def test_pynput_available_starts_listener(self):
        """pynput 可用 → 启动 GlobalHotKeys 监听。"""
        import types
        fake_hotkey = mock.MagicMock()
        fake_keyboard = mock.MagicMock()
        fake_keyboard.GlobalHotKeys.return_value = fake_hotkey
        # 同时 stub pynput 包与 keyboard 子模块: 真实 pynput/__init__.py
        # 会 import mouse (无 X 抛 ImportError), 容器内必须整体替换。
        # pynput 包用 ModuleType (MagicMock 会拦截 getattr 属性,
        # from pynput import keyboard 永远取不到 sys.modules 里的 fake)
        pynput_mod = types.ModuleType("pynput")
        with mock.patch.dict("sys.modules", {
                "pynput": pynput_mod,
                "pynput.keyboard": fake_keyboard}):
            self.ctrl._try_enable_pynput()
        self.assertIs(self.ctrl._hotkey, fake_hotkey)
        fake_hotkey.start.assert_called_once()

    # ── 线程生命周期 ──
    def test_start_stop_thread(self):
        """start 启动线程; mock EOF 后线程退出 (不挂 daemon 崩溃)。"""
        with mock.patch.object(self.ctrl, "_read_line_idle",
                               return_value=None):
            self.ctrl.start()
            self.assertIsNotNone(self.ctrl._thread)
            self.ctrl._thread.join(timeout=2.0)
        self.assertEqual(self.ctrl.state, EXITED)

    def test_exit_word_stops_thread(self):
        """IDLE 输入 exit → 线程退出。"""
        with mock.patch.object(self.ctrl, "_read_line_idle",
                               side_effect=["exit"]):
            self.ctrl._run()
        self.assertEqual(self.ctrl.state, EXITED)

    def test_eof_stops_thread(self):
        with mock.patch.object(self.ctrl, "_read_line_idle",
                               return_value=None):
            self.ctrl._run()
        self.assertEqual(self.ctrl.state, EXITED)

    def test_running_state_does_not_read_stdin(self):
        """RUNNING 时线程不调用 input() — stdin 留给主循环中断监听。

        回归: 旧实现 RUNNING 也阻塞 input(), 用户输入 stop/中断 会被
        当作新指令吞掉 (LLM 幻觉规划 → 重新加载任务, 无法中断)。
        """
        t_reads = []

        def fake_read():
            t_reads.append(time.monotonic())
            if len(t_reads) == 1:
                return "把桌面的粉色盒子放到货架第4层"
            return None    # 回 IDLE 后 EOF → 退出线程

        with mock.patch.object(self.ctrl, "_read_line_idle",
                               side_effect=fake_read):
            with mock.patch("agent.controller.planner.plan",
                            return_value=[{"template": "taskA",
                                           "params": {"target_body": "box_pink",
                                                      "level": 3}}]), \
                    mock.patch("agent.controller.renderer.render_multi",
                               return_value=""):
                # RUNNING 后线程应停在条件变量等待 (不读 stdin);
                # 0.2s 后模拟主循环执行完毕 → notify_done 唤醒回 IDLE
                def _done_after_running():
                    self.ctrl.notify_done()
                timer = threading.Timer(0.2, _done_after_running)
                timer.start()
                self.ctrl._run()
                timer.cancel()
        # 第 2 次读 stdin 必须发生在 RUNNING 等待之后 (≥0.15s 间隔),
        # 旧实现会立即再次 input() (间隔≈0) → 无法中断的回归
        self.assertEqual(len(t_reads), 2)
        self.assertGreaterEqual(t_reads[1] - t_reads[0], 0.15)
        self.assertEqual(self.ctrl.state, EXITED)


class TestWebuiMode(unittest.TestCase):
    """input_mode="webui": 不读 stdin, 指令来自 submit()/request_interrupt()。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = str(Path(self.tmp.name) / "state_sequence_agent.yaml")
        self.ctrl = AgentController(out_path=self.out, input_mode="webui")
        self._plan_patch = mock.patch(
            "agent.controller.planner.plan",
            return_value=[{"template": "taskA",
                           "params": {"target_body": "box_pink", "level": 3}}])
        self._render_patch = mock.patch(
            "agent.controller.renderer.render_multi", return_value="")

    def test_submit_public_sets_pending(self):
        """submit() 投递 → pending + RUNNING (与 stdin 模式同语义)。"""
        with self._plan_patch, self._render_patch:
            ok = self.ctrl.submit("把桌面的粉色盒子放到货架第4层")
        self.assertTrue(ok)
        self.assertTrue(self.ctrl.task_pending())
        self.assertEqual(self.ctrl.state, RUNNING)

    def test_submit_rejected_when_running(self):
        """RUNNING 时 submit 拒绝 (不调规划)。"""
        with self._plan_patch, self._render_patch:
            self.ctrl.submit("第一个任务")
        with mock.patch("agent.controller.planner.plan") as m:
            ok = self.ctrl.submit("第二个任务")
        m.assert_not_called()
        self.assertFalse(ok)

    def test_submit_empty_rejected(self):
        self.assertFalse(self.ctrl.submit("   "))
        self.assertFalse(self.ctrl.submit(""))

    def test_request_interrupt_running(self):
        with self._plan_patch, self._render_patch:
            self.ctrl.submit("任务")
        self.assertTrue(self.ctrl.request_interrupt())
        self.assertTrue(self.ctrl.interrupt_requested())

    def test_request_interrupt_idle_rejected(self):
        self.assertFalse(self.ctrl.request_interrupt())

    def test_webui_skips_confirmation(self):
        """webui 模式忽略 confirm_before_execute (无 stdin 可问)。"""
        self.ctrl.confirm_before_execute = True
        with self._plan_patch, self._render_patch, \
                mock.patch.object(self.ctrl, "_ask_confirmation") as m:
            ok = self.ctrl.submit("任务")
        self.assertTrue(ok)
        m.assert_not_called()

    def test_webui_run_never_reads_stdin(self):
        """webui 模式 _run 全程不调 input() — stdin 无人读, 无争抢。

        流程: 线程启动 → IDLE 等待 → submit 投递 → RUNNING →
        主循环 notify_done → 回 IDLE → 再次 submit → 多轮。
        """
        t_reads = []

        def fake_read():
            t_reads.append(1)
            return None    # EOF → 线程退出 (若被调用)

        def _drive():
            with self._plan_patch, self._render_patch:
                self.ctrl.submit("把桌面的粉色盒子放到货架第4层")
                self.ctrl.notify_loaded()
                self.ctrl.notify_done()
                self.ctrl.submit("返回结束区")
                self.ctrl.notify_loaded()
                self.ctrl.notify_done()
            # 关键: 不 stop() 则 _run 在 IDLE 无限等待 (webui 不读 stdin)
            self.ctrl.stop()

        with mock.patch.object(self.ctrl, "_read_line_idle",
                               side_effect=fake_read):
            timer = threading.Timer(0.15, _drive)
            timer.start()
            self.ctrl._run()
            timer.cancel()
        self.assertEqual(t_reads, [])     # 从未读 stdin
        self.assertEqual(self.ctrl.state, EXITED)


if __name__ == "__main__":
    unittest.main()
