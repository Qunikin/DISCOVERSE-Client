"""agent/controller.py — 输入/中断线程 (AgentController)。

状态机 (多轮循环):
    IDLE    阻塞 input() 读中文指令 → planner.plan → renderer.render_multi
            (原子覆盖写 state_sequence_agent.yaml) → 置 task_pending → RUNNING
    RUNNING 主循环执行任务; 本线程 select 轮询 stdin + pynput 全局中断键
            → 中断 → 置 interrupt_requested; 主循环通知 done/aborted → 回 IDLE

中断降级: pynput 延迟导入 (import 即尝试连接 X); 无 DISPLAY → 纯 stdin
关键字中断 (config.INTERRUPT_WORDS)。与主循环通过条件变量同步, 不碰 ROS。

新增功能:
    1. 输入指令后先显示多任务拆解结果
    2. 显示每个子任务对应的模板和参数
    3. 用户确认后再执行 (可选)
"""
from __future__ import annotations

import select
import sys
import threading
from typing import Optional, List, Dict, Any

from agent import config
from agent import planner
from agent import renderer

IDLE = "idle"
RUNNING = "running"
EXITED = "exited"


class AgentController:
    """语言指令输入线程: IDLE 收指令 → 渲染 → RUNNING; 中断/完成 → 回 IDLE。"""

    def __init__(self, out_path: str = config.OUTPUT_YAML,
                 task_dir=config.TASK_DIR,
                 confirm_before_execute: bool = False) -> None:
        """
        Args:
            out_path: 输出 YAML 路径
            task_dir: 模板目录
            confirm_before_execute: 是否在任务执行前要求用户确认
        """
        self.out_path = out_path
        self.task_dir = task_dir
        self.confirm_before_execute = confirm_before_execute
        self._cv = threading.Condition()
        self._state = IDLE
        self._task_pending = False     # 新渲染任务待主循环 reload 加载
        self._interrupt = False        # 中断请求 (主循环消费后复位)
        self._last_error: Optional[str] = None
        self._hotkey = None            # pynput GlobalHotKeys (无 X 时为 None)
        self._thread: Optional[threading.Thread] = None
        self._last_plan_text = ""
        self._current_plan: Optional[List[Dict[str, Any]]] = None

    # ── 主循环侧查询 ───────────────────────────────────────────────────

    @property
    def state(self) -> str:
        with self._cv:
            return self._state

    def task_pending(self) -> bool:
        """是否有新渲染任务待加载。"""
        with self._cv:
            return self._task_pending

    def interrupt_requested(self) -> bool:
        """是否收到中断请求 (消费后复位)。"""
        with self._cv:
            if self._interrupt:
                self._interrupt = False
                return True
            return False

    # ── 主循环侧通知 ───────────────────────────────────────────────────

    def notify_loaded(self) -> None:
        """主循环已 reload 新任务并开始执行 → 清 pending, 置 RUNNING。"""
        with self._cv:
            self._task_pending = False
            if self._state != EXITED:
                self._state = RUNNING
            self._cv.notify_all()

    def notify_done(self) -> None:
        """全部任务执行完毕 → 回 IDLE (等待下一条指令)。"""
        with self._cv:
            if self._state != EXITED:
                self._state = IDLE
            self._cv.notify_all()

    # ── 线程主体 ───────────────────────────────────────────────────────

    def start(self) -> None:
        """启动输入线程 (幂等)。"""
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._run, name="agent-controller", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """请求线程退出 (非阻塞; 线程在下次 input 返回后退出)。"""
        with self._cv:
            self._state = EXITED
            self._cv.notify_all()

    def _run(self) -> None:
        print("[agent] 语言指令模式已启动。输入中文任务指令开始执行; "
              f"输入 {config.EXIT_WORDS} 退出。", flush=True)
        try:
            while True:
                with self._cv:
                    if self._state == EXITED:
                        return
                line = self._read_line_idle()
                if line is None:      # stdin 关闭 → 退出
                    break
                line = line.strip()
                if not line:
                    continue
                if line.lower() in config.EXIT_WORDS:
                    print("[agent] 退出指令输入线程。", flush=True)
                    break
                self._submit_task(line)
        finally:
            with self._cv:
                self._state = EXITED
                self._cv.notify_all()

    def _read_line_idle(self) -> Optional[str]:
        """IDLE 阻塞读一行 (stdin 关闭返回 None)。"""
        try:
            return input()
        except (EOFError, KeyboardInterrupt):
            return None

    # ── 任务提交 ───────────────────────────────────────────────────────

    def _submit_task(self, line: str) -> None:
        """
        规划 + 显示多任务拆解 + 渲染 + 置 pending
        
        流程:
            1. 拆解多任务并显示
            2. LLM 规划 (或规则回退)
            3. 显示每个子任务对应的模板和参数
            4. (可选) 用户确认
            5. 渲染并执行
        """
        # 1. 先拆解多任务
        sub_tasks = planner.parse_multiple_tasks(line)
        
        if len(sub_tasks) > 1:
            print("\n" + "━" * 60)
            print(f"📋 检测到 {len(sub_tasks)} 个子任务:")
            print("━" * 60)
            for i, task in enumerate(sub_tasks, 1):
                print(f"  {i}. {task}")
            print("━" * 60 + "\n")
        
        # 2. 规划
        plan = planner.plan(line, verbose=True)
        if plan is None:
            print("[agent] ❌ 无法解析指令，请重新输入。", flush=True)
            return
        
        self._current_plan = plan
        
        # 3. 显示任务摘要
        self._last_plan_text = planner.plan_to_text(plan)
        print(f"\n[agent] ✅ 生成 {len(plan)} 个任务: {self._last_plan_text}", flush=True)
        
        # 4. (可选) 用户确认
        if self.confirm_before_execute:
            confirm = self._ask_confirmation()
            if not confirm:
                print("[agent] ⏹ 任务已取消，请输入新指令。", flush=True)
                return
        
        # 5. 渲染
        try:
            renderer.render_multi(plan, self.task_dir, self.out_path)
        except Exception as exc:
            print(f"[agent] ❌ 渲染失败: {exc}\n请重新输入指令。", flush=True)
            return
        
        # 6. 置 pending
        with self._cv:
            self._task_pending = True
            self._interrupt = False
            if self._state != EXITED:
                self._state = RUNNING
        
        print("\n[agent] 🚀 任务执行中… 按 ESC 或输入 stop/中断/停下 可中断。", flush=True)

    def _ask_confirmation(self) -> bool:
        """询问用户是否确认执行"""
        print("\n" + "?" * 60)
        print("是否执行以上任务? [y/n] (默认 y): ", end="", flush=True)
        try:
            resp = input().strip().lower()
            return resp in ("", "y", "yes", "是", "确认")
        except (EOFError, KeyboardInterrupt):
            return False

    # ── RUNNING: 中断监听 ──────────────────────────────────────────────

    def poll_interrupt(self) -> None:
        """主循环每帧调用: 轮询 stdin 关键字 + pynput 事件 (非阻塞)。"""
        self._poll_stdin_interrupt()
        if self._hotkey is None:
            self._try_enable_pynput()

    def _poll_stdin_interrupt(self) -> None:
        try:
            if not select.select([sys.stdin], [], [], 0)[0]:
                return
            line = sys.stdin.readline()
            if line and line.strip().lower() in config.INTERRUPT_WORDS:
                self._set_interrupt("stdin")
        except (ValueError, OSError):
            pass   # stdin 非可读流 (如 /dev/null) → 忽略

    def _try_enable_pynput(self) -> None:
        """延迟启用 pynput 全局按键 (import 即连 X; 失败自动降级, 不重试)。"""
        try:
            from pynput import keyboard  # noqa: PLC0415 - 延迟导入
            self._hotkey = keyboard.GlobalHotKeys({
                config.INTERRUPT_KEY: lambda: self._set_interrupt("pynput"),
            })
            self._hotkey.start()
            print(f"[agent] pynput 中断监听已启用 (键: {config.INTERRUPT_KEY})",
                  flush=True)
        except Exception as exc:  # noqa: BLE001 - 无 X/平台不支持 → 降级 stdin
            self._hotkey = None
            print(f"[agent] pynput 不可用 ({exc}), 使用终端输入 "
                  f"{config.INTERRUPT_WORDS} 中断。", flush=True)

    def _set_interrupt(self, source: str) -> None:
        with self._cv:
            self._interrupt = True
        print(f"[agent] ⚠️ 收到中断请求 ({source})", flush=True)