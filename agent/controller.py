"""agent/controller.py — 输入/中断线程 (AgentController)。

状态机 (多轮循环):
    IDLE    收指令 (stdin input() 或 webui submit()) → planner.plan →
            renderer.render_multi (原子覆盖写 state_sequence_agent.yaml)
            → 置 task_pending → RUNNING
    RUNNING 主循环执行任务; 中断源: pynput 全局键 / stdin 关键字 / webui
            request_interrupt → 主循环通知 done/aborted → 回 IDLE

input_mode:
    stdin   (默认) 终端阻塞 input() 读指令; confirm_before_execute 可用
    webui   不读 stdin (IDLE 条件变量等待), 指令来自 WebUI submit();
            终端保留 pynput/关键字中断; confirm_before_execute 忽略

中断降级: pynput 延迟导入 (import 即尝试连接 X); 无 DISPLAY → 纯
stdin/webui 中断。与主循环通过条件变量同步, 不碰 ROS。
"""
from __future__ import annotations

import select
import sys
import threading
from typing import Optional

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
                 confirm_before_execute: bool = False,
                 input_mode: str = "stdin") -> None:
        """out_path/task_dir: 渲染输出路径与模板目录;
        confirm_before_execute: 执行前要求用户确认 ([y/n], 仅 stdin 模式);
        input_mode: "stdin" (终端 input 读指令) | "webui" (submit() 投递)。"""
        self.out_path = out_path
        self.task_dir = task_dir
        self.confirm_before_execute = confirm_before_execute
        self.input_mode = input_mode
        self.on_state_change = None   # 回调: on_state_change(state: str)
        self._cv = threading.Condition()
        self._state = IDLE
        self._task_pending = False     # 新渲染任务待主循环 reload 加载
        self._interrupt = False        # 中断请求 (主循环消费后复位)
        self._last_error: Optional[str] = None
        self._hotkey = None            # pynput GlobalHotKeys (无 X 时为 None)
        self._pynput_failed = False    # pynput 启用失败 (只提示一次)
        self._thread: Optional[threading.Thread] = None
        self._last_plan_text = ""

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

    def _set_state(self, state: str) -> None:
        """置状态 + 通知 on_state_change (webui 圆点/按钮实时更新)。"""
        with self._cv:
            changed = self._state != state
            self._state = state
            self._cv.notify_all()
        if changed and self.on_state_change is not None:
            try:
                self.on_state_change(state)
            except Exception:
                pass   # 监听方异常不阻断状态机

    def notify_loaded(self) -> None:
        """主循环已 reload 新任务并开始执行 → 清 pending, 置 RUNNING。"""
        with self._cv:
            self._task_pending = False
        self._set_state(RUNNING)

    def notify_done(self) -> None:
        """全部任务执行完毕 → 回 IDLE (等待下一条指令)。"""
        self._set_state(IDLE)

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
        if self.input_mode == "webui":
            print("[agent] 语言指令模式已启动 (WebUI 输入)。", flush=True)
        else:
            print("[agent] 语言指令模式已启动。输入任务指令开始执行; "
                  "输入 'exit' 退出。", flush=True)
        try:
            while True:
                with self._cv:
                    if self._state == EXITED:
                        return
                    if self._state == RUNNING:
                        # RUNNING 时让出 stdin (留给主循环中断监听),
                        # 否则 input() 会把 stop/中断 当新指令吞掉。
                        self._cv.wait(timeout=0.5)
                        continue
                    if self.input_mode == "webui":
                        # webui 模式: 不读 stdin, 等 submit() 投递
                        self._cv.wait(timeout=0.5)
                        continue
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

    def _submit_task(self, line: str) -> None:
        """拆解 + 规划 + 确认 + 渲染 + 置 pending (失败提示重输, 保持 IDLE)。"""
        # 1. 规则拆解多任务 (连在一起的任务指令)
        sub_tasks = planner.parse_multiple_tasks(line)
        if len(sub_tasks) > 1:
            print("\n" + "━" * 60)
            print(f"检测到 {len(sub_tasks)} 个子任务:")
            print("━" * 60)
            for i, task in enumerate(sub_tasks, 1):
                print(f"  {i}. {task}")
            print("━" * 60 + "\n")

        # 2. 规划 (LLM + 规则修正/回退)
        plan = planner.plan(line, verbose=True)
        if plan is None:
            print("[agent] 无法解析指令, 请重新输入。", flush=True)
            return
        self._last_plan_text = planner.plan_to_text(plan)
        print(f"\n[agent] 已生成 {len(plan)} 个任务: {self._last_plan_text}",
              flush=True)

        # 3. (可选) 执行前确认 (仅 stdin 模式; webui 模式直接执行)
        if (self.input_mode == "stdin" and self.confirm_before_execute
                and not self._ask_confirmation()):
            print("[agent] 任务已取消, 请输入新指令。", flush=True)
            return

        # 4. 渲染 (原子覆盖写 state_sequence_agent.yaml)
        try:
            renderer.render_multi(plan, self.task_dir, self.out_path)
        except Exception as exc:  # noqa: BLE001 - 渲染/写盘失败 → 提示重输
            print(f"[agent] 渲染失败: {exc}\n请重新输入指令。", flush=True)
            return

        # 5. 置 pending (主循环 reload 加载)
        with self._cv:
            self._task_pending = True
            self._interrupt = False
        self._set_state(RUNNING)
        print("[agent] 任务执行中… 按 X 或输入 stop/中断/停下 可中断。",
              flush=True)

    def _ask_confirmation(self) -> bool:
        """询问用户是否确认执行 ([y/n], 默认 y)。仅 stdin 模式调用。"""
        try:
            resp = input().strip().lower()
            return resp in ("", "y", "yes", "是", "确认")
        except (EOFError, KeyboardInterrupt):
            return False

    # ── WebUI 输入桥接 (input_mode="webui") ────────────────────────────

    def submit(self, line: str) -> bool:
        """WebUI 投递指令 (线程安全)。成功进入规划返回 True;
        RUNNING 状态 (任务执行中) 拒绝, 返回 False。"""
        line = line.strip()
        if not line:
            return False
        with self._cv:
            if self._state == EXITED:
                return False
            if self._state == RUNNING:
                return False
        self._submit_task(line)
        return True

    def request_interrupt(self) -> bool:
        """WebUI 中断请求 (线程安全)。RUNNING 时置中断标记, 返回 True。"""
        with self._cv:
            if self._state != RUNNING:
                return False
            self._interrupt = True
        print("[agent] 收到中断请求 (webui)", flush=True)
        return True

    # ── RUNNING: 中断监听 ──────────────────────────────────────────────

    def poll_interrupt(self) -> None:
        """主循环每帧调用: 轮询 stdin 关键字 + pynput 事件 (非阻塞)。"""
        self._poll_stdin_interrupt()
        if self._hotkey is None and not self._pynput_failed:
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
            self._pynput_failed = True   # 只提示一次, 后续不再重试
            print(f"[agent] pynput 不可用 ({exc}), 使用终端输入 "
                  f"{config.INTERRUPT_WORDS} 中断。", flush=True)

    def _set_interrupt(self, source: str) -> None:
        with self._cv:
            self._interrupt = True
        print(f"[agent] 收到中断请求 ({source})", flush=True)
