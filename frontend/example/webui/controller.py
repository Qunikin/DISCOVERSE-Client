"""smolAgent Web UI 执行控制器(遵守约束: 不修改 smolAgent 目录下任何文件)。

设计要点:
1. 复用 `langchain_agent1.workflow`(模块级 StateGraph 对象),在本进程内二次 compile:
   `compile(checkpointer=MemorySaver(), interrupt_before=["execution"])`。
   因此每个子任务在 execution 节点前暂停,等待 UI 的 execute/skip/stop 命令;
   CLI 中已编译的 `app` 对象完全不受影响。
2. 单任务串行:同一时刻只允许一个 run;busy 时拒绝新提交。
3. 控制语义(经过 langgraph 1.2.10 实测):
   - execute: `Command(resume="proceed")` 恢复执行(该版本 resume=None/空 Command
     有 UnboundLocalError 回归缺陷,必须传标量非 None 值);
   - skip: 同样恢复执行,但运行时包装 `langchain_agent1._run_capability`(execution_node
     按模块全局名动态查找)瞬时返回「跳过成功」→ validation 通过后自然推进;
   - stop(暂停中): 直接放弃图(丢弃中断检查点,下次 run 用新 thread_id);
   - stop(执行中): 置 patch.CANCEL_EVENT,下一次 grab_image 抛 UiStopRequested,
     沿 _run_once→run_capability 传播(锁自动释放),worker 捕获后结束 run。
4. 计划耗尽: 原 agent 图在最后一个子任务完成后没有消费「所有任务已完成」的出口
   (CLI 下表现为最后一步被反复重跑),控制器在 next_task 索引越界时抛 _GraphDone
   主动终止。
5. 日志: worker 内 redirect_stdout 捕获所有 print(agent 节点/专家/DIAG 均 print),
   逐行转 log 事件(带限速防打印风暴);视频帧由 patch 层的 sink 回调直接广播
   (推理线程内取图)。
6. GL 专用线程: MuJoCo 的 GL 上下文不具备跨线程安全性, 环境创建、空闲预览
   抓帧与专家执行全部收敛到同一条 GL 线程(与 CLI 单线程模型同构);
   图 worker 经 _submit_gl 投递能力调用并阻塞等待结果。
"""
from __future__ import annotations

import collections
import contextlib
import io
import os
import sys
import threading
import time
import uuid
from concurrent.futures import Future
from pathlib import Path

from . import events
from . import patch

_AUTO_RESUME_DELAY = 0.5  # 自动模式下 paused 后的停顿,让前端能看到状态刷新


class _GraphDone(Exception):
    """内部信号: 计划耗尽时主动终止图驱动。

    背景: 原 agent 图在最后一个子任务完成后, validation->next_task 会继续沿
    translate->router->execution 走下去(状态『所有任务已完成』没有出口消费),
    CLI 下表现为最后一步被反复重跑。控制器在 next_task 索引越界时抛出本异常,
    放弃当前图(每次 run 使用新 thread_id,丢弃检查点无副作用)。
    """


class _LineIO(io.TextIOBase):
    """逐行截获 stdout 并转成 log 事件的轻量 writer。

    防护: 进程级 redirect_stdout 会把所有线程的 print 都引到这里,
    任何打印风暴(如未来的节点 bug 无限 print)都可能刷爆内存,
    因此对日志行做限速, 超限只提示一次并丢弃。
    """

    MAX_LINES_PER_SEC = 2000

    def __init__(self, emit):
        self._emit = emit
        self._buf = ""
        self._win_start = 0.0
        self._win_count = 0
        self._throttled = False

    def write(self, s):
        if not isinstance(s, str):
            s = str(s)
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            line = line.rstrip()
            if not line:
                continue
            now = time.monotonic()
            if now - self._win_start > 1.0:
                self._win_start = now
                self._win_count = 0
                self._throttled = False
            self._win_count += 1
            if self._win_count <= self.MAX_LINES_PER_SEC:
                self._emit(events.log(line))
            elif not self._throttled:
                self._throttled = True
                self._emit(events.log("[ui] 日志输出过快, 已节流丢弃 (仅提示一次)"))
        return len(s)

    def flush(self):
        pass


class ExecutionController:
    """单任务串行的执行控制器。线程安全: 所有跨线程状态用锁/Condition 保护。"""

    def __init__(self, smolagent_dir: str | Path):
        self.smolagent_dir = str(Path(smolagent_dir).resolve())
        self.auto = True                      # 自动模式: paused 后自动 execute
        self._lock = threading.Lock()
        self._cv = threading.Condition()
        self._clients = set()                 # WsClient(带 asyncio.Queue)
        self._clients_lock = threading.Lock()
        self._cmd = None                      # 待处理命令: execute / skip / stop
        self._paused = False
        self._executing = False
        self._worker = None
        self._run_id = None
        self._run_index = -1                  # 当前子任务索引(0-based)
        self._plan = []
        self._summary = {}                    # index -> 子任务执行摘要
        self._env_loaded = False
        self._ready = False
        self._app = None
        self._la = None                       # langchain_agent1 模块
        self._skip_pending = False            # worker 消费 skip 命令后置位
        self._stop_pending = False            # 保险: 停止标记(当前未使用, 预留)
        self._orig_run_capability = None      # 被包装的原始 _run_capability
        # GL 专用线程: 共享环境的创建、空闲预览抓帧、专家执行全部收敛到这一条
        # 线程, 与 CLI 的单线程模型同构, 避免 GL 上下文跨线程导致的段错误。
        self._gl_thread = None
        self._gl_cond = threading.Condition()
        self._gl_queue = collections.deque()  # (fn, Future)
        self._gl_stop = threading.Event()

    # ------------------------------------------------------------------ 初始化
    def ensure_ready(self) -> None:
        """惰性初始化: 加入路径 -> 导入 langchain_agent1 -> 二次 compile -> 打补丁。"""
        if self._ready:
            return
        with self._lock:
            if self._ready:
                return
            if self.smolagent_dir not in sys.path:
                sys.path.insert(0, self.smolagent_dir)
            # 与 CLI 相同 cwd,规避中文路径/相对路径问题
            os.chdir(self.smolagent_dir)

            import langchain_agent1
            from langgraph.checkpoint.memory import MemorySaver

            self._la = langchain_agent1
            self._app = langchain_agent1.workflow.compile(
                checkpointer=MemorySaver(),
                interrupt_before=["execution"],
            )
            patch.patch_grab_image(frame_hz=10.0)
            self._install_execution_guard()

            # 可选: 环境变量提供的 key 覆盖文件内硬编码 key(不改文件, 仅本进程生效)
            key = os.environ.get("DASHSCOPE_API_KEY")
            if key:
                try:
                    from langchain.chat_models import init_chat_model
                    langchain_agent1.model = init_chat_model(
                        "qwen3-vl-8b-instruct-9d5fc68ca5ad",
                        model_provider="openai",
                        api_key=key,
                        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                        temperature=0,
                    )
                except Exception as e:  # 覆盖失败不阻断, 沿用文件内配置
                    self.emit(events.log(f"[controller] DASHSCOPE_API_KEY 覆盖失败: {e}"))
            self._ready = True

    def _install_execution_guard(self) -> None:
        """运行时包装 langchain_agent1._run_capability(execution_node 按模块
        全局名动态查找,因此对本进程已编译的图同样生效;不改任何 smolAgent 文件)。

        - skip: 返回「跳过成功」的瞬时结果(不触达环境/策略/GPU),validation 判定
          通过后自然推进到下一子任务 —— 完全避开 LangGraph Command(update) 与
          节点返回整份 state 同一步写同一通道的冲突问题。
        - stop 保险: 若停止标记仍存在(理论上不经过此处),抛 UiStopRequested。
        """
        la = self._la
        self._orig_run_capability = la._run_capability

        def _guarded(capability: str, task: str) -> str:
            if self._skip_pending:
                self._skip_pending = False
                return "用户手动跳过该子任务 (skip) | 跳过成功"
            if self._stop_pending:
                self._stop_pending = False
                raise patch.UiStopRequested("用户停止执行")
            # 修正 checkpoint 里写死的训练机 VLM 路径(幂等, 不落盘)
            patch.patch_vlm_model_path()

            def _run():
                result = self._orig_run_capability(capability, task)
                if capability == "transport":
                    # mmk2 搬运: 状态机走完即成功, 不做成败判定/不重试,
                    # 直接进入下一个子任务 (validation 按「成功」放行)。
                    result = f"{result} | 状态机执行完毕, 视为成功"
                return result

            # 实际执行转发到 GL 专用线程(与空闲预览共用同一线程/同一环境),
            # 图 worker 阻塞等待结果;GL 线程未启动(预览关闭)时直接在当前线程执行。
            return self._submit_gl(_run)

        la._run_capability = _guarded

    # ------------------------------------------------------------------ 客户端管理
    def add_client(self, client) -> None:
        with self._clients_lock:
            first = not self._clients
            self._clients.add(client)
        if first:
            patch.set_frame_sink(self.broadcast_frame)
            self._start_gl_thread()
        client.push(events.state(self.public_state()))

    def remove_client(self, client) -> None:
        with self._clients_lock:
            self._clients.discard(client)
            empty = not self._clients
        if empty:
            # 只清空帧接收器;GL 线程进程级常驻(共享环境单例绑定该线程,
            # 停止再重启会跨线程使用旧 GL 上下文, 反而引入段错误风险)。
            patch.set_frame_sink(None)

    def emit(self, event: dict) -> None:
        with self._clients_lock:
            clients = list(self._clients)
        for c in clients:
            c.push(event)

    def broadcast_frame(self, channel: int, jpeg: bytes) -> None:
        with self._clients_lock:
            clients = list(self._clients)
        if not clients:
            return
        for c in clients:
            c.push(("frame", channel, jpeg))

    # ---------------------------------------------------------------- GL 专用线程
    # 设计动机: MuJoCo 的 GL 上下文不具备跨线程安全性, 环境创建与渲染/抓帧
    # 必须在同一条线程完成。因此把「共享环境创建 + 空闲预览抓帧 + 专家执行」
    # 全部收敛到这一条 GL 线程, 与 CLI 单线程模型同构:
    #   - 首个浏览器连接时启动线程, 惰性创建共享环境并进入空闲预览循环;
    #   - 图 worker 需要执行能力时, 通过 _submit_gl 把调用投递到 GL 线程并阻塞
    #     等待结果(执行期间 GL 线程自然暂停预览, 无需额外加锁);
    #   - WEBUI_PREVIEW=0 时不启动 GL 线程, 能力调用退回图 worker 线程直接执行,
    #     与 CLI 行为一致(供冒烟测试/无预览部署使用)。

    def _start_gl_thread(self) -> None:
        if os.environ.get("WEBUI_PREVIEW", "1") == "0":
            return
        with self._lock:
            if self._gl_thread is not None and self._gl_thread.is_alive():
                return
            self._gl_stop.clear()
            t = threading.Thread(target=self._gl_loop, daemon=True,
                                 name="smolagent-gl")
            self._gl_thread = t
            t.start()

    def _stop_gl_thread(self) -> None:
        # 仅在没有任务运行时停止(运行中退出连接, 由 worker 结束后自动空闲)
        if self._worker is not None and self._worker.is_alive():
            return
        self._gl_stop.set()
        with self._gl_cond:
            self._gl_cond.notify_all()

    def _submit_gl(self, fn):
        """把能力执行投递到 GL 线程并阻塞等待结果;GL 线程未启动时直接执行。"""
        with self._lock:
            alive = self._gl_thread is not None and self._gl_thread.is_alive()
        if not alive:
            return fn()
        fut = Future()
        with self._gl_cond:
            self._gl_queue.append((fn, fut))
            self._gl_cond.notify_all()
        return fut.result()   # 异常(UiStopRequested 等)在此重新抛出, 与 CLI 一致

    def _gl_loop(self) -> None:
        try:
            self.ensure_ready()
            patch.patch_vlm_model_path()   # 专家加载前修正 VLM 路径(幂等)
            import policy_runners  # 惰性导入(含 lerobot/torch, 较重)
            env = policy_runners.get_shared_env()   # 环境在本线程创建, 终身复用
        except Exception as e:
            self.emit(events.log(f"[gl] 共享环境创建失败, 画面不可用: {e}"))
            return
        self._env_loaded = True
        self.emit(events.log("[gl] 共享场景已创建, 空闲预览启动 (agent/side 两路画面)"))
        self.emit(events.state(self.public_state()))
        while not self._gl_stop.is_set():
            # 1) 优先执行提交的能力任务(执行期间不抓帧, 天然互斥)
            item = None
            with self._gl_cond:
                if self._gl_queue:
                    item = self._gl_queue.popleft()
                elif not self._gl_stop.is_set():
                    self._gl_cond.wait(timeout=0.05)
            if item is not None:
                fn, fut = item
                try:
                    fut.set_result(fn())
                except BaseException as e:
                    fut.set_exception(e)
                continue
            if self._gl_stop.is_set():
                break
            # 2) 空闲预览: 有浏览器连接才抓帧
            if patch.has_sink():
                try:
                    env.grab_image()   # 经补丁层推送三路画面(约 10Hz 节流)
                except patch.UiStopRequested:
                    pass               # 停止信号残留, 等待 worker 清理
                except Exception:
                    self._gl_stop.wait(0.5)   # 图形环境抖动时降频重试, 避免刷日志
        self.emit(events.log("[gl] GL 线程退出"))

    # ------------------------------------------------------------------ 命令入口
    def handle_command(self, type_: str, payload=None) -> dict:
        if type_ == "submit":
            text = str((payload or {}).get("text", ""))
            ok, msg = self.submit_task(text)
            return {"ok": ok, "message": msg}
        if type_ == "execute":
            return {"ok": self._set_cmd("execute")}
        if type_ == "skip":
            return {"ok": self._set_cmd("skip")}
        if type_ == "stop":
            self.stop()
            return {"ok": True}
        if type_ == "auto":
            self.auto = bool((payload or {}).get("enabled", True))
            self.emit(events.state(self.public_state()))
            return {"ok": True}
        return {"ok": False, "message": f"未知命令: {type_}"}

    def _set_cmd(self, name: str) -> bool:
        with self._cv:
            if self._worker is None or not self._worker.is_alive():
                return False
            if not self._paused:
                return False
            self._cmd = name
            self._cv.notify_all()
            return True

    def stop(self) -> None:
        """停止: 已暂停时经命令队列走 Command(goto=END);
        执行中则置 CANCEL_EVENT,下一次 grab_image 抛异常中断推理。"""
        with self._cv:
            self._cmd = "stop"
            self._cv.notify_all()
        if self._executing and not self._paused:
            patch.CANCEL_EVENT.set()

    def submit_task(self, text: str):
        text = (text or "").strip()
        if not text:
            return False, "任务内容为空"
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return False, "已有任务在执行,请等待结束或先停止"
            patch.CANCEL_EVENT.clear()
            run_id = uuid.uuid4().hex
            self._run_id = run_id
            self._plan = []
            self._summary = {}
            self._run_index = -1
            self._worker = threading.Thread(
                target=self._worker_main, args=(run_id, text),
                daemon=True, name=f"smolagent-run-{run_id[:8]}",
            )
            self._worker.start()
        return True, f"任务已提交 ({run_id[:8]})"

    def public_state(self) -> dict:
        alive = self._worker is not None and self._worker.is_alive()
        status = "idle"
        if alive:
            status = "paused" if self._paused else "running"
        return {
            "status": status,
            "auto": self.auto,
            "env_loaded": self._env_loaded,
            "run_id": self._run_id,
            "current": self._current_info() if alive else None,
        }

    def _current_info(self) -> dict | None:
        if 0 <= self._run_index < len(self._plan):
            it = self._plan[self._run_index]
            return {
                "index": self._run_index,
                "capability": it.get("capability"),
                "raw": it.get("raw"),
                "english": it.get("english"),
            }
        return None

    # ------------------------------------------------------------------ worker
    def _worker_main(self, run_id: str, text: str) -> None:
        self.ensure_ready()
        from langchain_core.messages import HumanMessage

        config = {"configurable": {"thread_id": run_id}}
        state = {
            "messages": [HumanMessage(content=text)],
            "prompt": text,
            "task_queue": [],
            "plan": [],
            "current_plan_index": 0,
            "current_capability": "",
            "timeout": 120.0,
            "current_task_index": 0,
            "current_task": "",
            "english_prompt": "",
            "model_output": "",
            "status": "",
            "retry_count": 0,
            "result": "",
        }
        finished_status = "finished"
        stop_requested = False
        self.emit(events.log(f"[ui] 收到任务: {text}"))
        self.emit(events.state(self.public_state()))
        try:
            with contextlib.redirect_stdout(_LineIO(self.emit)):
                input_ = state
                while True:
                    self._executing = True
                    interrupted = False
                    try:
                        for chunk in self._app.stream(input_, config, stream_mode="updates"):
                            if "__interrupt__" in chunk:
                                interrupted = True
                                self._executing = False
                                self._paused = True
                                self.emit(events.paused(self._current_info()))
                                self.emit(events.state(self.public_state()))
                                cmd = self._wait_command()
                                self._paused = False
                                if cmd == "skip":
                                    # 跳过 = 恢复执行, 但执行层守卫瞬时返回「跳过成功」,
                                    # validation 通过后自然进入下一子任务
                                    self._skip_pending = True
                                    input_ = self._resume_cmd()
                                elif cmd == "stop":
                                    # 停止 = 直接放弃当前图(不 resume, 丢弃中断检查点;
                                    # 下次提交用新 thread_id, 互不影响)
                                    stop_requested = True
                                    patch.CANCEL_EVENT.clear()
                                    self._emit_subtask_end(
                                        result="未执行 (用户停止)", status="未完成",
                                        retry=0, interrupted=True)
                                else:  # execute
                                    input_ = self._resume_cmd()
                                break
                            for node, upd in chunk.items():
                                if isinstance(upd, dict):
                                    self._dispatch(node, upd)
                    except patch.UiStopRequested:
                        self._emit_interrupted()
                        finished_status = "stopped"
                        break
                    except _GraphDone:
                        finished_status = "finished"
                        break
                    except Exception as e:
                        self.emit(events.log(f"[controller] 执行异常: {e}"))
                        self.emit(events.error(f"执行异常: {e}"))
                        finished_status = "error"
                        break
                    finally:
                        self._executing = False
                        self._paused = False
                    if stop_requested or not interrupted:
                        # 图自然结束(全部任务完成)或用户停止
                        if stop_requested:
                            finished_status = "stopped"
                        break
        finally:
            patch.CANCEL_EVENT.clear()
            self.emit(events.run_finished(finished_status, summary=self._summary_list()))
            self.emit(events.state(self.public_state()))

    def _resume_cmd(self):
        """构造恢复执行的 Command。

        注意 langgraph 1.2.10 的回归缺陷: Command(resume=None)(及空 Command)
        会在内部触发 UnboundLocalError('resume_is_map');必须传标量非 None 值。
        interrupt_before 产生的节点级中断不消费该值,内容任意。
        """
        from langgraph.types import Command
        return Command(resume="proceed")

    def _wait_command(self) -> str:
        with self._cv:
            if self.auto:
                self._cv.wait(timeout=_AUTO_RESUME_DELAY)
            while self._cmd is None and not self.auto:
                self._cv.wait()
            cmd = self._cmd or "execute"
            self._cmd = None
            return cmd

    def _dispatch(self, node: str, state: dict) -> None:
        if node == "plan":
            plan = state.get("plan") or []
            self._plan = plan
            self.emit(events.plan_update(plan))
        elif node == "next_task":
            idx = state.get("current_plan_index", 0)
            # 计划耗尽: 原图没有消费「所有任务已完成」的出口, 必须主动终止,
            # 否则会带着过期任务无限重跑 execution (见 _GraphDone 说明)。
            if idx >= len(self._plan):
                raise _GraphDone()
            self._run_index = idx
            item = self._plan[idx] if 0 <= idx < len(self._plan) else {}
            self.emit(events.subtask_start(
                index=idx,
                capability=state.get("current_capability", ""),
                raw=item.get("raw", ""),
                english=item.get("english", ""),
                timeout=item.get("timeout"),
                auto=bool(item.get("auto")),
            ))
            if 0 <= idx < len(self._plan):
                self._summary[idx] = {
                    "raw": item.get("raw", ""),
                    "capability": item.get("capability", ""),
                    "english": item.get("english", ""),
                    "auto": bool(item.get("auto")),
                }
        elif node == "validation":
            result = state.get("result", "")
            skipped = "跳过" in str(result)
            self._emit_subtask_end(
                result=result,
                status=state.get("status", ""),
                retry=state.get("retry_count", 0),
                skipped=skipped,
            )
        elif node == "retry_handler":
            self.emit(events.log(f"[agent] 子任务未完成,第 {state.get('retry_count', 0)} 次重试..."))
        elif node == "execution":
            self._env_loaded = True
        # parse / translate / router 等节点无需结构化事件

    def _emit_subtask_end(self, result: str, status: str, retry: int, **extra) -> None:
        idx = self._run_index
        self.emit(events.subtask_end(
            index=idx, result=result, status=status, retry=retry, **extra))
        if idx in self._summary:
            self._summary[idx].update(
                {"result": result, "status": status, "retry": retry, **extra})

    def _emit_skip(self) -> None:
        """已废弃: 跳过改由执行层守卫瞬时返回实现,validation 事件中带 skipped 标记。"""
        pass

    def _emit_interrupted(self) -> None:
        self._emit_subtask_end(
            result="用户中断 (stop)", status="未完成", retry=0, interrupted=True)
        self.emit(events.log("[ui] 用户中断,停止执行"))

    def _summary_list(self) -> list:
        return [self._summary[i] for i in sorted(self._summary)]
