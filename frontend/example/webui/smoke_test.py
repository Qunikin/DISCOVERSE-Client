"""控制闭环冒烟测试(可重复运行): 桩掉 LLM 与执行层,只验证 LangGraph 控制闭环。

用法:
    /home/wjw/anaconda3/envs/lerobot/bin/python smoke_test.py

验证点:
1. interrupt_before=["execution"] 在 execution 前暂停 (paused 事件)
2. execute -> Command(resume="proceed") 正常恢复执行(langgraph 1.2.10 的
   resume=None 有回归缺陷,必须传标量非 None 值)
3. skip  -> 执行层守卫瞬时返回「跳过成功」, 自然推进下一子任务
4. stop  -> 暂停中直接放弃图, run_finished 状态为 stopped
5. 事件序列完整 (plan_update/subtask_start/subtask_end/paused/run_finished)

注意: worker 的 redirect_stdout 是进程级全局的,本测试所有调试输出一律走
stderr,避免被劫持进事件队列造成自激放大。
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# 控制闭环测试不需要真实 MuJoCo 环境: 关闭空闲预览, 避免弹窗/加载重型依赖
os.environ.setdefault("WEBUI_PREVIEW", "0")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "smolAgent"))

# 先导入并桩掉 LLM 与执行层,再初始化控制器(守卫会捕获桩作为原始执行函数)
import langchain_agent1  # noqa: E402


class StubLLM:
    """抛异常使 plan_node 走规则兜底(不访问网络)。"""

    def invoke(self, *a, **k):
        raise RuntimeError("stub: no llm")


langchain_agent1.model = StubLLM()
langchain_agent1._run_capability = lambda cap, task: f"测试执行成功 | 能力: {cap}"

from webui.controller import ExecutionController  # noqa: E402


class FakeClient:
    """模拟一个浏览器连接, 记录所有事件。"""

    def __init__(self):
        self.events = []

    def push(self, item):
        self.events.append(item)


def wait_cond(events, cond, timeout=30.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(0.1)
        if cond(events):
            return True
    return False


def by_type(events, name):
    return [e for e in events if isinstance(e, dict) and e.get("type") == name]


def dump(events, title):
    """输出到 stderr 且先快照: worker 的 redirect_stdout 是进程级全局的,
    print 到 stdout 会被劫持进 events 列表造成自激放大,必须规避。"""
    print(f"--- {title} ---", file=sys.stderr)
    for e in list(events):
        if isinstance(e, tuple) and e and e[0] == "frame":
            print(f"  {'frame':>14} ch={e[1]} {len(e[2])}B", file=sys.stderr)
        elif isinstance(e, dict):
            p = e["payload"] or {}
            if e["type"] == "log":
                detail = p.get("line", "")[:60]
            elif e["type"] in ("subtask_start", "subtask_end", "paused"):
                detail = (f"index={p.get('index', '')} skipped={p.get('skipped', '')} "
                          + str(p.get("result", p.get("capability", "")))[:48])
            elif e["type"] == "run_finished":
                detail = p.get("status", "")
            else:
                detail = ""
            print(f"  {e['type']:>14} {detail}", file=sys.stderr)
        else:
            print("  ", repr(e)[:60], file=sys.stderr)


def main():
    import resource
    import threading

    def dbg(*a):
        print(*a, file=sys.stderr, flush=True)

    def rss():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576

    stop_watch = [False]

    def watch():
        from collections import Counter
        while not stop_watch[0]:
            time.sleep(2)
            tail = ev[-3000:]
            kinds = Counter((e.get("type") if isinstance(e, dict) else ("frame" if isinstance(e, tuple) else type(e).__name__)) for e in tail)
            sample = [e.get("payload", {}).get("line", "") for e in tail if isinstance(e, dict) and e.get("type") == "log"]
            dbg(f"watch RSS={rss():.2f}GB events={len(ev)} kinds={dict(kinds)} sample={sample[-3:]}")

    c = ExecutionController(str(ROOT / "smolAgent"))
    c.ensure_ready()
    c.auto = False  # 手动模式

    client = FakeClient()
    c.add_client(client)
    ev = client.events
    threading.Thread(target=watch, daemon=True).start()

    # =============== 第一个 run: execute + skip ===============
    dbg("step1: submit")
    ok, msg = c.submit_task("把8号滚轮放到另一个传送带")
    dbg(f"step1: submit ok={ok} RSS={rss():.2f}GB")
    assert wait_cond(ev, lambda e: by_type(e, "paused")), "FAIL: 未出现 paused"
    dbg(f"step2: paused ✓ RSS={rss():.2f}GB events={len(ev)}")
    plans = by_type(ev, "plan_update")
    dbg(f"1) paused ✓  plan 步骤数: {len(plans[-1]['payload']['plan'])}")
    assert len(plans[-1]["payload"]["plan"]) == 2, "FAIL: 计划应为 2 步 (expert1+自动transport)"

    # execute 恢复执行 (stub 成功)
    assert c.handle_command("execute", {})["ok"], "FAIL: execute 命令被拒"
    assert wait_cond(ev, lambda e: len(by_type(e, "paused")) >= 2
                     or by_type(e, "run_finished")), "FAIL: execute 后未推进"
    dbg(f"step3: execute 推进 ✓ RSS={rss():.2f}GB events={len(ev)}")
    dump(ev, "execute 后的事件序列")
    ends0 = [e for e in by_type(ev, "subtask_end") if (e["payload"] or {}).get("index") == 0]
    dbg(f"2) execute 后: paused 次数 = {len(by_type(ev, 'paused'))} | run_finished = {len(by_type(ev, 'run_finished'))}")
    if ends0:
        dbg(f"   子任务0 结果: {ends0[-1]['payload']['result'][:30]} | 状态: {ends0[-1]['payload']['status']}")

    # skip 第二个子任务 (transport) -> 计划耗尽 -> 自然结束
    assert c.handle_command("skip", {})["ok"], "FAIL: skip 命令被拒"
    got_fin = wait_cond(ev, lambda e: by_type(e, "run_finished"))
    if not got_fin:
        dump(ev, "skip 后未收到 run_finished, 完整事件序列")
    assert got_fin, "FAIL: 未收到 run_finished"
    dbg(f"step4: run_finished ✓ RSS={rss():.2f}GB events={len(ev)}")
    fin = by_type(ev, "run_finished")[-1]["payload"]
    ends1 = [e for e in by_type(ev, "subtask_end") if (e["payload"] or {}).get("index") == 1]
    dbg(f"3) run_finished: {fin['status']}")
    dbg(f"   子任务1 skipped 标记: {bool(ends1 and ends1[-1]['payload'].get('skipped'))}")
    dbg(f"   summary: {[(s['capability'], s.get('result', '')[:18]) for s in fin['summary']]}")
    assert fin["status"] == "finished", "FAIL: 应自然结束"
    assert ends1 and ends1[-1]["payload"].get("skipped"), "FAIL: skip 标记缺失"
    assert not any(isinstance(e, dict) and e["type"] == "error" for e in ev), "FAIL: 出现错误事件"

    # =============== 第二个 run: stop at pause ===============
    ev.clear()
    dbg("step5: 第二次 submit")
    ok, msg = c.submit_task("把8号滚轮放到另一个传送带")
    assert wait_cond(ev, lambda e: by_type(e, "paused")), "FAIL: 第二次 run 未 paused"
    dbg(f"step6: 第二次 paused ✓ RSS={rss():.2f}GB events={len(ev)}")
    assert c.handle_command("stop", {})["ok"], "FAIL: stop 命令被拒"
    assert wait_cond(ev, lambda e: by_type(e, "run_finished")), "FAIL: 未收到 run_finished"
    dbg(f"step7: run_finished ✓ RSS={rss():.2f}GB events={len(ev)}")
    fin2 = by_type(ev, "run_finished")[-1]["payload"]
    dbg(f"5) run_finished: {fin2['status']}")
    assert fin2["status"] == "stopped", "FAIL: stop 后状态应为 stopped"
    assert c.public_state()["status"] == "idle", "FAIL: 结束后应回到 idle"

    stop_watch[0] = True
    dump(ev, "第二次 run 事件序列")
    dbg("ALL OK")


if __name__ == "__main__":
    main()

