"""agent — 语言指令控制模块 (core/core.yaml 的 use_agent: true 启用)。

依赖单向: config ← renderer ← llm ← planner ← controller ← robot。

主循环集成 (robot.py._agent_tick):
    controller.interrupt_requested() → seq.abort() + 锁朝向
    controller.task_pending()       → seq.reload() + pub.enable() + 清缓存
    seq.all_done                    → controller.notify_done() 回 IDLE
"""
