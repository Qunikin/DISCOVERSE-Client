"""smolAgent Web UI 启动入口(不修改 smolAgent 目录下任何文件)。

用法(使用与 smolAgent 相同的 lerobot conda 环境):
    conda activate lerobot
    python /home/wjw/桌面/new/webui/run_ui.py \
        [--smolagent /home/wjw/桌面/new/smolAgent] \
        [--host 127.0.0.1] [--port 7860] [--render] [--manual]

- 默认关闭 MuJoCo 窗口渲染(RENDER=0): 网页画面来自抓帧, 不受影响;
  需要窗口动画时加 --render(本机驱动下 GLFW 后台线程渲染可能挂起, 慎用)
- --manual: 默认关闭自动执行模式, 每个子任务需手动点「执行/跳过」
- 局域网访问: 加 --host 0.0.0.0
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="smolAgent Web UI")
    parser.add_argument("--smolagent", type=str, default=None,
                        help="smolAgent 项目目录(默认本目录的兄弟目录 smolAgent)")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--render", action="store_true",
                        help="启用 MuJoCo 窗口实时渲染(默认关闭)。"
                             "注意: 本机驱动下 GLFW 在后台线程渲染可能挂起,"
                             "网页画面来自抓帧, 不受此开关影响。")
    parser.add_argument("--manual", action="store_true",
                        help="默认关闭自动执行(逐步人工确认)")
    args = parser.parse_args()

    # 默认关闭 MuJoCo 窗口渲染: 推理循环里的 env.render() 在 GL 后台线程执行时
    # 会挂住(GLFW/X11 限制), 而网页画面走 grab_image 抓帧, 无需窗口渲染。
    # 需要窗口动画时用 --render 打开(如挂起, 请去掉该参数)。
    os.environ["RENDER"] = "1" if args.render else "0"

    # 保险: 与 policy_runners/patch 一致, 在任何 mujoco 导入前固定 EGL 后端,
    # 规避本机驱动下 glx 创建 GLFW 窗口的段错误 (SIGSEGV)。
    os.environ.setdefault("MUJOCO_GL", "egl")

    here = Path(__file__).resolve().parent
    smolagent = Path(args.smolagent).resolve() if args.smolagent else here.parent / "smolAgent"
    if not smolagent.is_dir():
        print(f"[run_ui] 找不到 smolAgent 目录: {smolagent}", file=sys.stderr)
        sys.exit(1)

    # webui 作为包导入: 把父目录加入 sys.path,再 import webui.controller
    if str(here.parent) not in sys.path:
        sys.path.insert(0, str(here.parent))

    import uvicorn
    from webui.controller import ExecutionController
    from webui.server import create_app

    ctrl = ExecutionController(smolagent)
    ctrl.auto = not args.manual
    app = create_app(ctrl)

    print(f"[run_ui] smolAgent: {smolagent}")
    print(f"[run_ui] 自动执行模式: {'开' if ctrl.auto else '关(手动确认)'}")
    print(f"[run_ui] 浏览器访问: http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
