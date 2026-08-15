#!/usr/bin/env python3
"""client.py — 文旅搬运 ROS2 客户端入口 (薄壳)。

真实逻辑位于 ``robot.py`` (MaterialSortingClient 状态机),
本文件只负责: 日志目录 + rclpy 初始化 + spin + 清理。

YOLO 感知节点 (yolo/box_detect.py) 由本入口自动拉起 (subprocess),
无需 docker_client.sh 单独启动。

日志: 启动时创建 ``{MANIP_LOG_ROOT}/client_<时间戳>`` (缺省 Program/logs),
注入 MANIP_LOG_DIR 环境变量 → setup_log_file (manip.log) / YOLO 子进程
(yolo.log) / 本进程 stderr (info.log) 自动使用; 由 docker_client.sh
挂载 logs 目录后容器内同样生效。

启动方式 (无需任何 PYTHONPATH 配置, 所有依赖已平铺到本目录):
    python3 client.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

# 本目录即项目根: 所有依赖 (mmk2_kdl / arm_kdl / state_sequence.yaml) 已平铺在旁。
_BASE = Path(__file__).resolve().parent
if str(_BASE) not in sys.path:
    sys.path.insert(0, str(_BASE))

import rclpy  # noqa: E402

from core.constants import USE_WEBUI as _USE_WEBUI  # noqa: E402
from robot import MaterialSortingClient  # noqa: E402


def _prepare_log_dir() -> str:
    """创建本次日志目录 (root=MANIP_LOG_ROOT 或缺省 Program/logs),
    清理旧日志, 注入 MANIP_LOG_DIR (子进程/日志文件继承)。"""
    root = os.environ.get("MANIP_LOG_ROOT", str(_BASE.parent / "logs"))
    log_dir = os.path.join(root, f"client_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(log_dir, exist_ok=True)
    os.chmod(log_dir, 0o777)   # 容器内 root 属主 → 宿主可删
    _cleanup_old_logs(root)
    os.environ["MANIP_LOG_DIR"] = log_dir
    return log_dir


def _cleanup_old_logs(root: str, keep: int = 10) -> None:
    """保留最近 keep 个日志目录 (目录名时间戳排序), 其余删除。

    容器内 root 执行无权限问题; 与目录创建同源, 幂等。
    """
    dirs = sorted(
        (d for d in Path(root).glob("client_*") if d.is_dir()),
        key=lambda d: d.name, reverse=True)
    for d in dirs[keep:]:
        shutil.rmtree(d, ignore_errors=True)


def _redirect_stderr(log_dir: str) -> None:
    """进程级 stderr → {log_dir}/info.log (fd 2 重定向)。

    用 os.dup2 而非 sys.stderr: rclpy 的 [INFO] 走 C 层直接写 fd 2,
    换 Python 对象拦不住 (等价 shell 的 ``2> info.log``)。
    """
    fd = os.open(os.path.join(log_dir, "info.log"),
                 os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(fd, 2)
    os.close(fd)


def _redirect_stdout(log_dir: str) -> None:
    """进程级 stdout → {log_dir}/stdout.log (fd 1 重定向, 仅 USE_WEBUI)。

    agent 的 print (规划/执行/中断消息) 走 stdout; webui 模式经日志
    tail 广播到浏览器。终端即无输出 (日志面板替代)。
    """
    fd = os.open(os.path.join(log_dir, "stdout.log"),
                 os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(fd, 1)
    os.close(fd)


def _spawn_yolo(robot) -> subprocess.Popen:
    """子进程启动 YOLO 感知节点 (yolo/box_detect.py), 日志 → yolo.log。

    就绪判定由主循环 robot._check_yolo_ready 完成 (非阻塞)。
    """
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(_BASE), str(_BASE / "yolo"), str(_BASE / "discoverse"),
         env.get("PYTHONPATH", "")])
    env.setdefault("DISCOVERSE_ASSETS_DIR", str(_BASE / "models"))
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")

    yolo_log = open(os.path.join(os.environ["MANIP_LOG_DIR"], "yolo.log"), "w")
    yolo_log.write("# yolo.log (spawned by client.py)\n")
    yolo_log.flush()

    proc = subprocess.Popen(
        [sys.executable, "box_detect.py", "--backend", "yolo"],
        cwd=str(_BASE / "yolo"),
        env=env,
        stdout=yolo_log,
        stderr=subprocess.STDOUT,
    )
    robot.get_logger().info("YOLO node spawned (ready check in main loop)")
    return proc


def main() -> None:
    """入口: 日志目录 → 初始化 → 自启 YOLO → spin → 清理。"""
    log_dir = _prepare_log_dir()
    print(f"Logging to: {log_dir}")
    _redirect_stderr(log_dir)
    if _USE_WEBUI:
        # webui 模式: stdout → stdout.log (webui 日志面板广播, 终端无输出)
        _redirect_stdout(log_dir)
    rclpy.init()
    node = MaterialSortingClient()
    node._yolo_proc = _spawn_yolo(node)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception:
        traceback.print_exc()
    finally:
        # 停发布线程 → 销毁节点/关 rclpy → 终止 YOLO (逐段保护)
        for step in (lambda: node.pub.stop(),
                     node.destroy_node,
                     rclpy.shutdown):
            try:
                step()
            except Exception:
                pass
        yolo_proc = getattr(node, "_yolo_proc", None)
        if yolo_proc is not None and yolo_proc.poll() is None:
            yolo_proc.terminate()
            try:
                yolo_proc.wait(timeout=5.0)
            except KeyboardInterrupt:
                yolo_proc.kill()
            except subprocess.TimeoutExpired:
                yolo_proc.kill()


if __name__ == "__main__":
    main()
