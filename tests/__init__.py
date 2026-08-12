"""tests — 零依赖测试套件 (标准库 unittest, 不 import rclpy)。

运行:
    python -m unittest discover -s tests -v     # 或 make test
    pytest tests -q                             # 未来装 pytest 同样兼容

隔离策略:
    各测试文件按需通过 sys.modules stub 注入 rclpy / ROS 消息类型
    轻量替身 (test_publishers / test_io / test_robot), 其余模块直接测
    真实实现。
"""
from __future__ import annotations

import sys
from pathlib import Path

# 使 baseline 根目录可导入 (各子包: core/control/libs/ros)。
_BASE = Path(__file__).resolve().parent.parent
if str(_BASE) not in sys.path:
    sys.path.insert(0, str(_BASE))

import perception  # noqa: E402,F401

if Path(perception.__file__).resolve().parent != _BASE:
    raise ImportError(
        f"perception 解析到 {perception.__file__}, 应为 {_BASE / 'perception.py'}"
    )
