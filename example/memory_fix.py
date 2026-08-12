#!/usr/bin/env python3
"""
memory_fix.py — Monkey-patch 修复 Lerobot 训练内存泄漏问题。

通过训练启动脚本的 -c wrapper 在 lerobot 加载前注入（无需修改 lerobot 源码）：
1. patch cycle() 生成器 → 每 N 步 gc.collect() + torch.cuda.empty_cache()
   精确对应训练步数，不拦截任何其他 next() 调用
2. patch 视频解码器 → 每 M 次解码触发 gc（避免每次解码都 gc 拖慢训练）

生效方式 (train_package.sh 自动执行):
  python -c "import memory_fix; import runpy; runpy.run_module('lerobot.scripts.train', run_name='__main__', alter_sys=True)" --config_path ...

也持 import hook 作为兜底机制，即使直接 python -m lerobot.scripts.train 也能自动 patch。

环境变量:
  GC_STEP_INTERVAL  训练循环 gc 间隔 (默认 500 步)
  GC_DECODE_INTERVAL 视频解码 gc 间隔 (默认 200 次解码)
"""

import builtins
import gc
import os
from functools import wraps

_GC_STEP_INTERVAL = int(os.environ.get("GC_STEP_INTERVAL", "500"))
_GC_DECODE_INTERVAL = int(os.environ.get("GC_DECODE_INTERVAL", "200"))

# ── 全局状态 ─────────────────────────────────────────────────────────────────

_import_hook_installed = False
_cycle_patched = False
_video_patched = False


# ── Patch 1: cycle() 生成器 (训练循环周期性 GC) ──────────────────────────────

def _apply_cycle_patch():
    """Patch lerobot.datasets.utils.cycle，在每 N 次 yield 后执行 gc。
    
    设计理由：train.py 中 `batch = next(dl_iter)` 每步调用一次 cycle() 的 yield，
    计数器与训练步数精确同步。不碰 builtins.next()，不影响任何其他代码路径。
    """
    global _cycle_patched
    if _cycle_patched:
        return

    try:
        from lerobot.datasets import utils as ds_utils
    except ImportError:
        return

    _original_cycle = ds_utils.cycle
    _counter = [0]  # 用 list 实现闭包可变引用

    def _patched_cycle(iterable):
        gen = _original_cycle(iterable)
        for item in gen:
            yield item
            _counter[0] += 1
            n = _counter[0]
            if n % _GC_STEP_INTERVAL == 0:
                gc.collect()
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                print(f"[memory_fix] train step={n}: gc + cuda cache cleared")

    ds_utils.cycle = _patched_cycle
    _cycle_patched = True
    print(f"[memory_fix] cycle() patch 已安装 (gc 间隔: {_GC_STEP_INTERVAL} 步)")


# ── Patch 2: 视频解码器 (周期性 gc，非每次调用) ─────────────────────────────

def _apply_video_patches():
    """Patch 视频解码函数，每 N 次解码后触发一次 gc.collect()。
    
    设计理由：
    - 不尝试 del 原函数内部的局部变量 (无效)
    - 不在每次解码后 gc.collect() (太慢，尤其是 num_workers=0 主进程解码)
    - 改为计数触发，平衡内存回收与吞吐量
    """
    global _video_patched
    if _video_patched:
        return

    try:
        from lerobot.datasets import video_utils
    except ImportError:
        return

    _decode_counter = [0]

    def _maybe_gc_after_decode():
        _decode_counter[0] += 1
        if _decode_counter[0] % _GC_DECODE_INTERVAL == 0:
            gc.collect()

    # Patch torchvision (pyav) 版本
    _original_tv = video_utils.decode_video_frames_torchvision

    @wraps(_original_tv)
    def _patched_tv(video_path, timestamps, tolerance_s, backend="pyav", **kwargs):
        try:
            return _original_tv(video_path, timestamps, tolerance_s, backend, **kwargs)
        finally:
            _maybe_gc_after_decode()

    video_utils.decode_video_frames_torchvision = _patched_tv

    # Patch torchcodec 版本
    if hasattr(video_utils, "decode_video_frames_torchcodec"):
        _original_tc = video_utils.decode_video_frames_torchcodec

        @wraps(_original_tc)
        def _patched_tc(video_path, timestamps, tolerance_s, device="cpu", **kwargs):
            try:
                return _original_tc(video_path, timestamps, tolerance_s, device, **kwargs)
            finally:
                _maybe_gc_after_decode()

        video_utils.decode_video_frames_torchcodec = _patched_tc

    _video_patched = True
    print(f"[memory_fix] 视频解码器 patch 已安装 (gc 间隔: {_GC_DECODE_INTERVAL} 次解码)")


# ── 延迟安装机制 ─────────────────────────────────────────────────────────────

def _install_import_hook():
    """注册 import hook，当 lerobot 子模块首次 import 时自动打 patch。
    
    只会被安装一次 (guard: _import_hook_installed)。
    使用 builtins.__import__ 而非 __builtins__.__import__，
    避免在不同执行上下文（模块/脚本/-c）中 __builtins__ 类型不一致。
    """
    global _import_hook_installed
    if _import_hook_installed:
        return

    _original_import = builtins.__import__

    def _import_hook(name, *args, **kwargs):
        module = _original_import(name, *args, **kwargs)
        if name == "lerobot.datasets.utils":
            try:
                _apply_cycle_patch()
            except Exception as e:
                print(f"[memory_fix] cycle patch 失败 (不影响模块加载): {e}")
        elif name == "lerobot.datasets.video_utils":
            try:
                _apply_video_patches()
            except Exception as e:
                print(f"[memory_fix] video patch 失败 (不影响模块加载): {e}")
        return module

    builtins.__import__ = _import_hook
    _import_hook_installed = True
    print("[memory_fix] import hook 已注册，等待 lerobot 加载时注入 patch")


# ── 入口 ─────────────────────────────────────────────────────────────────────

# 首次尝试直接 patch (若 lerobot 已在 sys.modules 中)
try:
    _apply_cycle_patch()
    _apply_video_patches()
except Exception:
    pass

# 兜底：若未成功 (lerobot 尚未加载)，注册 import hook
if not _cycle_patched or not _video_patched:
    _install_import_hook()
