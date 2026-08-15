#!/usr/bin/env bash
# ============================================================
# 一键停止 smolAgent 全部系统
# 用法: ./stop_all.sh   (也可带端口: PORT=7860 ./stop_all.sh)
# ============================================================
set -u
PORT="${PORT:-7860}"

pkill -f "run_ui.py" 2>/dev/null && echo "[stop] 已发送停止信号" || echo "[stop] 未发现运行中的服务进程"
sleep 2

# 兜底: 端口仍被占用则强制释放
if ss -tln 2>/dev/null | grep -q ":${PORT} "; then
  echo "[stop] 端口 ${PORT} 仍被占用, 强制释放..."
  fuser -k "${PORT}/tcp" 2>/dev/null || true
  sleep 1
fi

if ss -tln 2>/dev/null | grep -q ":${PORT} "; then
  echo "[stop] 失败: 端口 ${PORT} 仍被占用"
  exit 1
fi
echo "[stop] 已全部停止 ✓"
