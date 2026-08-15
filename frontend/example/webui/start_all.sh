#!/usr/bin/env bash
# ============================================================
# 一键启动 smolAgent 全部系统
# (agent 规划 + MuJoCo 仿真 + 专家策略 + 网页画面/诊断都在一个服务进程内,
#  因此一条命令即可启动整套系统)
#
# 用法:
#   ./start_all.sh                  # 默认 127.0.0.1:7860
#   PORT=8000 ./start_all.sh        # 换端口
#   HOST=0.0.0.0 ./start_all.sh     # 允许局域网访问
#   WEBUI_PREVIEW=0 ./start_all.sh  # 打开页面不弹 MuJoCo 窗口
#   DASHSCOPE_API_KEY=xxx ./start_all.sh  # 覆盖 LLM key(可选)
# ============================================================
set -u
cd "$(dirname "$0")"

PY=/home/wjw/anaconda3/envs/lerobot/bin/python
LOG=/tmp/webui.log
PORT="${PORT:-7860}"
HOST="${HOST:-127.0.0.1}"

if [ ! -x "$PY" ]; then
  echo "[start] 找不到 lerobot 环境 python: $PY"
  exit 1
fi

# 已在运行则直接返回
if ss -tln 2>/dev/null | grep -q ":${PORT} "; then
  if curl -sf "http://127.0.0.1:${PORT}/api/health" >/dev/null 2>&1; then
    echo "[start] 服务已在运行: http://${HOST}:${PORT}"
    exit 0
  fi
  echo "[start] 端口 ${PORT} 被异常占用, 先清理..."
  pkill -f "run_ui.py" 2>/dev/null || true
  sleep 2
fi

nohup "$PY" run_ui.py --port "$PORT" --host "$HOST" "$@" > "$LOG" 2>&1 &
PID=$!
echo "[start] 服务已启动 (PID $PID), 日志: $LOG"

for _ in $(seq 1 30); do
  sleep 1
  if curl -sf "http://127.0.0.1:${PORT}/api/health" >/dev/null 2>&1; then
    echo "[start] 就绪! 浏览器访问: http://${HOST}:${PORT}"
    echo "[start] 提示: 打开页面会弹出 MuJoCo 窗口(空闲预览), 不需要就 WEBUI_PREVIEW=0 重启"
    exit 0
  fi
done

echo "[start] 30 秒未就绪, 查看日志: tail -f $LOG"
exit 1
