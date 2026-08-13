#!/usr/bin/env bash
# ============================================================================
# train_package.sh — 使用 LeRobot 原生训练 ACT 策略
#
# 采集:
#   sudo apt-get install -y libegl1-mesa-dev libgles2-mesa-dev
#   bash collect_package.sh all 
#
# 训练:
#   bash train_package.sh pick                          # 抱取
#   bash train_package.sh put                           # 放下
#   bash train_package.sh push                          # 推入
#   bash train_package.sh pick && bash train_package.sh put && bash train_package.sh push
#   bash train_package.sh pick --steps 1000 --batch_size 2  # 快速测试
#
# 推理:
#   python infer.py --use_gs -d
# ============================================================================
unset OMP_NUM_THREADS
set -euo pipefail

MODE="${1:-pick}"           # pick | put
shift 1 2>/dev/null || true
EXTRA_ARGS="$*"             # 透传额外 lerobot CLI 参数 (e.g. --steps 1000 --batch_size 2)

# ── Conda 环境 ───────────────────────────────────────────────────────────────
CONDA_ENV="discoverse"
if command -v conda &>/dev/null; then
    eval "$(conda shell.bash hook)" 2>/dev/null || true
    conda activate "$CONDA_ENV" 2>/dev/null || {
        echo "⚠  无法激活 conda 环境 '$CONDA_ENV'"
    }
    PYTHON="$(which python3 2>/dev/null || which python 2>/dev/null || echo python3)"
else
    PYTHON="python3"
fi
echo "PYTHON: $PYTHON ($($PYTHON --version 2>&1))"

# ── 项目目录 ─────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"    # DISCOVERSE/

CONFIG_FILE="${SCRIPT_DIR}/act_train.yaml"

if [ "$MODE" = "pick" ]; then
    REPO_ID="arm_pick"
elif [ "$MODE" = "put" ]; then
    REPO_ID="arm_put"
elif [ "$MODE" = "push" ]; then
    REPO_ID="arm_push"
else
    echo "错误: MODE 必须是 'pick'、'put' 或 'push', 当前: '$MODE'"
    exit 1
fi

echo "============================================"
echo "  LeRobot ACT 训练"
echo "  MODE:     $MODE  ($REPO_ID)"
echo "  PROJECT:  $PROJECT_ROOT"
echo "  CONFIG:   $CONFIG_FILE"
echo "============================================"

# ── lerobot: 使用环境安装版本 (0.3.2, conda) ─────────────────────────────
echo "  LEROBOT:  环境安装版本 (conda 0.3.2)"

# ── Backbone 缓存 (resnet18): ──────────────────────────────────────────
export TORCH_HOME="${PROJECT_ROOT}/ckpt/torch_home"
if [ -d "${TORCH_HOME}/hub/checkpoints" ]; then
    echo "  TORCH_HOME: $TORCH_HOME (backbone 缓存就绪)"
else
    echo "⚠  TORCH_HOME: $TORCH_HOME (无缓存, 将尝试联网下载 resnet18)"
fi

# ── 优化 ──────────────────────────────────────────────────────────────
export OMP_NUM_THREADS=4                # num_workers=0 时限制线程数避免争用
export MKL_NUM_THREADS=4                # Intel MKL
export OPENBLAS_NUM_THREADS=4           # OpenBLAS
export NUMEXPR_NUM_THREADS=4            # NumExpr
export TORCH_NUM_THREADS=4              # PyTorch 内部线程
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # 避免 CUDA 内存碎片化
export TORCH_CUDNN_V8_API_ENABLED=1     # cuDNN v8 API
export CUDA_LAUNCH_BLOCKING=0           # 异步 CUDA kernel
export TORCH_BACKEND_CUDNN_BENCHMARK=1  # cuDNN 自动调优
# export HF_HUB_OFFLINE=1               # 离线模式
# export TORCH_DATALOADER_PIN_MEMORY=1  # 锁页内存 

# ── 检查数据目录 ─────────────────────────────────────────────────────────────
DATA_ROOT="${PROJECT_ROOT}/datasets"
if [ ! -d "$DATA_ROOT/$REPO_ID/meta" ]; then
    echo ""
    echo "⚠  警告: 未找到 $REPO_ID 数据集 ($DATA_ROOT/$REPO_ID/meta/)"
    echo ""
fi

# ── 内存修复 patch (monkey-patch 视频解码器泄漏 + 训练循环 GC) ────────
MEMORY_FIX="${SCRIPT_DIR}/../memory_fix.py"

# ── 后台内存监控 (30s 间隔) ────────────────────────────────────────────
MEM_LOG="/tmp/train_mem_${MODE}.log"
> "$MEM_LOG"
(
  while true; do
    echo "$(date +%H:%M:%S) $(free -m | awk '/Mem/{print $3}')MB" >> "$MEM_LOG"
    sleep 30
  done
) &
MEM_PID=$!
trap "kill $MEM_PID 2>/dev/null" EXIT

echo "  MEM_LOG:  $MEM_LOG"

# ── 切换到项目根 (lerobot 的相对路径从此解析) ──────────────────────────────
cd "$PROJECT_ROOT"

# ── 确保输出目录干净 (避免 FileExistsError) ─────────────────────────────────
OUTPUT_DIR="./outputs/act_${MODE}"
if [ -d "$OUTPUT_DIR" ]; then
    echo "  ⟳  清理旧输出目录: $OUTPUT_DIR"
    rm -rf "$OUTPUT_DIR"
fi

# ── 训练 ─────────────────────────────────────────────────────────────────────
echo ""
echo "▶  开始训练..."
echo "  OUTPUT: $OUTPUT_DIR"

$PYTHON -c "
import sys; sys.path.insert(0, '${SCRIPT_DIR}/..')
import memory_fix
import runpy
runpy.run_module('lerobot.scripts.train', run_name='__main__', alter_sys=True)
" \
    --config_path "$CONFIG_FILE" \
    --dataset.repo_id "$REPO_ID" \
    --dataset.root "./datasets/${REPO_ID}" \
    --output_dir "$OUTPUT_DIR" \
    $EXTRA_ARGS

echo ""
echo "✓  训练完成! 模型保存在: $PROJECT_ROOT/$OUTPUT_DIR"
echo ""
echo "⚠  推理脚本读取 ckpt/ 目录, 请拷贝/软链:"
echo "    cp -r $OUTPUT_DIR/checkpoints/last/pretrained_model $PROJECT_ROOT/ckpt/${REPO_ID}/checkpoints/last/"
echo "    (替换前先备份旧权重)"
