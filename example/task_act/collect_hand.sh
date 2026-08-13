#!/usr/bin/env bash
# ============================================================================
# collect_hand.sh — 批量采集 pick/put/push 数据集 (分开采集, 各自独立数据集)
#
# 三种模式保存到各自的 LeRobot 数据集 (datasets/arm_pick, datasets/arm_put, datasets/arm_push),
# data_idx 各自从 0 开始:
#   pick : idx 0 ~ 4N-1   (SHELF + TABLESIDE 各 N, TABLETOP 2N, 数据集 arm_pick)
#   put  : idx 0 ~ 3N-1   (SHELF 2N + TABLESIDE N, 不采 TABLETOP, 数据集 arm_put)
#   push : idx 0 ~ 3N-1   (collect_slot_push 共 3N, 数据集 arm_push)
#
# 用法:
#   bash collect_hand.sh pick   # 采集 4×N pick 数据
#   bash collect_hand.sh put    # 采集 3×N put 数据 (无 TABLETOP)
#   bash collect_hand.sh push   # 采集 3×N push 数据
#   bash collect_hand.sh all    # 依次采集 pick + put + push (10×N)
#
# 数量说明: pick 覆盖横竖两种盒子姿态 (TABLESIDE 竖 + TABLETOP/SHELF 横)
# → 4N; put 为 SHELF 2N + TABLESIDE N (横着两种场景, 货架加倍) → 3N
#
# 修改 DATA_SIZE 控制每种角色采集数量
# ============================================================================
unset OMP_NUM_THREADS
set -euo pipefail

MODE="${1:-all}"
DATA_SIZE=80                    # 每种角色每个模式采集数量

# 各模式独立数据集, data_idx 各自从 0 开始
PICK_BASE=0
PUT_BASE=0
PUSH_BASE=0

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

collect_pick() {
    echo "============================================"
    echo "  [PICK] 开始采集 4×${DATA_SIZE} 抱取数据 (idx ${PICK_BASE}-$((PICK_BASE + DATA_SIZE * 4 - 1)))"
    echo "============================================"

    echo "▶ [1/3] SHELF pick (data_idx $((PICK_BASE + 0))-$((PICK_BASE + DATA_SIZE - 1)))"
    MUJOCO_GL=egl python "$SCRIPT_DIR/collect_shelf.py" \
        --mode pick --data_set_size "$DATA_SIZE" --data_idx "$PICK_BASE" --use_gs --auto

    echo "▶ [2/3] TABLESIDE pick (data_idx $((PICK_BASE + DATA_SIZE))-$((PICK_BASE + DATA_SIZE * 2 - 1)))"
    MUJOCO_GL=egl python "$SCRIPT_DIR/collect_tableside.py" \
        --mode pick --data_set_size "$DATA_SIZE" --data_idx "$((PICK_BASE + DATA_SIZE))" --use_gs --auto

    echo "▶ [3/3] TABLETOP pick 2×${DATA_SIZE} (data_idx $((PICK_BASE + DATA_SIZE * 2))-$((PICK_BASE + DATA_SIZE * 4 - 1)))"
    MUJOCO_GL=egl python "$SCRIPT_DIR/collect_tabletop.py" \
        --mode pick --data_set_size "$((DATA_SIZE * 2))" --data_idx "$((PICK_BASE + DATA_SIZE * 2))" --use_gs --auto

    echo "✓ [PICK] 采集完成 ($((DATA_SIZE * 4)) episodes)"
}

collect_put() {
    echo "============================================"
    echo "  [PUT] 开始采集 3×${DATA_SIZE} 放下数据 (idx ${PUT_BASE}-$((PUT_BASE + DATA_SIZE * 3 - 1)))  [SHELF 2N + TABLESIDE N, 不采 TABLETOP]"
    echo "============================================"

    echo "▶ [1/2] SHELF put 2×${DATA_SIZE} (data_idx $((PUT_BASE + 0))-$((PUT_BASE + DATA_SIZE * 2 - 1)))"
    MUJOCO_GL=egl python "$SCRIPT_DIR/collect_shelf.py" \
        --mode put --data_set_size "$((DATA_SIZE * 2))" --data_idx "$PUT_BASE" --use_gs --auto

    echo "▶ [2/2] TABLESIDE put (data_idx $((PUT_BASE + DATA_SIZE * 2))-$((PUT_BASE + DATA_SIZE * 3 - 1)))"
    MUJOCO_GL=egl python "$SCRIPT_DIR/collect_tableside.py" \
        --mode put --data_set_size "$DATA_SIZE" --data_idx "$((PUT_BASE + DATA_SIZE * 2))" --use_gs --auto

    echo "✓ [PUT] 采集完成 ($((DATA_SIZE * 3)) episodes)"
}

collect_push() {
    local TOTAL=$((DATA_SIZE * 3))
    echo "============================================"
    echo "  [PUSH] 开始采集 ${TOTAL} 推入数据 (idx ${PUSH_BASE}-$((PUSH_BASE + TOTAL - 1)))"
    echo "  (分 3 段各 ${DATA_SIZE} 条, 避免长时间连续采集)"
    echo "============================================"

    echo "▶ [1/3] collect_slot_push (data_idx ${PUSH_BASE}-$((PUSH_BASE + DATA_SIZE - 1)))"
    MUJOCO_GL=egl python "$SCRIPT_DIR/collect_slot_push.py" \
        --data_set_size "$DATA_SIZE" --data_idx "$PUSH_BASE" --use_gs --auto

    echo "▶ [2/3] collect_slot_push (data_idx $((PUSH_BASE + DATA_SIZE))-$((PUSH_BASE + DATA_SIZE * 2 - 1)))"
    MUJOCO_GL=egl python "$SCRIPT_DIR/collect_slot_push.py" \
        --data_set_size "$DATA_SIZE" --data_idx "$((PUSH_BASE + DATA_SIZE))" --use_gs --auto

    echo "▶ [3/3] collect_slot_push (data_idx $((PUSH_BASE + DATA_SIZE * 2))-$((PUSH_BASE + TOTAL - 1)))"
    MUJOCO_GL=egl python "$SCRIPT_DIR/collect_slot_push.py" \
        --data_set_size "$DATA_SIZE" --data_idx "$((PUSH_BASE + DATA_SIZE * 2))" --use_gs --auto

    echo "✓ [PUSH] 采集完成 (${TOTAL} episodes)"
}

case "$MODE" in
    pick)
        collect_pick
        ;;
    put)
        collect_put
        ;;
    push)
        collect_push
        ;;
    all)
        collect_pick
        collect_put
        collect_push
        ;;
    *)
        echo "用法: bash collect_hand.sh {pick|put|push|all}"
        exit 1
        ;;
esac

echo ""
echo "============================================"
echo "  全部采集完成!"
echo "============================================"
