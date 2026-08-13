#!/usr/bin/env bash
# ============================================================================
# collect_hand.sh — 批量采集 pick/put/push 数据集 (合并到同一数据集 move_arm)
#
# 所有模式数据均保存到同一 LeRobot 数据集 datasets/move_arm,
# data_idx 全局连续分配, 避免 episode 覆盖:
#   pick : idx 0  ~ 4N-1   (SHELF + TABLESIDE 各 N, TABLETOP 2N)
#   put  : idx 4N ~ 6N-1   (SHELF + TABLESIDE 各 N, 不采 TABLETOP)
#   push : idx 6N ~ 8N-1   (collect_slot_push 共 2N)
#
# 用法:
#   bash collect_hand.sh pick   # 采集 4×N pick 数据
#   bash collect_hand.sh put    # 采集 2×N put 数据 (无 TABLETOP)
#   bash collect_hand.sh push   # 采集 2×N push 数据
#   bash collect_hand.sh all    # 依次采集 pick + put + push (8×N)
#
# 数量说明: pick 覆盖横竖两种盒子姿态 (TABLESIDE 竖 + TABLETOP/SHELF 横)
# → 4N; put 仅两种横着场景 (SHELF + TABLESIDE) → 2N
#
# 修改 DATA_SIZE 控制每种角色采集数量
# ============================================================================
unset OMP_NUM_THREADS
set -euo pipefail

MODE="${1:-all}"
DATA_SIZE=80                    # 每种角色每个模式采集数量

# 各模式全局起始 idx (合并数据集, 全局连续)
PICK_BASE=0
PUT_BASE=$((DATA_SIZE * 4))
PUSH_BASE=$((DATA_SIZE * 6))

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
    echo "  [PUT] 开始采集 2×${DATA_SIZE} 放下数据 (idx ${PUT_BASE}-$((PUT_BASE + DATA_SIZE * 2 - 1)))  [不采 TABLETOP]"
    echo "============================================"

    echo "▶ [1/2] SHELF put (data_idx $((PUT_BASE + 0))-$((PUT_BASE + DATA_SIZE - 1)))"
    MUJOCO_GL=egl python "$SCRIPT_DIR/collect_shelf.py" \
        --mode put --data_set_size "$DATA_SIZE" --data_idx "$PUT_BASE" --use_gs --auto

    echo "▶ [2/2] TABLESIDE put (data_idx $((PUT_BASE + DATA_SIZE))-$((PUT_BASE + DATA_SIZE * 2 - 1)))"
    MUJOCO_GL=egl python "$SCRIPT_DIR/collect_tableside.py" \
        --mode put --data_set_size "$DATA_SIZE" --data_idx "$((PUT_BASE + DATA_SIZE))" --use_gs --auto

    echo "✓ [PUT] 采集完成 ($((DATA_SIZE * 2)) episodes)"
}

collect_push() {
    local TOTAL=$((DATA_SIZE * 2))
    echo "============================================"
    echo "  [PUSH] 开始采集 ${TOTAL} 推入数据 (idx ${PUSH_BASE}-$((PUSH_BASE + TOTAL - 1)))"
    echo "  (分两段各 ${DATA_SIZE} 条, 避免长时间连续采集)"
    echo "============================================"

    echo "▶ [1/2] collect_slot_push (data_idx ${PUSH_BASE}-$((PUSH_BASE + DATA_SIZE - 1)))"
    MUJOCO_GL=egl python "$SCRIPT_DIR/collect_slot_push.py" \
        --data_set_size "$DATA_SIZE" --data_idx "$PUSH_BASE" --use_gs --auto

    echo "▶ [2/2] collect_slot_push (data_idx $((PUSH_BASE + DATA_SIZE))-$((PUSH_BASE + TOTAL - 1)))"
    MUJOCO_GL=egl python "$SCRIPT_DIR/collect_slot_push.py" \
        --data_set_size "$DATA_SIZE" --data_idx "$((PUSH_BASE + DATA_SIZE))" --use_gs --auto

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
        echo "用法: bash collect_package.sh {pick|put|push|all}"
        exit 1
        ;;
esac

echo ""
echo "============================================"
echo "  全部采集完成!"
echo "============================================"
