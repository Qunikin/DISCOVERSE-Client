#!/usr/bin/env python3
"""infer_act.py — 使用训练好的 ACT 策略进行机器人抱取+放下推理.

机器人随机初始化在 3 种 box 位置 (SHELF/TABLESIDE/TABLETOP) 前,
先用 pick 模型抱取, 再用 put 模型放回.

用法:
    python infer_act.py --use_gs                                    # 默认路径
    python infer_act.py --use_gs --episodes 10 -d                   # 10轮 + 可视化
    python infer_act.py --use_gs --pick_ckpt <path> --put_ckpt <path>
"""

import argparse
import os
import time

import mujoco
import numpy as np
import torch

# ── 项目根目录: 权重/检查点路径基准 (client/baseline, 上3级) ──
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# lerobot 使用环境安装版本 (0.3.2)
from lerobot.policies.act.modeling_act import ACTPolicy

from discoverse.robots_env.mmk2_base import MMK2Cfg
from discoverse.task_base import MMK2TaskBase
import discoverse.utils.manipulation_utils as MaNip

# ═══════════════════════════════════════════════════════════════════════════
# 常量
# ═══════════════════════════════════════════════════════════════════════════

CHUNK_SIZE = 25               # 与训练时一致
CAM_IDS = [0, 1, 2]
IMG_W, IMG_H = 640, 480
FPS = 20
PICK_MAX_TIME = 10.0
HOLD_TIME    = 2.0            # pick→put 之间的静止等待
PUT_MAX_TIME = 20.0
MOVE_SPEED = 2.0              # 动作平滑系数 (与采集脚本一致)

# ── 提前终止参数 ──
STABLE_THRESH = 5            # 连续多少步满足条件才触发 early-stop
MIN_PHASE_TIME = 3.6          # 阶段前 N 秒不检查 early-stop, 防初始帧误判
PICK_DELTA_THRESH = 0.12     # pick: arm delta norm < 此值认为双臂收敛
PUT_DELTA_THRESH = 0.12    # put:  arm delta norm < 此值认为双臂收敛

# ═══════════════════════════════════════════════════════════════════════════
# Policy 工具
# ═══════════════════════════════════════════════════════════════════════════

def load_policy(checkpoint_dir: str, device: str = "cuda") -> ACTPolicy:
    """从 lerobot checkpoint 加载 ACT 策略."""
    # 转为绝对路径 (防止相对路径被误认为是 HF repo_id)
    ckpt = os.path.abspath(checkpoint_dir)
    if not os.path.isdir(ckpt):
        alt = os.path.join(_PROJECT_ROOT, checkpoint_dir)
        if os.path.isdir(alt):
            ckpt = alt
        else:
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_dir}")
    # from_pretrained 不支持 map_location kwarg; device 从 config 读取后手动 to()
    policy = ACTPolicy.from_pretrained(ckpt)
    policy.eval()
    policy.to(device)
    return policy


def build_obs_batch(obs: dict, device: str) -> dict[str, torch.Tensor]:
    """DISCOVERSE obs → ACT 模型输入 batch (B=1).

    图像键名必须与 config.json 的 input_features 完全一致,
    即 observation.images.cam_0 / cam_1 / cam_2 (非列表).
    图像仅放缩到 [0,1], normalize_inputs 会根据 dataset_stats 做
    减均值除标准差.
    """
    state = np.concatenate([
        np.array(obs["jq"], dtype=np.float32),
        np.array(obs["base_position"], dtype=np.float32),
        np.array(obs["base_orientation"], dtype=np.float32),
    ])
    batch = {"observation.state": torch.from_numpy(state).unsqueeze(0).to(device)}

    for cam_id in CAM_IDS:
        img = obs["img"][cam_id]                           # (H, W, 3) uint8
        img_t = torch.from_numpy(img).float().div_(255.0).permute(2, 0, 1)  # (3, H, W), [0,1]
        batch[f"observation.images.cam_{cam_id}"] = img_t.unsqueeze(0).to(device)

    return batch


@torch.no_grad()
def predict_chunk(policy: ACTPolicy, obs: dict, device: str = "cuda") -> np.ndarray:
    """推理 → 返回完整 action chunk (chunk_size, 19)."""
    batch = build_obs_batch(obs, device)
    return policy.predict_action_chunk(batch)[0].cpu().numpy().astype(np.float64)


# ═══════════════════════════════════════════════════════════════════════════
# SimNode — 轻量仿真节点, 支持随机位置初始化
# ═══════════════════════════════════════════════════════════════════════════

class SimNode(MMK2TaskBase):
    OBJ_NAMES = ["box_pink", "box_yellow", "box_brown"]

    def __init__(self, cfg):
        super().__init__(cfg)
        self._next_target_role = None   # reset() 内部的 domain_randomization() 将消费此值

    def _set_box_qpos(self, idx, px, py, pz, euler):
        base = self.njq + 7 * idx
        self.mj_data.qpos[base] = px
        self.mj_data.qpos[base + 1] = py
        self.mj_data.qpos[base + 2] = pz
        half = [x / 2 for x in euler]
        c = [np.cos(x) for x in half]
        s = [np.sin(x) for x in half]
        self.mj_data.qpos[base + 3] = c[0]*c[1]*c[2] + s[0]*s[1]*s[2]
        self.mj_data.qpos[base + 4] = s[0]*c[1]*c[2] - c[0]*s[1]*s[2]
        self.mj_data.qpos[base + 5] = c[0]*s[1]*c[2] + s[0]*c[1]*s[2]
        self.mj_data.qpos[base + 6] = c[0]*c[1]*s[2] - s[0]*s[1]*c[2]

    # ── 3 种盒子位置 ──────────────────────────────────────────────────────

    def _init_tableside_box(self, rng):
        wb_x, wb_y = -0.54, 2.30
        wb_hx, wb_hy, wb_hz = 0.092, 0.1205, 0.085
        bx_hx, bx_hy, bx_hz = 0.12, 0.08, 0.095
        table_z = 0.834
        # 左右两侧各 8cm 间隙, 50% 概率
        left_x_min, left_x_max = -1.20, wb_x - wb_hx - bx_hx - 0.08
        right_x_min, right_x_max = wb_x + wb_hx + bx_hx + 0.08, -0.08
        pos_x = rng.uniform(left_x_min, left_x_max) if rng.random() < 0.5 else rng.uniform(right_x_min, right_x_max)
        pos_y = rng.uniform(2.00, 2.20)
        return pos_x, pos_y, table_z, [0.0, 0.0, 0.0], "TABLESIDE"

    def _init_tabletop_box(self, rng):
        wb_x, wb_y = -0.54, 2.30
        wb_hx, wb_hy, wb_hz = 0.092, 0.1205, 0.085
        bx_hx, bx_hy, bx_hz = 0.12, 0.08, 0.095
        wb_top_z = 0.824 + wb_hz
        pos_x = wb_x + rng.uniform(-0.025, 0.025)
        pos_y = wb_y + rng.uniform(-0.025, 0.025)
        return pos_x, pos_y, wb_top_z + bx_hz, [0.0, 0.0, np.pi / 2], "TABLETOP"

    def _init_shelf_box(self, rng):
        shelf_x, shelf_y = -2.67, 0.778
        bx_hx, bx_hy, bx_hz = 0.12, 0.08, 0.095
        board_thk = 0.01
        shelf_board_z = rng.choice([0.732, 1.061])
        pos_x = shelf_x + rng.uniform(-0.12, 0.12)
        pos_y_local = rng.uniform(-0.13, 0.13)
        pos_y = shelf_y + pos_y_local
        return pos_x, pos_y, shelf_board_z + board_thk + bx_hz, [0.0, 0.0, np.pi / 2], "SHELF"

    def domain_randomization(self):
        """随机化盒子位置, 机器人置于目标盒子前.

        由 resetState() 自动调用. 通过 self._next_target_role 控制目标角色
        (在 reset() 前设置即可).
        """
        seed = np.random.randint(0, 2**31 - 1)
        rng = np.random.RandomState(seed)

        positions = [
            self._init_tableside_box(rng),
            self._init_tabletop_box(rng),
            self._init_shelf_box(rng),
        ]
        rng.shuffle(positions)

        self.box_roles = {}
        for i, (px, py, pz, eu, role) in enumerate(positions):
            self.box_roles[role] = self.OBJ_NAMES[i]
            self._set_box_qpos(i, px, py, pz, eu)

        target_role = self._next_target_role or rng.choice(["TABLESIDE", "TABLETOP", "SHELF"])
        self._next_target_role = None   # 消费
        self.target_role = target_role
        self._place_robot_at_target(target_role)

    def _place_robot_at_target(self, target_role: str):
        """将机器人置于指定 role 盒子前."""
        target_name = self.box_roles[target_role]
        chosen_idx = self.OBJ_NAMES.index(target_name)
        base_idx = self.njq + 7 * chosen_idx
        bx = self.mj_data.qpos[base_idx + 0]
        by = self.mj_data.qpos[base_idx + 1]
        bz = self.mj_data.qpos[base_idx + 2]

        if target_role == "SHELF":
            # 货架柜体中心 x=-2.67, 机器人 x 相对柜体固定 0.8m, y 跟随盒子
            rx = -2.67 + 0.8
            ry = by
            yaw = np.pi
        elif target_role == "TABLESIDE":
            rx = bx
            ry = 1.915 - 0.5
            yaw = np.pi / 2
        else:  # TABLETOP
            rx = max(bx, -0.50)
            ry = by - 0.685
            yaw = np.pi / 2

        self.mj_data.qpos[0] = rx
        self.mj_data.qpos[1] = ry
        self.mj_data.qpos[2] = 0.0
        half_yaw = yaw * 0.5
        self.mj_data.qpos[3] = np.cos(half_yaw)
        self.mj_data.qpos[4] = 0.0
        self.mj_data.qpos[5] = 0.0
        self.mj_data.qpos[6] = np.sin(half_yaw)
        self.target_box = target_name

        # ── slide + head ──
        self.mj_data.qpos[9] = 0.12
        self.mj_data.qpos[10] = 0.0
        mujoco.mj_forward(self.mj_model, self.mj_data)

        target_arm_z = bz - 0.12   # 夹爪目标高度比盒子低 0.12 (与数据采集对齐)
        cur_arm_z = float(self.sensor_lftarm_ep[2])
        cur_slide = 0.12
        delta_z = target_arm_z - cur_arm_z
        target_slide = cur_slide - delta_z
        slide_range = self.mj_model.joint("slide_joint").range
        slide_qpos = float(np.clip(target_slide, slide_range[0], slide_range[1]))

        delta_height = cur_slide - target_slide
        head_pitch = -0.4 + 0.15 * float(np.clip(delta_height / 0.5, -1.0, 1.0))
        head_pitch = float(np.clip(head_pitch, -1.18, 0.16))

        self.mj_data.qpos[9] = slide_qpos
        self.mj_data.qpos[11] = head_pitch

        self.target_control[2] = slide_qpos
        self.target_control[3] = 0.0
        self.target_control[4] = head_pitch
        self.init_joint_ctrl[2] = slide_qpos
        self.init_joint_ctrl[3] = 0.0
        self.init_joint_ctrl[4] = head_pitch

        self.init_joint_pose[0] = rx
        self.init_joint_pose[1] = ry
        self.init_joint_pose[2] = 0.0
        self.init_joint_pose[3] = np.cos(half_yaw)
        self.init_joint_pose[4] = 0.0
        self.init_joint_pose[5] = 0.0
        self.init_joint_pose[6] = np.sin(half_yaw)
        self.init_joint_pose[9] = slide_qpos
        self.init_joint_pose[10] = 0.0
        self.init_joint_pose[11] = head_pitch

    def check_success(self):
        return True


# ═══════════════════════════════════════════════════════════════════════════
# 配置
# ═══════════════════════════════════════════════════════════════════════════

def build_cfg(debug: bool = False, use_gs: bool = True):
    cfg = MMK2Cfg()
    cfg.use_gaussian_renderer = use_gs
    cfg.mjcf_file_path = "mjcf/task_scene/material_task.xml"
    cfg.sync = debug                   # headless 时不卡实时, 充分利用 GPU
    cfg.headless = not debug
    cfg.render_set = {"fps": FPS, "width": IMG_W, "height": IMG_H}
    cfg.obs_rgb_cam_id = CAM_IDS
    cfg.save_mjb_and_task_config = False

    cfg.gs_model_dict = dict(MMK2Cfg.gs_model_dict)
    cfg.gs_model_dict["background"] = "material/material_background_fit.ply"
    cfg.gs_model_dict["box_pink"] = "material/pink_box_fit.ply"
    cfg.gs_model_dict["box_yellow"] = "material/yellow_box_fit.ply"
    cfg.gs_model_dict["box_brown"] = "material/brown_box_fit.ply"
    cfg.gs_model_dict["prop_material_box"] = "material/material_box_fit.ply"
    cfg.gs_model_dict["prop_packaging_box"] = "material/packaging_box_fit.ply"
    cfg.init_state["base_position"]    = [-0.70, 0.55, 0.0]
    cfg.init_state["base_orientation"] = [0.707, 0.0, 0.0, 0.707]
    cfg.init_state["lft_arm_qpos"]     = [0.0, -0.166, 0.032, 0.0, 1.571, 2.223]
    cfg.init_state["rgt_arm_qpos"]     = [0.0, -0.166, 0.032, 0.0, -1.571, -2.223]
    return cfg


# ═══════════════════════════════════════════════════════════════════════════
# 主推理循环
# ═══════════════════════════════════════════════════════════════════════════

def run_phase(sim: SimNode, obs: dict, policy: ACTPolicy, max_time: float,
              device: str = "cuda", label: str = "",
              early_stop_fn=None) -> tuple[bool, dict, dict]:
    """运行 pick 或 put 阶段. 返回 (是否正常完成, 最新 obs, 诊断信息).

    使用滑动窗口: chunk 耗尽时重新推理, 中间帧复用后续预测.
    每帧更新 target_control + joint_move_ratio, 与数据采集保持一致,
    确保 step_action 内的 _smooth_joints 能正确平滑插值.

    注意: 滑台 (idx 2) 和头部 (idx 3,4) 在训练数据中从不改变,
    ACT 策略可能输出有偏差的值导致滑台漂移, 因此推理时冻结这 3 维.

    early_stop_fn(obs, diag, meta) → bool | None:
        返回 True  → 累计稳定性计数, 达到阈值后提前成功退出
        返回 False → 条件不满足, 重置计数器
        返回 None  → 不检查, 继续运行

    返回值: (completed, obs, diag)
        completed=True  early-stop 触发
        completed=False 超时或预测失败
    """
    start_t = sim.mj_data.time
    action = sim.target_control.copy().astype(np.float64)
    chunk = np.zeros((CHUNK_SIZE, 19), dtype=np.float64)
    chunk_idx = CHUNK_SIZE

    # ── 记录初始滑台/头部位置, 推理期间保持不变 ──
    frozen_slide_head = sim.target_control[2:5].copy()

    diag = {
        "predict_errors": 0,
        "early_stop": False,
        "timed_out": False,
        # ── 动作收敛统计 ──
        "arm_delta_norm_min": 99.0,
        "arm_delta_norm_max": -99.0,
    }

    # ── 提前终止元信息 (传给 early_stop_fn) ──
    meta: dict = {"arm_delta_norm": 0.0, "stable_cnt": 0}

    while True:
        # ── 每 100 步打印一次进度 ──
        elapsed = sim.mj_data.time - start_t
        step_cnt = int(elapsed / sim.delta_t)
        if step_cnt > 0 and step_cnt % 100 == 0:
            print(f"    [{label}] t={elapsed:.1f}s  "
                  f"δ_arm={meta['arm_delta_norm']:.4f}  "
                  f"stable={meta['stable_cnt']}/{STABLE_THRESH}", flush=True)

        if sim.reset_sig:
            sim.reset_sig = False
            action[:] = sim.target_control[:]
            frozen_slide_head = sim.target_control[2:5].copy()
            chunk_idx = CHUNK_SIZE
            meta["stable_cnt"] = 0

        # ── chunk 耗尽时重新推理 ──
        if chunk_idx >= CHUNK_SIZE:
            try:
                chunk = predict_chunk(policy, obs, device)
                chunk_idx = 0

                # ── 计算 arm delta norm: 策略输出 vs 当前 target_control ──
                # 只取双臂关节 (不含夹爪 idx 11,18): 左臂 5-10, 右臂 12-17
                arm_indices = list(range(5, 11)) + list(range(12, 18))
                arm_delta = np.abs(chunk[0, arm_indices] - sim.target_control[arm_indices])
                meta["arm_delta_norm"] = float(np.mean(arm_delta))
                diag["arm_delta_norm_min"] = min(diag["arm_delta_norm_min"], meta["arm_delta_norm"])
                diag["arm_delta_norm_max"] = max(diag["arm_delta_norm_max"], meta["arm_delta_norm"])
            except Exception as e:
                diag["predict_errors"] += 1
                if diag["predict_errors"] <= 3:
                    print(f"    [{label}] ⚠ predict error: {e}", flush=True)
                chunk_idx = CHUNK_SIZE  # 保持耗尽状态, 下帧重试
                if diag["predict_errors"] > 50:
                    print(f"    [{label}] ✗ 连续预测失败, 退出", flush=True)
                    return False, obs, diag
                time.sleep(0.01)
                continue

        # ── 将策略输出写入 target_control (不含 slide/head) ──
        sim.target_control[:] = chunk[min(chunk_idx, CHUNK_SIZE - 1)]
        # 冻结滑台和头部: 始终使用初始化时的正确值
        sim.target_control[2:5] = frozen_slide_head
        # 计算 joint_move_ratio
        dif = np.abs(action - sim.target_control)
        sim.joint_move_ratio = dif / (np.max(dif) + 1e-6)
        chunk_idx += 1

        # ── step_action 平滑 + 步进仿真 ──
        action = MaNip.step_action(action, sim, obs, MOVE_SPEED)
        obs, _, _, _, _ = sim.step(action)

        # ── 提前终止检查 (前 MIN_PHASE_TIME 秒跳过, 防初始帧误判收敛) ──
        if early_stop_fn is not None and elapsed > MIN_PHASE_TIME:
            result = early_stop_fn(obs, diag, meta)
            if result is True:
                meta["stable_cnt"] += 1
                if meta["stable_cnt"] >= STABLE_THRESH:
                    diag["early_stop"] = True
                    return True, obs, diag
            elif result is False:
                meta["stable_cnt"] = 0
            # result is None → 不检查, 继续运行

        # ── 超时检查 ──
        if sim.mj_data.time - start_t > max_time:
            diag["timed_out"] = True
            return False, obs, diag

    return False, obs, diag


# ═══════════════════════════════════════════════════════════════════════════
# 提前终止条件 — 基于双臂关节收敛
# ═══════════════════════════════════════════════════════════════════════════

def pick_early_stop(obs: dict, diag: dict, meta: dict) -> bool | None:
    """Pick 提前终止: 双臂关节收敛 → 轨迹完成, 可以过渡到 hold/put."""
    if meta.get("arm_delta_norm", 99.0) < PICK_DELTA_THRESH:
        return True
    return False


def put_early_stop(obs: dict, diag: dict, meta: dict) -> bool | None:
    """Put 提前终止: 双臂收敛."""
    if meta.get("arm_delta_norm", 99.0) < PUT_DELTA_THRESH:
        return True
    return False


# ═══════════════════════════════════════════════════════════════════════════
# 静止等待 (pick → put 过渡)
# ═══════════════════════════════════════════════════════════════════════════

def run_hold(sim: SimNode, obs: dict, hold_time: float) -> dict:
    """在 pick 和 put 之间保持机器人静止, 让状态稳定.

    冻结滑台+头部, 其他关节保持当前位置不动.
    """
    start_t = sim.mj_data.time
    action = np.zeros_like(sim.target_control).astype(np.float64)
    action[:] = sim.target_control[:]
    frozen_slide_head = sim.target_control[2:5].copy()

    print(f"    [HOLD] 开始 {hold_time}s 静止等待...", flush=True)
    while True:
        if sim.mj_data.time - start_t > hold_time:
            break

        sim.target_control[:] = action[:]
        sim.target_control[2:5] = frozen_slide_head
        dif = np.abs(action - sim.target_control)
        sim.joint_move_ratio = dif / (np.max(dif) + 1e-6)
        action = MaNip.step_action(action, sim, obs, MOVE_SPEED)
        obs, _, _, _, _ = sim.step(action)

    print(f"    [HOLD] 完成 (t={sim.mj_data.time:.2f}s)", flush=True)
    return obs


def main():
    parser = argparse.ArgumentParser(description="ACT inference for MMK2 pick+put")
    parser.add_argument("--pick_ckpt", type=str,
                        default=os.path.join(_PROJECT_ROOT,
                            "ckpt/act_pick/checkpoints/last/pretrained_model"),
                        help="Path to pick model checkpoint directory")
    parser.add_argument("--put_ckpt", type=str,
                        default=os.path.join(_PROJECT_ROOT,
                            "ckpt/act_put/checkpoints/last/pretrained_model"),
                        help="Path to put model checkpoint directory")
    parser.add_argument("--episodes", "-n", type=int, default=5,
                        help="Number of episodes to run")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to run inference on (cuda/cpu)")
    parser.add_argument("--debug", "-d", action="store_true",
                        help="Enable debug mode (show MuJoCo viewer)")
    parser.add_argument('--use_gs', action='store_true',
                        help="Enable 3DGS rendering (default off, same as data collection)")
    args = parser.parse_args()
    use_gs = args.use_gs

    if args.debug:
        MaNip.set_debug(True)

    # ── 加载模型 ──
    print("[ACT] 加载 pick 模型...")
    pick_policy = load_policy(args.pick_ckpt, args.device)
    print("[ACT] 加载 put 模型...")
    put_policy = load_policy(args.put_ckpt, args.device)

    # ── 初始化仿真 ──
    cfg = build_cfg(debug=args.debug, use_gs=use_gs)
    sim = SimNode(cfg)

    roles = ["SHELF", "TABLESIDE", "TABLETOP"]
    success = 0

    for ep in range(args.episodes):
        # 随机选一个目标角色 — 通过 _next_target_role 传递给 reset() 内部的 domain_randomization()
        chosen = roles[ep % len(roles)]
        sim._next_target_role = chosen
        obs = sim.reset()
        # resetState() 会把 hold_base_position 置为 False, 因此需要在 reset 后重新设置
        # 对所有角色启用底盘保持 (训练数据采集中底盘位置不会大范围漂移)
        sim.hold_base_position = True
        sim.base_hold_target[:] = sim.sensor_base_position[:2]

        # ── episode 信息 ──
        box_idx = sim.njq + 7 * sim.OBJ_NAMES.index(sim.target_box)
        bx = sim.mj_data.qpos[box_idx]
        by = sim.mj_data.qpos[box_idx + 1]
        bz = sim.mj_data.qpos[box_idx + 2]
        print(f"\n{'='*60}")
        print(f"  Episode {ep+1}/{args.episodes}  role={chosen}  box={sim.target_box}")
        print(f"  box=({bx:.2f},{by:.2f},{bz:.3f})  "
              f"robot=({sim.sensor_base_position[0]:.2f},{sim.sensor_base_position[1]:.2f})")
        print(f"  slide={obs['jq'][2]:.3f}  head=({obs['jq'][3]:.3f},{obs['jq'][4]:.3f})")
        print(f"{'='*50}")

        pick_policy.reset()

        # ── Phase 1: PICK ──
        print(f"  ▶ PICK ...", flush=True)
        pick_ok, obs, pick_diag = run_phase(sim, obs, pick_policy, PICK_MAX_TIME,
                                             args.device, label="PICK",
                                             early_stop_fn=pick_early_stop)
        if pick_diag.get("early_stop"):
            pick_status = "early-stop ✓"
        elif pick_diag.get("timed_out"):
            pick_status = "timeout"
        else:
            pick_status = "predict-error ✗"
        print(f"  PICK {pick_status} (t={sim.mj_data.time:.2f}s)"
              f"  δ_arm=[{pick_diag['arm_delta_norm_min']:.4f}→{pick_diag['arm_delta_norm_max']:.4f}]")

        # timeout → 跳过本轮, 下一 episode
        if pick_diag.get("timed_out"):
            print(f"  ✗ PICK 超时 ({PICK_MAX_TIME}s), δ_arm min={pick_diag['arm_delta_norm_min']:.4f}, 跳过", flush=True)
            continue
        if not pick_ok:
            print(f"  ✗ PICK 预测错误过多, 跳过", flush=True)
            continue

        # ── Phase 2: HOLD (静止等待) ──
        print(f"  ⏸ HOLD ...", flush=True)
        obs = run_hold(sim, obs, HOLD_TIME)

        # ── Phase 3: PUT ──
        put_policy.reset()
        print(f"  ▶ PUT  ...", flush=True)
        put_ok, obs, put_diag = run_phase(sim, obs, put_policy, PUT_MAX_TIME,
                                           args.device, label="PUT ",
                                           early_stop_fn=put_early_stop)
        if put_diag.get("early_stop"):
            put_status = "early-stop ✓"
        elif put_diag.get("timed_out"):
            put_status = "timeout"
        else:
            put_status = "predict-error ✗"
        print(f"  PUT  {put_status} (t={sim.mj_data.time:.2f}s)"
              f"  δ_arm=[{put_diag['arm_delta_norm_min']:.4f}→{put_diag['arm_delta_norm_max']:.4f}]")

        if put_diag.get("timed_out"):
            print(f"  ✗ PUT  超时 ({PUT_MAX_TIME}s), 跳过", flush=True)
            continue
        if not put_ok:
            print(f"  ✗ PUT  预测错误过多, 跳过", flush=True)
            continue

        # ── 综合判断 ──
        if pick_diag.get("early_stop") and put_diag.get("early_stop"):
            success += 1
            print(f"  ✓ Episode {ep+1} 成功! (pick + put 均收敛)", flush=True)
        elif pick_diag.get("early_stop"):
            print(f"  △ Episode {ep+1} 部分成功 (pick收敛, put未确认)", flush=True)
            success += 0.5
        else:
            print(f"  △ Episode {ep+1} pick 未进入 early-stop", flush=True)

    print(f"\n{'='*50}")
    print(f"  Done: {success}/{args.episodes} episodes 成功")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
