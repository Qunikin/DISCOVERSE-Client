#!/usr/bin/env python3
"""smolvla_infer.py — SmolVLA 策略推理 (Pick-then-Put 连续流程)

每 episode 自动随机化三盒子 + 随机选一个为 target → pick 抱起 → put 放回原位.
SmolVLA 是单模型: pick/put 通过不同语言指令 + policy.reset() 切换.

用法:
    python smolvla_infer.py             # 简略日志
    python smolvla_infer.py -d          # 详细日志 (每 50 步)
    python smolvla_infer.py --use_gs    # 高斯渲染
"""

import os
import signal
import time

import numpy as np
import torch
import mujoco

# ── 项目根目录: 权重/检查点路径基准 (client/baseline, 上3级) ──
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# lerobot 使用环境安装版本 (0.3.2)
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from discoverse.robots_env.mmk2_base import MMK2Cfg
from discoverse.task_base import MMK2TaskBase
import discoverse.utils.manipulation_utils as MaNip

# ── 权重路径 (client 侧) ───────────────────────────────────────────────────
CHECKPOINT = os.path.join(_PROJECT_ROOT,
    "ckpt/smolvla_arm/checkpoints/last/pretrained_model")
VLM_PATH = os.path.join(_PROJECT_ROOT,
    "ckpt/SmolVLM2-500M-Video-Instruct")

# ── 推理参数 ─────────────────────────────────────────────────────────────────
MAX_STEPS_PICK = 600            # pick 阶段超时步数
MAX_STEPS_PUT  = 800            # put 阶段超时步数
MOVE_SPEED = 1.6                # 关节插值速度
HOLD_TIME = 2.0                 # pick→put 之间静止等待秒数
CAM_IDS = [0, 1, 2]             # 推理使用的相机 ID
INFER_EVERY_N = 10              # SmolVLA 推理频率: 每 N 帧推理一次 (n_action_steps override)

# ── 几何常量 ─────────────────────────────────────────────────────────────────
MATERIAL_RANDOMIZE = 1
MATERIAL_SEED = None
TABLE_Z = 0.834
WB_X, WB_Y = -0.54, 2.30
WB_HX, WB_HY = 0.092, 0.1205
TABLESIDE_SOUTH_Y = 1.915        # 桌面南边缘前 0.5m
TABLESIDE_PUT_Y = 2.1795         # put 目标: 桌面南边缘 y

# ── 成功判定阈值 ─────────────────────────────────────────────────────────────
PICK_LIFT_THRESHOLD = 0.04     # pick: 盒子抬离初始表面高度 (m)
PICK_CARRY_DIST = 0.14         # pick: 盒子水平位移 ≥ 0.14m 视为抱回
PUT_PLACE_RADIUS = 0.28        # put: 盒子到目标点最大水平距离
PUT_SHELF_Z_TOL = 0.16         # put: 货架放置 z 容差
PUT_HOME_EE_TOL = 0.10         # put: 双臂末端回到 home EE 容忍距离 (m)

# ── 任务指令映射 (与各采集脚本 TASK_INSTRUCTION 完全一致) ──────────────────
# TABLESIDE / SHELF → "box in front"
# TABLETOP          → "vertical box in front"
_PICK_TASKS = {
    "TABLESIDE": "Pick up the box in front",
    "TABLETOP":  "Pick up the vertical box in front",
    "SHELF":     "Pick up the box in front",
}
_PUT_TASKS = {
    "TABLESIDE": "Put down the box in hand",
    "TABLETOP":  "Put down the vertical box in hand",
    "SHELF":     "Put down the box in hand",
}

# ── 全局退出标志 (Ctrl+C) ────────────────────────────────────────────────────
_RUNNING = True


def _sigint_handler(sig, frame):
    global _RUNNING
    _RUNNING = False
    print("\n[Exit] Ctrl+C 收到, 等待当前 episode 结束...", flush=True)


signal.signal(signal.SIGINT, _sigint_handler)


# ═══════════════════════════════════════════════════════════════════════════════
# ── SimNode (来源: act_infer.py, 增加 _get_{pick,put}_task) ───────────────────
# ═══════════════════════════════════════════════════════════════════════════════

class SimNode(MMK2TaskBase):
    """自动随机化三盒子 → 随机选 target → 机器人放置在 target 前方。"""

    OBJ_NAMES = ["box_pink", "box_yellow", "box_brown"]

    def __init__(self, cfg):
        super().__init__(cfg)
        self._episode_cnt = 0
        self._home_lft_ee = None
        self._home_rgt_ee = None
        self.target_box = None
        self.target_role = None
        self._init_box_pos = None
        self._target_position = None

    # ── SmolVLA: 根据 target_role 获取任务指令 ──────────────────────────

    def get_pick_task(self):
        """返回 pick 阶段的语言指令 (在 domain_randomization 之后调用)。"""
        return _PICK_TASKS.get(self.target_role, "Pick up the box in front")

    def get_put_task(self):
        """返回 put 阶段的语言指令 (在 domain_randomization 之后调用)。"""
        return _PUT_TASKS.get(self.target_role, "Put down the box in hand")

    # ── 盒子初始化 ──────────────────────────────────────────────────────────

    def _set_box_qpos(self, idx, px, py, pz, euler):
        base = self.njq + 7 * idx
        self.mj_data.qpos[base + 0] = px
        self.mj_data.qpos[base + 1] = py
        self.mj_data.qpos[base + 2] = pz
        half = [euler[0] / 2, euler[1] / 2, euler[2] / 2]
        c = [np.cos(half[0]), np.cos(half[1]), np.cos(half[2])]
        s = [np.sin(half[0]), np.sin(half[1]), np.sin(half[2])]
        self.mj_data.qpos[base + 3] = c[0] * c[1] * c[2] + s[0] * s[1] * s[2]
        self.mj_data.qpos[base + 4] = s[0] * c[1] * c[2] - c[0] * s[1] * s[2]
        self.mj_data.qpos[base + 5] = c[0] * s[1] * c[2] + s[0] * c[1] * s[2]
        self.mj_data.qpos[base + 6] = c[0] * c[1] * s[2] - s[0] * s[1] * c[2]

    def _init_tableside_box(self, rng):
        bx_hx = 0.12
        left_x_min, left_x_max = -1.20, WB_X - WB_HX - bx_hx - 0.05
        right_x_min, right_x_max = WB_X + WB_HX + bx_hx + 0.03, -0.10
        pos_x = rng.uniform(left_x_min, left_x_max) if rng.random() < 0.5 else rng.uniform(right_x_min, right_x_max)
        pos_y = rng.uniform(2.00, 2.20)
        return pos_x, pos_y, TABLE_Z, [0.0, 0.0, 0.0], "TABLESIDE"

    def _init_tabletop_box(self, rng):
        wb_hz = 0.085
        bx_hz = 0.095
        wb_top_z = 0.824 + wb_hz
        pos_x = WB_X + rng.uniform(-0.025, 0.025)
        pos_y = WB_Y + rng.uniform(-0.025, 0.025)
        return pos_x, pos_y, wb_top_z + bx_hz, [0.0, 0.0, np.pi / 2], "TABLETOP"

    def _init_shelf_box(self, rng):
        shelf_x, shelf_y = -2.67, 0.778
        bx_hz = 0.095
        board_thk = 0.01
        shelf_board_z = rng.choice([0.732, 1.061])
        pos_x = shelf_x + rng.uniform(-0.02, 0.12)
        pos_y = shelf_y + rng.uniform(-0.13, 0.13)
        return pos_x, pos_y, shelf_board_z + board_thk + bx_hz, [0.0, 0.0, np.pi / 2], "SHELF"

    # ── 域随机化 ────────────────────────────────────────────────────────────

    def domain_randomization(self):
        if MATERIAL_SEED is None:
            seed = np.random.randint(0, 2 ** 31 - 1)
        else:
            seed = MATERIAL_SEED + self._episode_cnt
        rng = np.random.RandomState(seed)
        self._episode_cnt += 1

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

        self._randomize_robot_base()

    # ── 机器人放置 (自动随机选 target) ──────────────────────────────────────

    def _randomize_robot_base(self):
        # 随机选一个盒子作为 target, 反查其 role
        target_name = self.OBJ_NAMES[np.random.randint(0, len(self.OBJ_NAMES))]
        role = None
        for r, name in self.box_roles.items():
            if name == target_name:
                role = r
                break

        chosen_idx = self.OBJ_NAMES.index(target_name)
        base_idx = self.njq + 7 * chosen_idx
        box_x = self.mj_data.qpos[base_idx + 0]
        box_y = self.mj_data.qpos[base_idx + 1]
        box_z = self.mj_data.qpos[base_idx + 2]

        if role == "SHELF":
            self._place_robot_shelf(box_x, box_y, box_z, target_name)
        elif role == "TABLESIDE":
            self._place_robot_tableside(box_x, box_y, box_z, target_name)
        elif role == "TABLETOP":
            self._place_robot_tabletop(box_x, box_y, box_z, target_name)

        self.target_box = target_name
        self.target_role = role
        self._init_box_pos = np.array([box_x, box_y, box_z])

    # ── 底盘 + 滑台/头部 ────────────────────────────────────────────────────

    def _set_robot_qpos(self, robot_x, robot_y, yaw):
        self.mj_data.qpos[0] = robot_x
        self.mj_data.qpos[1] = robot_y
        self.mj_data.qpos[2] = 0.0
        half_yaw = yaw * 0.5
        self.mj_data.qpos[3] = np.cos(half_yaw)
        self.mj_data.qpos[4] = 0.0
        self.mj_data.qpos[5] = 0.0
        self.mj_data.qpos[6] = np.sin(half_yaw)

    def _adjust_slide_and_head(self, box_z, arm_z_offset=0.04):
        """调整滑台和头部高度以对准盒子。

        arm_z_offset: 机械臂末端目标 z = box_z + offset.
        采集脚本: shelf/tableside +0.04, tabletop +0.02.
        """
        head_yaw = 0.0
        self.mj_data.qpos[9] = 0.12
        self.mj_data.qpos[10] = head_yaw
        self.mj_data.qpos[11] = -0.4
        mujoco.mj_forward(self.mj_model, self.mj_data)

        target_arm_z = box_z + arm_z_offset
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
        mujoco.mj_forward(self.mj_model, self.mj_data)

        self.target_control[2] = slide_qpos
        self.target_control[3] = head_yaw
        self.target_control[4] = head_pitch

    def _finalize_robot_state(self, robot_x, robot_y, yaw):
        half_yaw = yaw * 0.5
        for i, v in enumerate([robot_x, robot_y, 0.0, np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)]):
            self.init_joint_pose[i] = v
        self.init_joint_pose[9] = float(self.mj_data.qpos[9])
        self.init_joint_pose[10] = float(self.mj_data.qpos[10])
        self.init_joint_pose[11] = float(self.mj_data.qpos[11])
        self.init_joint_ctrl[2] = self.target_control[2]
        self.init_joint_ctrl[3] = self.target_control[3]
        self.init_joint_ctrl[4] = self.target_control[4]

    # ── 三种机器人放置策略 ──────────────────────────────────────────────────

    def _place_robot_shelf(self, box_x, box_y, box_z, target_name):
        SHELF_CENTER_X = -2.67
        BOARD_THK = 0.01
        SHELF_BOARD_ZS = [0.403, 0.732, 1.061]
        CANONICAL_LAYER_ZS = [bz + BOARD_THK + 0.095 for bz in SHELF_BOARD_ZS]

        robot_x = SHELF_CENTER_X + 0.8
        robot_y = box_y
        yaw = np.pi

        self._set_robot_qpos(robot_x, robot_y, yaw)
        self._adjust_slide_and_head(box_z)  # shelf: arm_z_offset=0.04 (default)
        self._finalize_robot_state(robot_x, robot_y, yaw)

        closest_idx = int(np.argmin([abs(box_z - z) for z in CANONICAL_LAYER_ZS]))
        self._target_position = np.array([-2.64, box_y, CANONICAL_LAYER_ZS[closest_idx]])

    def _place_robot_tableside(self, box_x, box_y, box_z, target_name):
        robot_x = box_x
        robot_y = TABLESIDE_SOUTH_Y - 0.5
        yaw = np.pi / 2

        self._set_robot_qpos(robot_x, robot_y, yaw)
        self._adjust_slide_and_head(box_z)  # tableside: arm_z_offset=0.04 (default)
        self._finalize_robot_state(robot_x, robot_y, yaw)

        self._target_position = np.array([box_x, TABLESIDE_PUT_Y, TABLE_Z])

    def _place_robot_tabletop(self, box_x, box_y, box_z, target_name):
        typical_dy = 0.685
        robot_x = max(box_x, -0.50)
        robot_y = box_y - typical_dy
        yaw = np.pi / 2

        self._set_robot_qpos(robot_x, robot_y, yaw)
        self._adjust_slide_and_head(box_z, arm_z_offset=0.02)
        self._finalize_robot_state(robot_x, robot_y, yaw)

        self._target_position = np.array([box_x, box_y, box_z])

    # ── 成功判定 ────────────────────────────────────────────────────────────

    def check_success(self):
        return True


# ═══════════════════════════════════════════════════════════════════════════════
# ── 模型加载 ─────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def load_policy(checkpoint_dir, device="cuda"):
    """从 LeRobot 检查点目录加载 SmolVLA 策略。
    所有配置参数 (chunk_size、n_action_steps 等) 自动从 config.json 读取。

    返回 (policy, device)。
    """
    ckpt = os.path.abspath(checkpoint_dir)
    if not os.path.isdir(ckpt):
        raise FileNotFoundError(f"检查点目录不存在: {checkpoint_dir}")

    print(f"  [Load] SmolVLA from {ckpt} ...", flush=True)
    t0 = time.perf_counter()
    # config.json 的 vlm_model_name 是训练宿主路径 → 用本地 VLM 覆盖
    from lerobot.configs.policies import PreTrainedConfig
    config = PreTrainedConfig.from_pretrained(ckpt)
    config.vlm_model_name = VLM_PATH
    policy = SmolVLAPolicy.from_pretrained(ckpt, config=config)
    policy.eval()
    policy.to(device)
    dt = time.perf_counter() - t0
    chunk_size = policy.config.chunk_size
    n_action_steps = policy.config.n_action_steps
    print(f"  [Load] 完成 ({dt:.1f}s)  chunk_size={chunk_size}  n_action_steps={n_action_steps}", flush=True)
    return policy


# ═══════════════════════════════════════════════════════════════════════════════
# ── 观测构建 (注入 task 字符串) ─────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def build_obs_batch(obs, task_str, device):
    """DISCOVERSE obs → SmolVLA 模型输入 batch (B=1)。

    图像键名: observation.images.cam_0 / cam_1 / cam_2
    语言键名: task (字符串, SmolVLA 内部 prepare_language() 自动 tokenize)
    """
    state = np.concatenate([
        np.array(obs["jq"], dtype=np.float32),
        np.array(obs["base_position"], dtype=np.float32),
        np.array(obs["base_orientation"], dtype=np.float32),
    ])
    batch = {"observation.state": torch.from_numpy(state).unsqueeze(0).to(device)}
    for cam_id in CAM_IDS:
        img = obs["img"][cam_id]  # (480, 480, 3) uint8 — 仿真渲染 480×480
        img_t = torch.from_numpy(img).float().div_(255.0).permute(2, 0, 1)  # (3, 480, 480) [0,1]
        batch[f"observation.images.cam_{cam_id}"] = img_t.unsqueeze(0).to(device)
    # SmolVLA 语言指令: 必须是字符串, prepare_language() 内部处理 batch 复制
    batch["task"] = task_str
    return batch


# ═══════════════════════════════════════════════════════════════════════════════
# ── 成功判定 ─────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def _check_pick(sim_node):
    """抱起 + 抱回成功:
    1) 盒子抬离初始表面 > PICK_LIFT_THRESHOLD
    2) 盒子水平位移 ≥ PICK_CARRY_DIST
    """
    box_pos = sim_node.mj_data.body(sim_node.target_box).xpos.copy()
    init_pos = sim_node._init_box_pos
    lifted = (box_pos[2] - init_pos[2]) > PICK_LIFT_THRESHOLD
    carried = np.linalg.norm(box_pos[:2] - init_pos[:2]) >= PICK_CARRY_DIST
    return lifted and carried


def _check_put(sim_node):
    """放回 + 收爪归位成功:
    1) 盒子在目标位置 PUT_PLACE_RADIUS 内, SHELF 额外 z 容差
    2) 双臂末端回到 home EE 位姿
    """
    box_pos = sim_node.mj_data.body(sim_node.target_box).xpos.copy()
    target = sim_node._target_position
    dist_xy = np.linalg.norm(box_pos[:2] - target[:2])
    if dist_xy >= PUT_PLACE_RADIUS:
        return False
    if sim_node.target_role == "SHELF" and abs(box_pos[2] - target[2]) > PUT_SHELF_Z_TOL:
        return False
    lft_ee = sim_node.sensor_lftarm_ep
    rgt_ee = sim_node.sensor_rgtarm_ep
    if sim_node._home_lft_ee is None or sim_node._home_rgt_ee is None:
        return False
    lft_home = np.linalg.norm(lft_ee - sim_node._home_lft_ee) < PUT_HOME_EE_TOL
    rgt_home = np.linalg.norm(rgt_ee - sim_node._home_rgt_ee) < PUT_HOME_EE_TOL
    return lft_home and rgt_home


# ═══════════════════════════════════════════════════════════════════════════════
# ── 仿真配置 ─────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def build_task_config(use_gs=False, headless=False):
    cfg = MMK2Cfg()
    cfg.use_gaussian_renderer = use_gs
    cfg.mjcf_file_path = "mjcf/task_scene/material_task.xml"
    cfg.sync = True
    cfg.headless = headless
    cfg.render_set = {"fps": 24, "width": 480, "height": 480}
    cfg.obs_rgb_cam_id = [0, 1, 2]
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
    return cfg


# ═══════════════════════════════════════════════════════════════════════════════
# ── 工具函数 ─────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def run_hold(sim_node, obs, hold_time):
    """保持静止 hold_time 秒。"""
    start_t = sim_node.mj_data.time
    frozen = sim_node.target_control[2:5].copy()
    print(f"    [HOLD] {hold_time}s ...", flush=True)
    while sim_node.mj_data.time - start_t < hold_time:
        sim_node.target_control[:] = sim_node.target_control.copy()
        sim_node.target_control[2:5] = frozen
        sim_node.target_control[0:2] = 0.0
        action = MaNip.step_action(sim_node.target_control.copy(), sim_node, obs, MOVE_SPEED)
        obs, _, _, _, _ = sim_node.step(action)
    print(f"    [HOLD] done (t={sim_node.mj_data.time:.2f}s)", flush=True)
    return obs


def run_phase(sim_node, policy, max_steps, success_fn, phase_name, task_str,
              debug, device):
    """单阶段 SmolVLA 推理 — 严格对齐 infer_pick_to_shelf.py 的工作模式.

    - n_action_steps = INFER_EVERY_N: SmolVLA 内部队列每 10 帧推理一次
    - select_action → 写入 target_control → step_action 平滑 → step()
    - slide/head 冻结, wheels 锁定为 0
    """
    policy.config.n_action_steps = INFER_EVERY_N
    policy.reset()

    obs = sim_node.getObservation()
    action = sim_node.target_control.copy().astype(np.float64)
    frozen = sim_node.target_control[2:5].copy()

    if debug:
        print(f"  [{phase_name}] n_action_steps={policy.config.n_action_steps}"
              f" chunk_size={policy.config.chunk_size}"
              f" task='{task_str}'", flush=True)

    for step in range(max_steps):
        if not _RUNNING:
            return False, step

        if sim_node.reset_sig:
            sim_node.reset_sig = False
            action[:] = sim_node.target_control[:]
            frozen = sim_node.target_control[2:5].copy()
            policy.reset()
            if debug:
                print(f"  [{phase_name}] ⚠ reset_sig at step={step}", flush=True)

        # ── 推理 (n_action_steps 控制频率, 队空时 ~0.17s, 否则 ~1.8ms) ──
        try:
            batch = build_obs_batch(obs, task_str, device)
            with torch.no_grad():
                pred = policy.select_action(batch)
            policy_action = pred.squeeze(0).cpu().numpy().astype(np.float64)
        except Exception as e:
            if debug:
                print(f"  [{phase_name}] ⚠ predict error: {e}", flush=True)
            time.sleep(0.01)
            continue

        # 写入模型预测, 锁定 slide/head/wheels
        sim_node.target_control[:] = policy_action
        sim_node.target_control[2:5] = frozen
        sim_node.target_control[0:2] = 0.0

        if success_fn(sim_node):
            if debug:
                print(f"  [{phase_name}] ✅ step={step}", flush=True)
            return True, step

        # 平滑插值 + 物理步进
        dif = np.abs(action - sim_node.target_control)
        sim_node.joint_move_ratio = dif / (np.max(dif) + 1e-6)
        action = MaNip.step_action(action, sim_node, obs, MOVE_SPEED)
        obs, _, _, _, _ = sim_node.step(action)

        if debug and step % 30 == 0:
            cur = sim_node.mj_data.body(sim_node.target_box).xpos.copy()
            ee = sim_node.sensor_lftarm_ep
            grip = abs(float(sim_node.sensor_lft_gripper_qpos[0]))
            print(f"  [{phase_name}] {step:3d}"
                  f" box_z={cur[2]:.3f} ee_z={ee[2]:.3f} grip={grip:.2f}",
                  flush=True)

    return False, step


# ═══════════════════════════════════════════════════════════════════════════════
# ── 入口 ─────────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser(description="smolvla_infer — SmolVLA Pick→Put 连续推理")
    parser.add_argument("--debug", "-d", action="store_true",
                        help="详细日志 (每 30 步)")
    parser.add_argument("--use_gs", action="store_true",
                        help="启用高斯渲染")
    args = parser.parse_args()

    debug = args.debug
    use_gs = args.use_gs

    if debug:
        MaNip.set_debug(True)
    np.set_printoptions(precision=3, suppress=True, linewidth=500)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = build_task_config(use_gs=use_gs, headless=False)
    sim_node = SimNode(cfg)

    # ── 加载模型 ──
    print(f"{'=' * 60}")
    print(f"  SmolVLA 策略推理 — Pick → Put 连续流程")
    print(f"  Checkpoint: {CHECKPOINT}")
    print(f"  Device: {device}  |  Ctrl+C 退出")
    print(f"{'=' * 60}\n")
    policy = load_policy(CHECKPOINT, device)
    print("")

    total_pick_ok = 0
    total_put_ok = 0
    total_episodes = 0

    while _RUNNING:
        # ── Reset ──
        obs = sim_node.reset()
        sim_node.reset_sig = False
        sim_node.hold_base_position = True
        sim_node.base_hold_target[:] = sim_node.sensor_base_position[:2]
        sim_node._home_lft_ee = sim_node.sensor_lftarm_ep.copy()
        sim_node._home_rgt_ee = sim_node.sensor_rgtarm_ep.copy()

        ep = total_episodes + 1
        box = sim_node.target_box
        role = sim_node.target_role
        pick_task = sim_node.get_pick_task()
        put_task = sim_node.get_put_task()

        if debug:
            print(f"\n{'─' * 50}")
            print(f"  Episode {ep}  target={box}  role={role}"
                  f"  init_pos={sim_node._init_box_pos}",
                  flush=True)
            print(f"  pick_task='{pick_task}'  put_task='{put_task}'",
                  flush=True)

        # ── Pick ──
        t0 = time.perf_counter()
        pick_ok, pick_steps = run_phase(
            sim_node, policy, MAX_STEPS_PICK, _check_pick, "PICK",
            pick_task, debug, device)
        dt_pick = (time.perf_counter() - t0) * 1000

        if not _RUNNING:
            break

        # ── Hold ──
        obs = run_hold(sim_node, obs, HOLD_TIME)

        # ── Put (policy.reset() 由 run_phase 内部处理) ──
        t0 = time.perf_counter()
        put_ok, put_steps = run_phase(
            sim_node, policy, MAX_STEPS_PUT, _check_put, "PUT",
            put_task, debug, device)
        dt_put = (time.perf_counter() - t0) * 1000

        total_episodes += 1
        if pick_ok:
            total_pick_ok += 1
        else:
            put_ok = False
        if put_ok:
            total_put_ok += 1

        pick_s = "✅" if pick_ok else "❌"
        put_s = "✅" if put_ok else "❌"
        print(f"  ep {ep:4d}  {box:10s}  {role:10s}  "
              f"pick {pick_s} ({pick_steps:3d})  put {put_s} ({put_steps:3d})  "
              f"total: pick {total_pick_ok}/{total_episodes}  put {total_put_ok}/{total_episodes}",
              flush=True)

    print(f"\n{'=' * 60}")
    print(f"  推理结束  总 episodes: {total_episodes}")
    if total_episodes > 0:
        print(f"  Pick: {total_pick_ok}/{total_episodes} "
              f"({total_pick_ok / total_episodes * 100:.1f}%)")
        print(f"  Put:  {total_put_ok}/{total_episodes} "
              f"({total_put_ok / total_episodes * 100:.1f}%)")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
