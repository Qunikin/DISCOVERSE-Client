#!/usr/bin/env python3
"""collect_shelf.py — 货架盒子抱取/放下数据采集.

货架位于场景西侧 (x≈-2.67, y≈0.778), 盒子横放在 L1/L2/L3 层板上.
机器人从 +X 侧 (面向 -X, yaw≈π) 接近.

用法:
    python collect_shelf.py --mode pick --data_set_size 5 --use_gs -d
    python collect_shelf.py --mode put  --data_set_size 5 --use_gs -d
"""

import argparse
import json
import os
import numpy as np

from discoverse.utils.statemachine import SimpleStateMachine
from discoverse.robots_env.mmk2_base import MMK2Cfg
from discoverse.task_base import MMK2TaskBase

import discoverse.utils.dataset_utils as DsUtil
import discoverse.utils.manipulation_utils as MaNip

# ═══════════════════════════════════════════════════════════════════════════════
# ── 常量 ──────────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════
TARGET_ROLE = "SHELF"
MATERIAL_RANDOMIZE = 1
MATERIAL_SEED = None
LAYOUT_JSON_PATH = "material_competition_layout.json"
MOVE_SPEED = 1.6
USE_VIDEOS = False  # True=视频编码(.mp4), False=图片内嵌(parquet)

# ── 成功判定阈值 ────────────────────────────────────────────────────────────
PICK_LIFT_THRESHOLD = 0.04   # pick: 盒子抬离初始表面高度 (m)
PICK_MOVE_DIST = 0.10        # pick: 方向位移 (货架面朝 -x → |Δx|, m)
PUT_PLACE_RADIUS = 0.20      # put: 盒子到放置原点最大水平距离 (m)
PUT_SHELF_Z_TOL = 0.16       # put: 货架放置 z 容差 (m)
RETRY_LIMIT = 5              # 同一 episode 连续失败重采上限

# ── 货架几何常量 (来自 material_task.xml) ────────────────────────────────────
SHELF_X = -2.8          # 货架中心世界 x
SHELF_Y = 0.778          # 货架中心世界 y
BOARD_HALF_DEPTH = 0.18  # 隔板半深 (mx:dy)
SHELF_FRONT_X = SHELF_X + BOARD_HALF_DEPTH - 0.02  # 货架前缘 x = -2.49
BOARD_THK = 0.01         # 隔板厚度
BX_HZ = 0.095            # 盒子半高
SHELF_BOARD_ZS = [0.403, 0.732, 1.061]       # L1/L2/L3 隔板顶面 z
CANONICAL_LAYER_ZS = [bz + BOARD_THK + BX_HZ for bz in SHELF_BOARD_ZS]
# → [0.508, 0.837, 1.166]  (盒子中心应放置的标准层高 z)


# ═══════════════════════════════════════════════════════════════════════════════
# ── SimNode ──────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

class SimNode(MMK2TaskBase):
    OBJ_NAMES = ["box_pink", "box_yellow", "box_brown"]

    def __init__(self, cfg):
        super().__init__(cfg)
        self._episode_cnt = 0
        self._home_lft_ee = None
        self._home_rgt_ee = None
        self._init_box_pos = None      # 本 episode 初始盒子位置
        self._pick_ok = False          # put: 抓取段已成功抱起

    def check_success(self):
        """episode 完成判定 (接入主循环, 失败重采不保存)。

        pick: 盒子抬离初始面 > PICK_LIFT_THRESHOLD 且方向位移 (|Δx|) 超阈值。
        put : 抓取段抱起成功 (_pick_ok) 且盒子落在放置原点半径内 (z 加容差)。
        """
        box = self.mj_data.body(self.target_box).xpos.copy()
        init = self._init_box_pos
        if self._mode == "put":
            origin = self._shelf_origin
            placed = np.linalg.norm(box[:2] - origin[:2]) < PUT_PLACE_RADIUS
            z_ok = abs(box[2] - origin[2]) < PUT_SHELF_Z_TOL
            return bool(self._pick_ok and placed and z_ok)
        lifted = (box[2] - init[2]) > PICK_LIFT_THRESHOLD
        moved = abs(box[0] - init[0]) > PICK_MOVE_DIST   # 面朝 -x → |Δx|
        return bool(lifted and moved)

    def _set_box_qpos(self, idx, px, py, pz, euler):
        base = self.njq + 7 * idx
        self.mj_data.qpos[base + 0] = px
        self.mj_data.qpos[base + 1] = py
        self.mj_data.qpos[base + 2] = pz
        half = [euler[0] / 2, euler[1] / 2, euler[2] / 2]
        c = [np.cos(half[0]), np.cos(half[1]), np.cos(half[2])]
        s = [np.sin(half[0]), np.sin(half[1]), np.sin(half[2])]
        self.mj_data.qpos[base + 3] = c[0]*c[1]*c[2] + s[0]*s[1]*s[2]
        self.mj_data.qpos[base + 4] = s[0]*c[1]*c[2] - c[0]*s[1]*s[2]
        self.mj_data.qpos[base + 5] = c[0]*s[1]*c[2] + s[0]*c[1]*s[2]
        self.mj_data.qpos[base + 6] = c[0]*c[1]*s[2] - s[0]*s[1]*c[2]

    def _init_tableside_box(self, rng):
        wb_x, wb_y = -0.54, 2.30
        wb_hx, wb_hy, wb_hz = 0.092, 0.1205, 0.085
        bx_hx, bx_hy, bx_hz = 0.12, 0.08, 0.095
        table_z = 0.834
        left_x_min, left_x_max = -1.20, wb_x - wb_hx - bx_hx - 0.08
        right_x_min, right_x_max = wb_x + wb_hx + bx_hx + 0.08, -0.10
        pos_x = rng.uniform(left_x_min, left_x_max) if rng.random() < 0.5 else rng.uniform(right_x_min, right_x_max)
        pos_y = rng.uniform(2.00, 2.50)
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
        pos_x = shelf_x + rng.uniform(-0.02, 0.12)
        pos_y_local = rng.uniform(-0.13, 0.13)
        pos_y = shelf_y + pos_y_local
        return pos_x, pos_y, shelf_board_z + board_thk + bx_hz, [0.0, 0.0, np.pi / 2], "SHELF"

    def domain_randomization(self):
        if MATERIAL_RANDOMIZE == 0:
            layout_path = os.path.join(os.path.dirname(__file__), LAYOUT_JSON_PATH)
            with open(layout_path, "r") as f:
                layout = json.load(f)
            box_info = {b["body"]: b for b in layout["movable_boxes"]}
            fixed_positions = [
                (box_info["box_pink"], "TABLESIDE"),
                (box_info["box_yellow"], "TABLETOP"),
                (box_info["box_brown"], "SHELF"),
            ]
            self.box_roles = {}
            for i, (info, role) in enumerate(fixed_positions):
                self.box_roles[role] = self.OBJ_NAMES[i]
                px, py, pz = info["world_position"]
                eu = info.get("euler", [0.0, 0.0, 0.0])
                self._set_box_qpos(i, px, py, pz, eu)
            self._randomize_robot_base()
            self._episode_cnt += 1
            return

        if MATERIAL_SEED is None:
            seed = np.random.randint(0, 2**31 - 1)
            print(f"[Seed] episode {self._episode_cnt}: seed = {seed}")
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

    # ── robot base + slide / head init ─────────────────────────────────────

    def _randomize_robot_base(self):
        target_name = self.box_roles[TARGET_ROLE]
        chosen_idx = self.OBJ_NAMES.index(target_name)
        base_idx = self.njq + 7 * chosen_idx
        box_x = self.mj_data.qpos[base_idx + 0]
        box_y = self.mj_data.qpos[base_idx + 1]

        # 货架柜体中心位置 (固定)
        shelf_x, shelf_y = -2.67, 0.778

        # 机器人 x 相对柜体固定 0.8m, y 跟随盒子以保持正对
        robot_x = shelf_x + 0.9
        robot_y = box_y

        # 机器人面向货架 (-x 方向)
        yaw = np.pi
        half_yaw = yaw * 0.5
        qw = np.cos(half_yaw)
        qz = np.sin(half_yaw)

        self.mj_data.qpos[0] = robot_x
        self.mj_data.qpos[1] = robot_y
        self.mj_data.qpos[2] = 0.0
        self.mj_data.qpos[3] = qw
        self.mj_data.qpos[4] = 0.0
        self.mj_data.qpos[5] = 0.0
        self.mj_data.qpos[6] = qz

        self.target_box = target_name

        head_yaw = 0.0
        self.mj_data.qpos[9] = 0.12
        self.mj_data.qpos[10] = head_yaw

        import mujoco
        mujoco.mj_forward(self.mj_model, self.mj_data)

        box_z = self.mj_data.qpos[base_idx + 2]
        target_arm_z = box_z + 0.06
        cur_arm_z = float(self.sensor_lftarm_ep[2])
        cur_slide = 0.12
        delta_z = target_arm_z - cur_arm_z
        target_slide = cur_slide - delta_z
        slide_range = self.mj_model.joint("slide_joint").range
        slide_qpos = float(np.clip(target_slide, slide_range[0], slide_range[1]))

        delta_height = cur_slide - target_slide
        head_pitch = -0.3

        self.mj_data.qpos[9] = slide_qpos
        self.mj_data.qpos[11] = head_pitch

        self.target_control[2] = slide_qpos
        self.target_control[3] = head_yaw
        self.target_control[4] = head_pitch
        self.init_joint_ctrl[2] = slide_qpos
        self.init_joint_ctrl[3] = head_yaw
        self.init_joint_ctrl[4] = head_pitch

        self.init_joint_pose[0] = robot_x
        self.init_joint_pose[1] = robot_y
        self.init_joint_pose[2] = 0.0
        self.init_joint_pose[3] = qw
        self.init_joint_pose[4] = 0.0
        self.init_joint_pose[5] = 0.0
        self.init_joint_pose[6] = qz
        self.init_joint_pose[9] = slide_qpos
        self.init_joint_pose[10] = head_yaw
        self.init_joint_pose[11] = head_pitch

        # 放置参考点: x=货架前缘(固定), y=盒子原始y, z=最近标准层高
        box_z = self.mj_data.qpos[base_idx + 2]
        closest_idx = int(np.argmin([abs(box_z - z) for z in CANONICAL_LAYER_ZS]))
        canonical_z = CANONICAL_LAYER_ZS[closest_idx]
        self._shelf_origin = np.array([SHELF_FRONT_X, box_y, canonical_z])


# ═══════════════════════════════════════════════════════════════════════════════
# ── 配置 ──────────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def build_task_config():
    cfg = MMK2Cfg()
    cfg.use_gaussian_renderer = True
    cfg.mjcf_file_path = "mjcf/task_scene/material_task.xml"
    cfg.sync = True
    cfg.headless = False
    cfg.render_set = {"fps": 24, "width": 480, "height": 480}
    cfg.obs_rgb_cam_id = [0, 1, 2]
    cfg.save_mjb_and_task_config = False  #  mjb/任务脚本副本

    # 3DGS 绑定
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
# ── 任务入口 ──────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

def run_task(args=None):
    if args is None:
        parser = argparse.ArgumentParser()
        parser.add_argument("--data_idx", type=int, default=0)
        parser.add_argument("--data_set_size", type=int, default=100)
        parser.add_argument("--auto", action="store_true")
        parser.add_argument('--mode', choices=['pick', 'put'], default='pick',
                            help='采集模式')
        parser.add_argument('--use_gs', action='store_true', default=1)
        parser.add_argument('--debug', '-d', action='store_true', default=1)
        args = parser.parse_args()

    if args.mode == "pick":
        REPO_ID = "move_arm"
        MAX_TIME = 10
        TASK_INSTRUCTION = "Pick up the box in front"
    elif args.mode == "put":
        REPO_ID = "move_arm"
        MAX_TIME = 20
        TASK_INSTRUCTION = "Put down the box in hand"
    else:
        raise ValueError(f"Unknown mode: {args.mode}")
    args.repo_id = REPO_ID
    sim_mode = args.mode          # SimNode.check_success 区分 pick/put

    debug_mode = args.debug
    _DEBUG = debug_mode
    def _log(*args, **kwargs):
        if _DEBUG:
            print("[Task]", *args, **kwargs, flush=True)
    if debug_mode:
        MaNip.set_debug(True)
        MaNip.setup_log_file(os.path.join(os.path.dirname(__file__), "../tmp"))
    np.set_printoptions(precision=3, suppress=True, linewidth=500)

    cfg = build_task_config()
    cfg.use_gaussian_renderer = args.use_gs
    if not debug_mode:
        dataset, saver, data_root, data_idx, data_set_size = DsUtil.init_lerobot(args, cfg, use_videos=USE_VIDEOS)
    else:
        dataset = saver = None
        data_root = "../tmp/debug_no_save"
        data_idx = 0
        data_set_size = args.data_set_size
    sim_node = SimNode(cfg)
    sim_node._mode = sim_mode
    if hasattr(cfg, "save_mjb_and_task_config") and cfg.save_mjb_and_task_config and not debug_mode:
        DsUtil.save_metadata(sim_node, data_root, cfg.mjcf_file_path)

    def log_target():
        if debug_mode:
            print(f"[Target] target_box = {sim_node.target_box}  role = {TARGET_ROLE}  mode = {args.mode}", flush=True)

    # ── build step shelf ──
    _raw_steps = {
        0: ([ 0.16, 0.172, 0.00], 0.3, [np.pi/2.1 ,  0, np.pi/2 + np.pi/2.6 ]),
        1: ([-0.01, 0.172,-0.01], 0.9, [np.pi/2.1 ,  0, np.pi/2 + np.pi/2.0 ]),
        2: ([-0.02, 0.130, 0.03], 1.0, [np.pi/2.1 ,  0, np.pi/2 + np.pi/2.0 ]),
        3: ([ 0.20, 0.131, 0.06], 1.0, [np.pi/1.9 ,  0, np.pi/2 + np.pi/2.1 ]),
        4: ([-0.02, 0.130, 0.03], 1.0, [np.pi/1.9 ,  0, np.pi/2 + np.pi/2.1 ]),
        5: ([-0.02, 0.172,-0.01], 0.9, [np.pi/2.0 ,  0, np.pi/2 + np.pi/2.0 ]),
        6: ([ 0.16, 0.172, 0.00], 0.3, [np.pi/2.1 ,  0, np.pi/2 + np.pi/2.6 ]),
    }

    stm = SimpleStateMachine()
    if args.mode == "pick":
        stm.max_state_cnt = 4   # 仅用步0-3
    else:  # put — 步0-3 抓取 + 步4-5 放回 + 步6 收回 + 步7 归位
        stm.max_state_cnt = 8

    action = np.zeros_like(sim_node.target_control)
    _put_recording = False
    _put_start_time = 0.0
    _retry_cnt = 0               # 同一 episode 连续失败重采计数
    obs = sim_node.reset()
    sim_node._init_box_pos = sim_node.mj_data.body(sim_node.target_box).xpos.copy()
    sim_node._pick_ok = False
    sim_node._home_lft_ee = sim_node.sensor_lftarm_ep.copy()
    sim_node._home_rgt_ee = sim_node.sensor_rgtarm_ep.copy()
    _log(f"[home] lft_ee=({sim_node._home_lft_ee[0]:.3f},{sim_node._home_lft_ee[1]:.3f},{sim_node._home_lft_ee[2]:.3f}) "
         f"rgt_ee=({sim_node._home_rgt_ee[0]:.3f},{sim_node._home_rgt_ee[1]:.3f},{sim_node._home_rgt_ee[2]:.3f})")
    # 锁定底盘位置，防止机械臂运动时反作用力导致底盘后退
    sim_node.hold_base_position = True
    sim_node.base_hold_target[:] = sim_node.sensor_base_position[:2]

    while sim_node.running:
        if sim_node.reset_sig:
            sim_node.reset_sig = False
            stm.reset()
            action[:] = sim_node.target_control[:]
            episode_frames = []
            sim_node._init_box_pos = sim_node.mj_data.body(sim_node.target_box).xpos.copy()
            sim_node._pick_ok = False
            # reset 后重新锁定底盘
            sim_node.hold_base_position = True
            sim_node.base_hold_target[:] = sim_node.sensor_base_position[:2]
            sim_node._home_lft_ee = sim_node.sensor_lftarm_ep.copy()
            sim_node._home_rgt_ee = sim_node.sensor_rgtarm_ep.copy()
            _log(f"[home] re-captured lft_ee=({sim_node._home_lft_ee[0]:.3f},{sim_node._home_lft_ee[1]:.3f},{sim_node._home_lft_ee[2]:.3f})")
            _put_recording = False
            log_target()

        try:
            if stm.trigger():
                _log(f"========== STEP {stm.state_idx} ==========")
                # ── step 7 (put mode): 归位 — retract arms to home joint angles ──
                if args.mode == "put" and stm.state_idx == 7:
                    sim_node.target_control[5:11] = sim_node.init_joint_ctrl[5:11]
                    sim_node.target_control[11] = 0.0
                    sim_node.target_control[12:18] = sim_node.init_joint_ctrl[12:18]
                    sim_node.target_control[18] = 0.0
                    if sim_node._home_lft_ee is not None:
                        sim_node.lft_arm_target_pose[:] = sim_node._home_lft_ee
                    if sim_node._home_rgt_ee is not None:
                        sim_node.rgt_arm_target_pose[:] = sim_node._home_rgt_ee
                    sim_node.set_left_arm_new_target = True
                    sim_node.set_right_arm_new_target = True
                    _log(f"step 7: retract to home — lft_joint={sim_node.init_joint_ctrl[5:11]} "
                         f"rgt_joint={sim_node.init_joint_ctrl[12:18]}")
                elif stm.state_idx < stm.max_state_cnt:
                    ori = np.array(sim_node.sensor_base_orientation)
                    robot_yaw = float(2 * np.arctan2(ori[3], ori[0]))
                    delta_yaw = robot_yaw - np.pi
                    c, s = np.cos(robot_yaw), np.sin(robot_yaw)

                    def _xform_offset(wx, wy, wz):
                        fwd = -wx
                        lat = -wy
                        return [fwd * c - lat * s, fwd * s + lat * c, wz]

                    def _xform_rot(rot_euler):
                        new_rz = rot_euler[0] + delta_yaw
                        new_rz = (new_rz + np.pi) % (2 * np.pi) - np.pi
                        return [new_rz, rot_euler[1], rot_euler[2]]

                    raw_off, raw_grip, raw_rot = _raw_steps[stm.state_idx]

                    is_put_step = (args.mode == "put" and 3 <= stm.state_idx <= 5)

                    if not is_put_step:
                        # pick (or put steps 0-3, 6): offset relative to box
                        step_off = _xform_offset(*raw_off)
                        step_rot = _xform_rot(raw_rot)
                        step_cfg = (step_off, raw_grip, step_rot)
                        _log(f"step {stm.state_idx}: {args.mode} '{sim_node.target_box}' "
                             f"yaw={np.degrees(robot_yaw):.0f}° "
                             f"off=({step_off[0]:.3f},{step_off[1]:.3f},{step_off[2]:.3f}) "
                             f"rz=({np.degrees(step_rot[0]):.0f}°)")
                    else:
                        # put steps 4-5: raw_off relative to shelf_origin → convert to box-relative
                        world_delta = _xform_offset(*raw_off)
                        step_rot = _xform_rot(raw_rot)
                        world_target = sim_node._shelf_origin + np.array(world_delta)
                        box_world = sim_node.mj_data.body(sim_node.target_box).xpos.copy()
                        box_offset = list(world_target - box_world)
                        step_cfg = (box_offset, raw_grip, step_rot)
                        _log(f"step {stm.state_idx}: put  '{sim_node.target_box}' "
                             f"yaw={np.degrees(robot_yaw):.0f}° "
                             f"shelf=({sim_node._shelf_origin[0]:.3f},{sim_node._shelf_origin[1]:.3f},{sim_node._shelf_origin[2]:.3f}) "
                             f"target=({world_target[0]:.3f},{world_target[1]:.3f},{world_target[2]:.3f}) "
                             f"box=({box_world[0]:.3f},{box_world[1]:.3f},{box_world[2]:.3f}) "
                             f"off=({box_offset[0]:.3f},{box_offset[1]:.3f},{box_offset[2]:.3f})")

                    _log(f"  body_world=({sim_node.mj_data.body(sim_node.target_box).xpos[0]:.3f},{sim_node.mj_data.body(sim_node.target_box).xpos[1]:.3f},{sim_node.mj_data.body(sim_node.target_box).xpos[2]:.3f})")
                    _log(f"  robot=({sim_node.sensor_base_position[0]:.3f},{sim_node.sensor_base_position[1]:.3f})")
                    _log(f"  arm_ep=({sim_node.sensor_lftarm_ep[0]:.3f},{sim_node.sensor_lftarm_ep[1]:.3f},{sim_node.sensor_lftarm_ep[2]:.3f})")
                    MaNip.move_dualarm(sim_node, sim_node.target_box, *step_cfg)

                    # ── put mode: start recording exactly when step 4 begins ──
                    if args.mode == "put" and stm.state_idx == 4 and not _put_recording:
                        # 记录抓取段是否成功抱起 (step 0-3 完成后)
                        sim_node._pick_ok = (
                            sim_node.mj_data.body(sim_node.target_box).xpos[2]
                            - sim_node._init_box_pos[2]) > PICK_LIFT_THRESHOLD
                        _put_recording = True
                        _put_start_time = sim_node.mj_data.time
                        _log(f"[PUT REC START] step 4 t={_put_start_time:.3f}s, clearing {len(episode_frames)} stale frames")
                        episode_frames.clear()

                dif = np.abs(action - sim_node.target_control)
                sim_node.joint_move_ratio = dif / (np.max(dif) + 1e-6)

            elif sim_node.mj_data.time > MAX_TIME:
                raise ValueError("Time out")
            else:
                stm.update()

            if sim_node.checkActionDone():
                stm.next()

        except Exception as e:
            _log(f"[FATAL] state={stm.state_idx} exception: {e}")
            import traceback
            traceback.print_exc()
            sim_node.reset()

        action = MaNip.step_action(action, sim_node, obs, MOVE_SPEED)
        obs, _, _, _, _ = sim_node.step(action)

        if not debug_mode and len(episode_frames) < sim_node.mj_data.time * cfg.render_set["fps"]:
            # put mode: use recording-relative time to avoid frame burst from
            # accumulated sim time (steps 0-4 took ~3-4s, which would allow
            # 60-80 frames instantly, causing slow-motion stutter in video)
            effective_t = sim_node.mj_data.time if args.mode == "pick" else (sim_node.mj_data.time - _put_start_time)
            if len(episode_frames) < effective_t * cfg.render_set["fps"]:
                if args.mode == "pick" or _put_recording:
                    episode_frames.append(DsUtil.mk_frame(obs, action, cfg.obs_rgb_cam_id))

        if stm.state_idx >= stm.max_state_cnt:
            ok = sim_node.check_success()
            if debug_mode:
                _log(f"[Success] {'ok' if ok else 'FAIL'} idx={data_idx} "
                     f"box={sim_node.mj_data.body(sim_node.target_box).xpos.copy()}")
                data_idx += 1
                _log(f"Episode {data_idx} done, {len(episode_frames)} frames (debug, not saved)")
                sim_node.reset()
            elif ok:
                _retry_cnt = 0
                data_idx, is_done, obs = DsUtil.try_save_episode(
                    saver, data_idx, episode_frames, TASK_INSTRUCTION,
                    sim_node, data_set_size,
                )
                if is_done:
                    break
            else:
                # 失败: 不保存, 重采同 idx (换随机种子), 连续失败上限跳过
                _retry_cnt += 1
                _log(f"[Success] FAIL idx={data_idx} retry={_retry_cnt}/{RETRY_LIMIT} "
                     f"box={sim_node.mj_data.body(sim_node.target_box).xpos.copy()}")
                if _retry_cnt >= RETRY_LIMIT:
                    _retry_cnt = 0
                    data_idx += 1
                sim_node.reset()
            if data_idx >= data_set_size:
                _log(f"[debug] {data_set_size} episodes done, stopping")
                break

    if saver is not None:
        saver.shutdown()
    print(f"\n[LeRobot] 数据采集完成！数据集路径: {data_root}  mode={args.mode}"
          if not debug_mode else f"\n[LeRobot] debug 模式结束 (mode={args.mode})", flush=True)


if __name__ == "__main__":
    run_task()
