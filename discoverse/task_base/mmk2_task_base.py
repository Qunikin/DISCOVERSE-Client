import os
import json
import shutil
import mujoco
import mediapy
import numpy as np
from scipy.spatial.transform import Rotation

from discoverse.robots import MMK2IK
from discoverse.utils import get_body_tmat
from discoverse.robots_env.mmk2_base import MMK2Base, MMK2Cfg

# ── 全局 IK 求解器单例 (避免重复加载 .npz 变换矩阵) ──
_IK = MMK2IK()

# ── 从 MMK2FIK 迁移的预定义动作旋转矩阵 (保持 "pick"/"carry"/"look" 行为不变) ──
# 注意：这些旋转矩阵定义在 arm_base 坐标系下，不应经过 footprint→armbase 变换。

_ACTION_ROT = {
    "pick": {
        "l": np.array([
            [0., 0.7071, 0.7071],
            [1., 0., 0.],
            [0., 0.7071, -0.7071],
        ]),
        "r": np.array([
            [0., -0.7071, 0.7071],
            [-1., 0., 0.],
            [0., -0.7071, -0.7071],
        ]),
    },
    "carry": {
        "l": np.array([
            [0., -0.7071, 0.7071],
            [1., 0., 0.],
            [0., 0.7071, 0.7071],
        ]),
        "r": np.array([
            [0., 0.7071, 0.7071],
            [-1., 0., 0.],
            [0., -0.7071, 0.7071],
        ]),
    },
    "look": {
        "l": np.array([
            [0.707, -0.707, 0.],
            [0., 0., -1.],
            [0.707, 0.707, 0.],
        ]),
        "r": np.array([
            [0.707, 0.707, -0.],
            [0., 0., 1.],
            [0.707, -0.707, 0.],
        ]),
    },
}


def recoder_mmk2(save_path, act_lst, obs_lst, cfg):
    if os.path.exists(save_path):
        shutil.rmtree(save_path)
    os.makedirs(save_path, exist_ok=True)

    with open(os.path.join(save_path, "obs_action.json"), "w") as fp:
        obj = {
            "time": [o['time'] for o in obs_lst],
            "obs": {
                "jq": [o['jq'] for o in obs_lst],
                "base_position": [o['base_position'] for o in obs_lst],
                "base_orientation_wxyz": [o['base_orientation'] for o in obs_lst],
            },
            "act": act_lst,
        }
        json.dump(obj, fp)

    for id in cfg.obs_rgb_cam_id:
        mediapy.write_video(os.path.join(save_path, f"cam_{id}.mp4"),
                            [o['img'][id] for o in obs_lst],
                            fps=cfg.render_set["fps"])


class MMK2TaskBase(MMK2Base):
    """MMK2 任务基类 — 使用 MMK2IK 作为逆运动学求解器。

    继承自 MMK2Base，封装了:
      - target_control 目标控制数组 (19 或 17 维)
      - setArmEndTarget() — 笛卡尔目标 → 关节角 (内部调用 MMK2IK)
      - checkActionDone()  — 判定当前动作是否执行完毕
      - 状态机配合使用 (SimpleStateMachine)
    """
    arm_action = "pick"
    target_control = np.zeros(19)
    joint_move_ratio = np.zeros(19)
    action_done_dict = {
        "slide":         False,
        "head":          False,
        "left_arm":      False,
        "left_gripper":  False,
        "right_arm":     False,
        "right_gripper": False,
        "delay":         False,
    }
    delay_cnt = 0
    reset_sig = False
    cam_id = 0

    gripper_done_limit = 0.35
    set_left_arm_new_target = False
    set_right_arm_new_target = False

    # ── 底盘偏航稳定 ──
    target_base_yaw = 0.0              # 稳定目标偏航角 (rad)，由 resetState 自动记录
    disable_yaw_stabilization = False  # 任务需要主动旋转/移动时设为 True
    nav_target = None                  # 闭环导航目标世界坐标 [x, y] 或 None
    nav_speed = 15.0                   # 导航最大轮速

    # ── 底盘位置保持 (头部/滑台运动时防止底盘后退) ──
    hold_base_position = False         # 是否启用底盘位置闭环保持
    base_hold_target = np.zeros(2)     # 保持目标世界坐标 [x, y]

    def __init__(self, config: MMK2Cfg):
        self.tctr_base = self.target_control[:2]
        self.tctr_slide = self.target_control[2:3]
        self.tctr_head = self.target_control[3:5]
        self.tctr_left_arm = self.target_control[5:11]
        self.tctr_lft_gripper = self.target_control[11:12]
        self.tctr_right_arm = self.target_control[12:18]
        self.tctr_rgt_gripper = self.target_control[18:19]

        super().__init__(config)

        self.arm_action_init_position = np.array([
            [0.223, 0.21, 1.07055],
            [0.223, -0.21, 1.07055],
        ])

        self.lft_arm_target_pose = self.arm_action_init_position[0].copy()
        self.rgt_arm_target_pose = self.arm_action_init_position[1].copy()
        if hasattr(self.config, "io_dim") and self.config.io_dim == 17:
            self.io_dim = 17
        else:
            self.io_dim = 19

    def resetState(self):
        super().resetState()
        self.target_control[:] = self.init_joint_ctrl.copy()
        self.lft_arm_target_pose = self.arm_action_init_position[0].copy()
        self.rgt_arm_target_pose = self.arm_action_init_position[1].copy()
        self.set_left_arm_new_target = False
        self.set_right_arm_new_target = False
        self.domain_randomization()
        mujoco.mj_forward(self.mj_model, self.mj_data)
        # 记录初始偏航角，step_action 将以此为稳定目标
        init_quat_wxyz = self.init_joint_pose[3:7]
        self.target_base_yaw = Rotation.from_quat(
            init_quat_wxyz[[1, 2, 3, 0]]
        ).as_euler("xyz")[2]
        self.disable_yaw_stabilization = False
        self.nav_target = None
        self.hold_base_position = False
        self.reset_sig = True

    def domain_randomization(self):
        pass

    def get_tmat_wrt_mmk2base(self, pose):
        tmat_mmk2 = get_body_tmat(self.mj_data, "mmk2")
        if pose.shape == (4, 4):
            return np.linalg.inv(tmat_mmk2) @ pose
        else:
            return (np.linalg.inv(tmat_mmk2) @ np.append(pose, 1))[:3]

    def setArmEndTarget(self, target_pose, arm_action, arm, q_ref, a_rot):
        """设置机械臂末端目标（通过逆运动学求解关节角）。

        内部复用 MMK2FIK 的坐标变换逻辑：
        - 位置 (target_pose): 从 foot-print 坐标系变换到 arm_base 坐标系
        - 旋转 (_ACTION_ROT @ a_rot): 保持 arm_base 坐标系，不做额外变换

        Args:
            target_pose: foot-print 坐标系下的 3D 目标位置 (3,).
            arm_action:  "pick" / "carry" / "look" 预定义姿态，或直接传入 3x3 旋转矩阵。
            arm:         "l" 或 "r"。
            q_ref:       参考关节角 (6,)，用于 IK 选择最近解。
            a_rot:       附加旋转矩阵 (3x3)，叠加到 arm_action 上。
        """
        if isinstance(arm_action, str):
            rot = _ACTION_ROT[arm_action][arm] @ a_rot
        else:
            rot = arm_action @ a_rot

        # 计算 foot-print → arm_base 的变换 (仅对位置变换，旋转保持 arm_base 坐标系)
        tmat = _IK.TMat_footprint2chest.copy()
        tmat[2, 3] -= self.tctr_slide[0]
        if arm == "l":
            Tmat_footprint2armbase = tmat @ _IK.TMat_chest2lft_base
        elif arm == "r":
            Tmat_footprint2armbase = tmat @ _IK.TMat_chest2rgt_base
        else:
            raise ValueError(f"Invalid arm: {arm}")

        point3d_homogeneous = np.append(target_pose, 1)
        point3d_arm_base = (np.linalg.inv(Tmat_footprint2armbase) @ point3d_homogeneous)[:3]

        rq = _IK.arm_ik.properIK(point3d_arm_base, rot, q_ref)

        if arm == "l":
            self.tctr_left_arm[:] = rq
            self.set_left_arm_new_target = True
        elif arm == "r":
            self.tctr_right_arm[:] = rq
            self.set_right_arm_new_target = True

    def updateControl(self, action):
        if self.io_dim == 19:
            self.mj_data.ctrl[:self.njctrl] = np.clip(
                action[:self.njctrl],
                self.mj_model.actuator_ctrlrange[:self.njctrl, 0],
                self.mj_model.actuator_ctrlrange[:self.njctrl, 1],
            )
        elif self.io_dim == 17:
            self.mj_data.ctrl[2:self.njctrl] = np.clip(
                action[:self.io_dim],
                self.mj_model.actuator_ctrlrange[2:self.njctrl, 0],
                self.mj_model.actuator_ctrlrange[2:self.njctrl, 1],
            )
        else:
            raise ValueError(f"Wrong action dim {self.io_dim}")

    def checkActionDone(self):
        slide_done = (
            np.allclose(self.tctr_slide, self.sensor_slide_qpos, atol=3e-2)
            and np.abs(self.sensor_slide_qvel).sum() < 1e-2
        )
        head_done = (
            np.allclose(self.tctr_head, self.sensor_head_qpos, atol=3e-2)
            and np.abs(self.sensor_head_qvel).sum() < 0.1
        )

        if self.set_left_arm_new_target:
            left_arm_done = (
                np.allclose(self.lft_arm_target_pose, self.sensor_lftarm_ep, atol=3e-2)
                and np.abs(self.sensor_lft_arm_qvel).sum() < 0.1
            )
            if left_arm_done:
                self.set_left_arm_new_target = False
        else:
            left_arm_done = True
        left_gripper_done = (
            np.allclose(self.tctr_lft_gripper, self.sensor_lft_gripper_qpos, atol=self.gripper_done_limit)
            and np.abs(self.sensor_lft_gripper_qvel).sum() < 0.125
        )

        if self.set_right_arm_new_target:
            right_arm_done = (
                np.allclose(self.rgt_arm_target_pose, self.sensor_rgtarm_ep, atol=3e-2)
                and np.abs(self.sensor_rgt_arm_qvel).sum() < 0.1
            )
            if right_arm_done:
                self.set_right_arm_new_target = False
        else:
            right_arm_done = True
        right_gripper_done = (
            np.allclose(self.tctr_rgt_gripper, self.sensor_rgt_gripper_qpos, atol=self.gripper_done_limit)
            and np.abs(self.sensor_rgt_gripper_qvel).sum() < 0.125
        )

        self.delay_cnt -= 1
        delay_done = (self.delay_cnt <= 0)

        self.action_done_dict = {
            "slide":         slide_done,
            "head":          head_done,
            "left_arm":      left_arm_done,
            "left_gripper":  left_gripper_done,
            "right_arm":     right_arm_done,
            "right_gripper": right_gripper_done,
            "delay":         delay_done,
        }
        return (
            slide_done and head_done
            and left_arm_done and left_gripper_done
            and right_arm_done and right_gripper_done
            and delay_done
        )

    def printMessage(self):
        super().printMessage()
        print("target control : ")
        print("    tctr_base        = {}".format(np.array2string(self.tctr_base, separator=", ")))
        print("    tctr_slide       = {}".format(np.array2string(self.tctr_slide, separator=", ")))
        print("    tctr_head        = {}".format(np.array2string(self.tctr_head, separator=", ")))
        print("    tctr_left_arm    = {}".format(np.array2string(self.tctr_left_arm, separator=", ")))
        print("    tctr_lft_gripper = {}".format(np.array2string(self.tctr_lft_gripper, separator=", ")))
        print("    tctr_right_arm   = {}".format(np.array2string(self.tctr_right_arm, separator=", ")))
        print("    tctr_rgt_gripper = {}".format(np.array2string(self.tctr_rgt_gripper, separator=", ")))
        print("    lft  endpoint    = {}".format(np.array2string(self.lft_arm_target_pose, separator=", ")))
        print("    rgt  endpoint    = {}".format(np.array2string(self.rgt_arm_target_pose, separator=", ")))

        print("    action done: ")
        for k, v in self.action_done_dict.items():
            print(f"        {k}: {v}")

    def check_success(self):
        raise NotImplementedError
