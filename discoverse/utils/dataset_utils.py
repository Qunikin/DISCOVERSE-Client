"""LeRobot 数据集工具层 — 封装 MMK2 的 LeRobot v2.1 特征定义、工厂函数与后台异步保存器。"""

import os
import queue
import shutil
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset, write_info

from discoverse import DISCOVERSE_ROOT_DIR
from discoverse.task_base import MMK2TaskBase, copypy2

# MMK2 LeRobot 特征定义

# 19 维控制空间
MMK2_MOTOR_NAMES = [
    "wheel_left", "wheel_right",
    "slide",
    "head_yaw", "head_pitch",
    "left_arm_j1", "left_arm_j2", "left_arm_j3", "left_arm_j4", "left_arm_j5", "left_arm_j6",
    "left_gripper",
    "right_arm_j1", "right_arm_j2", "right_arm_j3", "right_arm_j4", "right_arm_j5", "right_arm_j6",
    "right_gripper",
]

# 26 维观测: 19 关节 + 3 底盘位置 + 4 底盘朝向四元数
OBSERVATION_STATE_NAMES = [
    "jq_wheel_left", "jq_wheel_right",
    "jq_slide",
    "jq_head_yaw", "jq_head_pitch",
    "jq_left_arm_j1", "jq_left_arm_j2", "jq_left_arm_j3", "jq_left_arm_j4", "jq_left_arm_j5", "jq_left_arm_j6",
    "jq_left_gripper",
    "jq_right_arm_j1", "jq_right_arm_j2", "jq_right_arm_j3", "jq_right_arm_j4", "jq_right_arm_j5", "jq_right_arm_j6",
    "jq_right_gripper",
    "base_pos_x", "base_pos_y", "base_pos_z",
    "base_ori_w", "base_ori_x", "base_ori_y", "base_ori_z",
]


def mk_dataset(
    repo_id: str,
    root: str = None,
    fps: int = 25,
    camera_ids: list = None,
    image_width: int = 640,
    image_height: int = 480,
    use_videos: bool = False,
    resume: bool = False,
) -> LeRobotDataset:
    """创建 LeRobot v2.1 格式的 MMK2 数据集。

    use_videos: True=视频(.mp4), False=图片内嵌(parquet)。
    resume=True 时复用已有数据集（不清除），用于断点续采。
    """
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(OBSERVATION_STATE_NAMES),),
            "names": [OBSERVATION_STATE_NAMES],
        },
        "action": {
            "dtype": "float32",
            "shape": (len(MMK2_MOTOR_NAMES),),
            "names": [MMK2_MOTOR_NAMES],
        },
    }

    if camera_ids is None:
        camera_ids = [0, 1, 2]
    for cam_id in camera_ids:
        features[f"observation.images.cam_{cam_id}"] = {
            "dtype": "video" if use_videos else "image",
            "shape": (3, image_height, image_width),
            "names": ["channels", "height", "width"],
        }

    if resume:
        # 复用已有数据集，不删除现有 episode
        meta_dir = os.path.join(root, "meta")
        if not os.path.isdir(meta_dir):
            raise FileNotFoundError(
                f"resume=True 但数据集不存在: {meta_dir}。请先不带 --data_idx 创建一个。"
            )
        return LeRobotDataset(repo_id=repo_id, root=root)
    else:
        # 全新创建
        if os.path.exists(root):
            shutil.rmtree(root)
        return LeRobotDataset.create(
            repo_id=repo_id,
            fps=fps,
            root=root,
            robot_type="mmk2",
            features=features,
            use_videos=use_videos,
        )


def mk_frame(obs: dict, action: np.ndarray, cam_ids: list) -> dict:
    """构建一帧 LeRobot 格式数据。"""
    frame = {
        "observation.state": build_observation_state(obs),
        "action": action.copy().astype(np.float32),
    }
    for cid in cam_ids:
        frame[f"observation.images.cam_{cid}"] = obs["img"][cid]
    return frame


def build_observation_state(obs: dict) -> np.ndarray:
    """将 DISCOVERSE 观测字典转为 LeRobot observation.state 数组 (26维)。"""
    jq = np.array(obs["jq"], dtype=np.float32)
    base_pos = np.array(obs["base_position"], dtype=np.float32)
    base_ori = np.array(obs["base_orientation"], dtype=np.float32)
    return np.concatenate([jq, base_pos, base_ori], dtype=np.float32)


def init_lerobot(args, cfg: object, use_videos: bool = False) -> tuple:
    """一键创建/复用 LeRobot 数据集 + 后台保存器。

    当 data_idx > 0 或数据集目录已存在时自动 resume，不清除已有 episode。
    use_videos: True=视频(.mp4), False=图片内嵌(parquet)。
    """
    if args.auto:
        cfg.headless = True
        cfg.sync = False
    cfg.use_gaussian_renderer = args.use_gs

    data_root = os.path.join(DISCOVERSE_ROOT_DIR, "datasets", args.repo_id)
    meta_dir = os.path.join(data_root, "meta")

    resume = args.data_idx > 0 or os.path.isdir(meta_dir)
    if resume:
        print(f"[LeRobot] 续采模式, 数据集: {data_root} (起始 idx={args.data_idx})")
    else:
        print(f"[LeRobot] 新建数据集: {data_root}")

    dataset = mk_dataset(
        repo_id=args.repo_id,
        root=data_root,
        fps=cfg.render_set["fps"],
        camera_ids=cfg.obs_rgb_cam_id,
        image_width=cfg.render_set["width"],
        image_height=cfg.render_set["height"],
        use_videos=use_videos,
        resume=resume,
    )

    saver = BgSaver(dataset, use_videos=use_videos)
    os.makedirs(data_root, exist_ok=True)

    start_idx = args.data_idx
    end_idx = args.data_idx + args.data_set_size
    return dataset, saver, data_root, start_idx, end_idx


def save_metadata(sim_node: MMK2TaskBase, data_root: str, mjcf_path: str):
    """保存场景模型和任务脚本副本到数据集目录。"""
    import inspect

    mujoco.mj_saveModel(
        sim_node.mj_model,
        os.path.join(data_root, os.path.basename(mjcf_path).replace(".xml", ".mjb")),
    )
    caller_file = inspect.stack()[1].filename
    copypy2(caller_file, os.path.join(data_root, os.path.basename(caller_file)))


def try_save_episode(saver: object, data_idx: int, episode_frames: list,
                     task: str, sim_node: MMK2TaskBase,
                     data_set_size: int) -> tuple:
    """Episode 结束时的保存/丢弃逻辑。"""
    if sim_node.check_success():
        print(f"\n[LeRobot] Episode {data_idx} 成功, "
              f"提交后台保存 ({len(episode_frames)} 帧)...")
        saver.save_episode(data_idx, episode_frames, task)
        data_idx += 1
        print(f"\r{data_idx:4}/{data_set_size:4} ", end="")
        if data_idx >= data_set_size:
            return data_idx, True, sim_node.reset()
    else:
        print(f"\n[LeRobot] Episode {data_idx} 失败，丢弃")
    return data_idx, False, sim_node.reset()


class BgSaver:
    """后台线程消费 episode 帧队列写入 LeRobot 数据集。

    use_videos=True 时启用视频编码, False 时图片内嵌 parquet。
    """

    def __init__(self, dataset: LeRobotDataset, use_videos: bool = False,
                 n_video_workers: int = 3, vcodec: str = "h264",
                 max_queue_size: int = 20):
        self.dataset = dataset
        self.queue = queue.Queue(maxsize=max_queue_size)
        self._stop = False
        self._use_videos = use_videos

        if self._use_videos:
            self._n_video_workers = n_video_workers
            self._vcodec = vcodec
            self._orig_encode_episode_videos = dataset.encode_episode_videos
            self.dataset.encode_episode_videos = self._encode_episode_videos_parallel

        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _encode_episode_videos_parallel(self, episode_index: int) -> None:
        """并行版本：用 ThreadPoolExecutor 同时编码一个 episode 的所有摄像头。"""
        video_keys = self.dataset.meta.video_keys
        if not video_keys:
            return

        vcodec = self._vcodec
        fps = self.dataset.fps

        def _encode_one_key(key: str):
            video_path = self.dataset.root / self.dataset.meta.get_video_file_path(
                episode_index, key
            )
            if video_path.is_file():
                return
            img_dir = self.dataset._get_image_file_path(
                episode_index=episode_index, image_key=key, frame_index=0
            ).parent
            from lerobot.datasets.video_utils import encode_video_frames

            encode_video_frames(img_dir, video_path, fps, vcodec=vcodec, overwrite=True)
            shutil.rmtree(img_dir)

        with ThreadPoolExecutor(max_workers=self._n_video_workers) as pool:
            list(pool.map(_encode_one_key, video_keys))

        if episode_index == 0:
            self.dataset.meta.update_video_info()
            write_info(self.dataset.meta.info, self.dataset.meta.root)

    def _worker(self):
        while not self._stop:
            try:
                item = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                break
            episode_index, episode_frames, task = item
            for frame in episode_frames:
                self.dataset.add_frame(frame, task=task)
            saved_fd = os.dup(sys.stderr.fileno())
            devnull_fd = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull_fd, sys.stderr.fileno())
            os.close(devnull_fd)
            try:
                self.dataset.save_episode()
            finally:
                os.dup2(saved_fd, sys.stderr.fileno())
                os.close(saved_fd)
            # 图片模式：parquet 已内嵌图片数据，删除冗余 images 目录
            if not self._use_videos:
                self._cleanup_images(episode_index)
            print(f"[LeRobot Saver] Episode {episode_index} 写入完成")

    def _cleanup_images(self, episode_index: int):
        """删除指定 episode 的图片目录（图片数据已保存在 parquet 中）。"""
        for key in self.dataset.meta.camera_keys:
            img_dir = self.dataset._get_image_file_path(
                episode_index=episode_index, image_key=key, frame_index=0
            ).parent
            if os.path.isdir(img_dir):
                shutil.rmtree(img_dir)

    def save_episode(self, episode_index: int, episode_frames: list, task: str):
        """将 episode 帧列表投入后台队列。"""
        self.queue.put((episode_index, episode_frames, task))

    def shutdown(self):
        """发送停止信号并等待后台线程完成所有待写入任务。"""
        self.queue.put(None)
        self.thread.join()
        if self._use_videos:
            self.dataset.encode_episode_videos = self._orig_encode_episode_videos
        print("[LeRobot Saver] 后台线程已退出")


__all__ = [
    "MMK2_MOTOR_NAMES",
    "OBSERVATION_STATE_NAMES",
    "mk_dataset",
    "build_observation_state",
    "mk_frame",
    "init_lerobot",
    "save_metadata",
    "try_save_episode",
    "BgSaver",
]
