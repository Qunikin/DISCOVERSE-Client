#!/usr/bin/env python3
"""物料分拣感知节点：从头部相机检测彩色包装盒(粉/黄/褐)并发布世界坐标。

Pipeline
--------
  /head_camera/color/image_raw            (RGB, bgr8)
  /head_camera/aligned_depth_to_color/... (depth, mono16 in mm)
  /head_camera/color/camera_info          (K)
  /joint_states + /odom                   (drive MMK2FK -> camera-in-world)
        |
        v  YOLO / GT 后端 -> bbox 中心 (u,v) + 颜色类别
        v  pixel2cam: 用 K 反投影 (u,v,depth) -> 相机系点
        v  T_cam_world @ p_cam (MMK2FK headeye) -> 世界系点
        |
        v  发布 /material/detections (vision_msgs/Detection3DArray, 世界系, class_id=颜色)
           发布 /material/result_image (调试叠加图)

client_task_1/2 直接消费世界系目标；任务二按 class_id 颜色筛选目标盒。
相机->世界用 MMK2FK.get_head_camera_pose()，headeye site 已含光学系翻转。
"""
import os
import argparse
import time
import numpy as np
import cv2
from scipy.spatial.transform import Rotation

import rclpy
from rclpy.node import Node
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo, JointState
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from vision_msgs.msg import Detection3DArray, Detection3D, ObjectHypothesisWithPose

from discoverse.robots.mmk2.mmk2_fk import MMK2FK

from backends import YoloBackend

# ── 资源路径 (baseline 根目录: mjcf/ models/; 权重在 yolo/checkpoints/) ─
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                          ".."))
SOURCE_XML = os.path.join(_REPO_ROOT, "mjcf", "material_competition.xml")
FK_XML = "/tmp/material_competition_fk.xml"
DEFAULT_CKPT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "checkpoints", "material_box.pt")

COLOR_BGR = {"pink": (180, 105, 255), "yellow": (0, 220, 240), "brown": (40, 70, 120)}

#: 触发推理最小间隔 (s): perceive 高频触发时内部节流
MIN_TRIG_INTERVAL = 0.05


def render_fk_xml():
    """读取场景 XML, 把 __REPO_ROOT__ 占位符替换为 baseline 根目录后写入 /tmp。"""
    with open(SOURCE_XML, "r", encoding="utf-8") as f:
        text = f.read().replace("__REPO_ROOT__", _REPO_ROOT)
    with open(FK_XML, "w", encoding="utf-8") as f:
        f.write(text)
    return FK_XML


class BoxDetectNode(Node):
    def __init__(self, backend="yolo", pub_res_img=True):
        super().__init__("material_box_detect")
        self.bridge = CvBridge()
        self.pub_res_img = pub_res_img

        self.K = None
        self._depth_msg = None
        self._rgb = None          # 最新 RGB 帧缓存 (触发时用)
        self._last_detect = 0.0   # 上次触发推理时刻 (节流用)
        self._warmed = False      # CUDA 冷启动已预热

        self.fk = MMK2FK(render_fk_xml())
        self.base_pos = None
        self.base_quat = None
        self.slide = 0.0
        self.head = [0.0, 0.0]

        self.backend_name = backend
        self.detector = YoloBackend(DEFAULT_CKPT, conf_thresh=0.65)
        self.get_logger().info(f"material_box_detect up; backend={backend}")

        self.create_subscription(CameraInfo, "/head_camera/color/camera_info",
                                 self.camera_info_cb, 10)
        self.create_subscription(Image, "/head_camera/aligned_depth_to_color/image_raw",
                                 self.depth_cb, 10)
        self.create_subscription(Image, "/head_camera/color/image_raw",
                                 self.rgb_cb, 10)
        self.create_subscription(String, "/material/detect_trigger",
                                 self.trigger_cb, 10)
        self.create_subscription(JointState, "/joint_states", self.js_cb, 10)
        self.create_subscription(Odometry, "/slamware_ros_sdk_server_node/odom",
                                 self.odom_cb, 10)

        self.det_pub = self.create_publisher(Detection3DArray, "/material/detections", 10)
        self.img_pub = self.create_publisher(Image, "/material/result_image", 5)
        # 预热完成信号: 客户端 ready gate 等待, 确保 perceive 开始时推理已稳态
        self.ready_pub = self.create_publisher(String, "/material/detect_ready", 10)

    # ---- state callbacks ----
    def _now(self) -> float:
        """当前时间 (秒)。"""
        return self.get_clock().now().nanoseconds * 1e-9

    def trigger_cb(self, msg: String):
        """检测触发: 用最新帧立即执行一次 YOLO 推理并发布结果。

        客户端 perceive 步骤高频触发 ("perceive"), 其他步骤低频保活
        ("warm"); 预热未完成时忽略触发 (同步预热 ~3s, 排队触发会连续
        消费造成无谓重复推理)。
        """
        if not self._warmed:
            return
        now = self._now()
        if now - self._last_detect < MIN_TRIG_INTERVAL:
            return
        self._last_detect = now
        self.run_detect()

    def camera_info_cb(self, msg):
        self.K = np.array(msg.k, dtype=float).reshape(3, 3)

    def depth_cb(self, msg):
        self._depth_msg = msg

    def js_cb(self, msg):
        jp = {n: msg.position[i] for i, n in enumerate(msg.name) if i < len(msg.position)}
        self.slide = jp.get("slide_joint", self.slide)
        self.head = [jp.get("head_yaw_joint", self.head[0]),
                     jp.get("head_pitch_joint", self.head[1])]

    def odom_cb(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.base_pos = [p.x, p.y, p.z]
        self.base_quat = [q.w, q.x, q.y, q.z]

    # ---- camera->world ----
    def camera_world_tmat(self):
        if self.base_pos is None or self.base_quat is None:
            return None
        self.fk.set_base_pose(self.base_pos, self.base_quat)
        self.fk.set_slide_joint(float(self.slide))
        self.fk.set_head_joints([float(self.head[0]), float(self.head[1])])
        self.fk.set_left_arm_joints([0.0] * 6)
        self.fk.set_right_arm_joints([0.0] * 6)
        pos, quat = self.fk.get_head_camera_pose()
        T = np.eye(4)
        T[:3, 3] = pos
        T[:3, :3] = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
        return T

    def pixel_to_cam(self, u, v, depth_m):
        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]
        return np.array([(u - cx) * depth_m / fx, (v - cy) * depth_m / fy, depth_m])

    @staticmethod
    def patch_depth_m(depth_img, u, v, r=4):
        h, w = depth_img.shape[:2]
        y0, y1 = max(0, v - r), min(h, v + r + 1)
        x0, x1 = max(0, u - r), min(w, u + r + 1)
        patch = depth_img[y0:y1, x0:x1].astype(np.float32)
        valid = patch[patch > 0]
        return float(np.median(valid)) * 1e-3 if len(valid) else 0.0

    def rgb_cb(self, msg):
        """缓存最新 RGB 帧; 首帧可用时预热 (CUDA 冷启动 ~3s, 启动时支付)。"""
        self._rgb = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        if not self._warmed:
            self._warmup()

    def _warmup(self):
        """首帧齐备即预热: CUDA 首次推理内核编译 ~3s, 启动时支付,
        避免 perceive 步骤首帧检测冷启动拖慢锁定。"""
        if self.K is None or self._depth_msg is None or self._rgb is None:
            return
        self._warmed = True
        t0 = time.time()
        self.run_detect()
        self.get_logger().info(
            f"[warmup] first detect in {(time.time() - t0) * 1e3:.0f}ms")
        self.ready_pub.publish(String(data="ready"))

    def run_detect(self):
        """用最新 RGB/深度帧执行一次 YOLO 推理并发布结果。"""
        if self.K is None or self._depth_msg is None:
            return
        T_cam_world = self.camera_world_tmat()
        if T_cam_world is None:
            return
        rgb = self._rgb
        if rgb is None:
            return
        depth = self.bridge.imgmsg_to_cv2(self._depth_msg)  # mono16, mm

        t0 = time.time()
        dets = self.detector.detect(rgb, depth, self.K, T_cam_world)
        dt_ms = (time.time() - t0) * 1e3
        if dt_ms > 100:   # 慢推理日志: GPU 争抢 / 冷启动诊断
            self.get_logger().info(
                f"[detect] {len(dets)} dets in {dt_ms:.0f}ms")
        out = []
        vis = rgb.copy() if self.pub_res_img else rgb
        for d in dets:
            u, v = int(d["x"]), int(d["y"])
            depth_m = self.patch_depth_m(depth, u, v)
            if depth_m <= 0.0:
                continue
            p_cam = self.pixel_to_cam(u, v, depth_m)
            p_world = (T_cam_world @ np.array([p_cam[0], p_cam[1], p_cam[2], 1.0]))[:3]
            rec = {"class": d["class"], "conf": d.get("conf", 0.0), "world": p_world}
            if "gt_world_pos" in d:
                err = np.linalg.norm(p_world - d["gt_world_pos"]) * 1e3
                self.get_logger().info(
                    f"[{d.get('body','?')}] world={np.round(p_world,3)} "
                    f"gt={np.round(d['gt_world_pos'],3)} err={err:.2f}mm")
            out.append(rec)
            if self.pub_res_img:
                w, h = int(d["w"]), int(d["h"])
                col = COLOR_BGR.get(d["class"], (0, 255, 0))
                cv2.rectangle(vis, (u - w // 2, v - h // 2), (u + w // 2, v + h // 2), col, 2)
                cv2.putText(vis, f"{d['class']} ({p_world[0]:.2f},{p_world[1]:.2f},{p_world[2]:.2f})",
                            (u - 60, v - h // 2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)

        stamp = self.get_clock().now().to_msg()
        self.publish_detections(out, stamp)
        if self.pub_res_img:
            self.img_pub.publish(self.bridge.cv2_to_imgmsg(vis, "bgr8"))

    def publish_detections(self, recs, stamp):
        msg = Detection3DArray()
        msg.header.stamp = stamp
        msg.header.frame_id = "world"
        for r in recs:
            det = Detection3D()
            det.header = msg.header
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = str(r["class"])
            hyp.hypothesis.score = float(r["conf"])
            hyp.pose.pose.position.x = float(r["world"][0])
            hyp.pose.pose.position.y = float(r["world"][1])
            hyp.pose.pose.position.z = float(r["world"][2])
            det.results.append(hyp)
            msg.detections.append(det)
        self.det_pub.publish(msg)


def main():
    parser = argparse.ArgumentParser(description="material box perception node")
    parser.add_argument("--backend", default="yolo", choices=["yolo"],
                        help="2-D detector backend (仅支持 yolo)")
    parser.add_argument("--no-result-image", action="store_true",
                        help="不发布调试叠加图 /material/result_image")
    args = parser.parse_args()

    rclpy.init()
    node = BoxDetectNode(backend=args.backend, pub_res_img=not args.no_result_image)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():      # SIGTERM 时 rclpy 已自行 shutdown → 幂等保护
            rclpy.shutdown()


if __name__ == "__main__":
    main()
