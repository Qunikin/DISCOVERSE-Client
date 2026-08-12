#!/usr/bin/env python3
"""物料分拣感知的 2-D 检测后端 (YOLOv8)。"""
import os

import numpy as np


class YoloBackend:
    """YOLOv8 检测器。权重不存在时返回空检测结果。"""

    CLASS_NAMES = ["pink", "yellow", "brown"]

    def __init__(self, ckpt_path, conf_thresh=0.5):
        self.conf_thresh = conf_thresh
        self.model = None
        self.device = None
        self.fp16 = False
        if not os.path.isfile(ckpt_path):
            print(f"[YoloBackend] checkpoint not found: {ckpt_path} — returning empty detections")
            return
        try:
            import torch
            from ultralytics import YOLO

            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            original_load = torch.load

            def compatible_load(*args, **kwargs):
                kwargs.setdefault("weights_only", False)
                return original_load(*args, **kwargs)

            torch.load = compatible_load
            try:
                self.model = YOLO(ckpt_path).to(device)
                self.model.model.eval()
            finally:
                torch.load = original_load
            self.device = device
            self.fp16 = device.type == "cuda"   # fp16 仅 GPU 可用 (推理 ~2x)
            print(f"[YoloBackend] loaded {ckpt_path} on {device}"
                  f" (fp16={'Y' if self.fp16 else 'N'})", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[YoloBackend] failed to load model: {exc}")

    def detect(self, rgb, depth, K, T_cam_world=None):
        if self.model is None:
            return []
        # half=True: GPU 上 fp16 推理 (~2x 加速); CPU 保持 fp32
        results = self.model(rgb, verbose=False, half=self.fp16)[0]
        out = []
        for box in results.boxes:
            confidence = float(box.conf.item())
            if confidence < self.conf_thresh:
                continue
            class_id = int(box.cls.item())
            if class_id >= len(self.CLASS_NAMES):
                continue
            x0, y0, x1, y1 = map(int, box.xyxy[0].cpu().numpy())
            out.append({
                "class": self.CLASS_NAMES[class_id],
                "x": (x0 + x1) // 2,
                "y": (y0 + y1) // 2,
                "w": x1 - x0,
                "h": y1 - y0,
                "conf": confidence,
            })
        return out
