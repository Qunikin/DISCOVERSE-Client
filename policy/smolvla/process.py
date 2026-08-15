"""process.py — SmolVLA 推理服务子进程 (venv python 运行)。

纯计算进程, stdin/stdout 管道协议 (行式 JSON + infer 附带定长图像体)。
加载: vlm_path 覆盖 config 宿主路径; n_action_steps 覆盖训练 config。
日志走 stderr (继承主进程 → info.log), 不污染 stdout 协议。
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np


def _load_policy(ckpt_dir: str, device: str, vlm_path: str):
    """加载 SmolVLA 策略。

    PreTrainedConfig.from_pretrained 按 type 字段分发 (直接调
    SmolVLAConfig 会把 type 当未知字段失败); vlm_path 覆盖
    config.vlm_model_name (训练宿主路径 → 容器路径)。
    """
    # 先导入触发 register_subclass (否则基类 ChoiceRegistry 无 smolvla)
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig  # noqa: F401
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    config = PreTrainedConfig.from_pretrained(ckpt_dir)
    if vlm_path:
        config.vlm_model_name = vlm_path
    policy = SmolVLAPolicy.from_pretrained(ckpt_dir, config=config)
    policy.eval()
    policy.to(device)
    return policy


def _fmt_ckpt(path: str) -> str:
    """日志用短路径: 截取 ckpt/ 起, 去掉 pretrained_model 尾缀。"""
    s = str(path)
    idx = s.rfind("ckpt/")
    if idx >= 0:
        s = s[idx:]
    if s.endswith("/pretrained_model"):
        s = s[:-len("/pretrained_model")]
    return s


def _log(msg: str) -> None:
    print(f"[smolvla-proc] {msg}", file=sys.stderr, flush=True)


class SmolVLAProc:
    """子进程主循环: 读指令 → 加载/推理 → 写响应。"""

    def __init__(self) -> None:
        self._policy = None
        self._ckpt = None              # 已加载检查点 (同 ckpt 复用)
        self._task = ""
        self._device = "cuda"
        self._n_cams = 3
        self._img_h = 480
        self._img_w = 480
        self._n_action_steps = 10

    # ── 协议 IO ──────────────────────────────────────────────────────

    def _send(self, msg: dict) -> None:
        sys.stdout.write(json.dumps(msg) + "\n")
        sys.stdout.flush()

    def _recv(self) -> dict:
        line = sys.stdin.buffer.readline()
        if not line:
            raise EOFError("stdin closed")
        msg = json.loads(line.decode("utf-8"))
        if msg.get("cmd") == "infer":
            n = self._n_cams * self._img_h * self._img_w * 3
            body = sys.stdin.buffer.read(n)
            if len(body) != n:
                raise EOFError(f"image body short: {len(body)}/{n}")
            msg["_body"] = np.frombuffer(body, np.uint8).reshape(
                (self._n_cams, self._img_h, self._img_w, 3))
        return msg

    # ── 命令处理 ─────────────────────────────────────────────────────

    def _cmd_start(self, msg: dict) -> None:
        self._device = str(msg.get("device", "cuda"))
        self._task = str(msg.get("task", ""))
        self._n_cams = int(msg.get("n_cams", 3))
        self._img_h = int(msg.get("img_h", 480))
        self._img_w = int(msg.get("img_w", 480))
        self._n_action_steps = int(msg.get("n_action_steps", 10))
        vlm_path = str(msg.get("vlm_path", ""))
        ckpt = str(msg["ckpt"])
        t0 = time.perf_counter()
        if self._policy is None or self._ckpt != ckpt:
            _log(f"loading ckpt={_fmt_ckpt(ckpt)} device={self._device}")
            # 加载期 lerobot/torch 打印 stdout → 重定向保护协议
            real_stdout = sys.stdout
            sys.stdout = sys.stderr
            try:
                self._policy = _load_policy(ckpt, self._device, vlm_path)
            finally:
                sys.stdout = real_stdout
            self._ckpt = ckpt
            _log(f"loaded in {time.perf_counter() - t0:.1f}s")
        else:
            _log(f"reuse ckpt={_fmt_ckpt(ckpt)} (已加载)")
        # 推理频率: 覆盖训练 config 的 n_action_steps (对齐 INFER_EVERY_N)
        self._policy.config.n_action_steps = self._n_action_steps
        self._policy.reset()
        chunk = int(getattr(self._policy.config, "chunk_size", 30))
        self._send({"status": "loaded", "chunk_size": chunk})

    def _cmd_infer(self, msg: dict) -> None:
        import torch

        batch = {"observation.state": torch.from_numpy(
            np.asarray(msg["state"], np.float32)).unsqueeze(0)
            .to(self._device)}
        for i in range(self._n_cams):
            img = msg["_body"][i].astype(np.float32) / 255.0
            batch[f"observation.images.cam_{i}"] = torch.from_numpy(
                np.ascontiguousarray(img)).permute(2, 0, 1).unsqueeze(0) \
                .to(self._device)
        # SmolVLA 语言指令: 字符串, prepare_language() 内部 tokenize
        batch["task"] = self._task
        pred = self._policy.predict_action_chunk(batch)
        chunk = np.asarray(pred[0].cpu().numpy(), float)
        if chunk.ndim == 1:
            chunk = chunk[None, :]
        self._send({"action": chunk.tolist()})

    def _cmd_stop(self, msg: dict) -> None:
        self._send({"status": "stopped"})

    # ── 主循环 ───────────────────────────────────────────────────────

    def run(self) -> None:
        self._send({"status": "ready"})
        while True:
            try:
                msg = self._recv()
            except (EOFError, ValueError) as exc:
                _log(f"recv end: {exc}")
                return
            cmd = msg.get("cmd")
            try:
                if cmd == "start":
                    self._cmd_start(msg)
                elif cmd == "infer":
                    self._cmd_infer(msg)
                elif cmd == "stop":
                    self._cmd_stop(msg)
                    return
                else:
                    raise ValueError(f"unknown cmd: {cmd}")
            except Exception as exc:  # noqa: BLE001 — 协议层兜底
                _log(f"cmd {cmd} error: {exc}")
                self._send({"error": str(exc)})
                return


def main() -> None:
    SmolVLAProc().run()


if __name__ == "__main__":
    main()
