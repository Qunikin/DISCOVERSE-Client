"""ACT 推理 runner (主进程侧)。

与 SmolVLARunner 同架构 (子进程推理 + 图像订阅 + 动作队列), 差异
(对齐 act_infer.py):
  - 无语言指令 / 无 VLM (act 步骤仅传 ckpt)
  - 图像 640×480 不裁剪; chunk_size 从权重 config 读取并覆盖
    n_action_steps — 推理一次填满整 chunk, 每帧弹 1 步
  - 执行速度 = 全局 _RATIO_SPEED=1.6 (与 act 采集 collect_*.py 一致)
  - 完成判定 = 双臂动作收敛 (mean(|chunk[0][arm] - tc[arm]|) 连续
    converge_min 次 < tol 且执行时长 > min_exec_time) + 时长兜底

生命周期: start → tick → done → stop。顶层不 import lerobot/torch。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time as _time
from typing import Dict, List, Optional

import numpy as np
import yaml

from control.utils import _log, _plog, _tlog
from core.constants import IDX_GRIP_L, IDX_GRIP_R, PRELOAD_POLICY

DEFAULT_CFG_PATH = "policy/act/infer.yaml"
VENV_PYTHON = "/opt/lerobot-venv/bin/python"   # 容器内推理解释器


def _resolve_ckpt(ckpt: str) -> str:
    """定位 lerobot 检查点: 自动下探 pretrained_model 子目录。"""
    p = os.path.abspath(ckpt)
    sub = os.path.join(p, "pretrained_model")
    return sub if os.path.isdir(sub) else p


def _fmt_ckpt(path: str) -> str:
    """日志用短路径: 截取 ckpt/ 起, 去掉 pretrained_model 尾缀。"""
    s = str(path)
    idx = s.rfind("ckpt/")
    if idx >= 0:
        s = s[idx:]
    if s.endswith("/pretrained_model"):
        s = s[:-len("/pretrained_model")]
    return s


def _resize_img(img: np.ndarray, h: int, w: int) -> np.ndarray:
    """缩放图像到 h×w (订阅图 640×480 与 cfg 一致时原样返回)。"""
    ih, iw = img.shape[:2]
    if ih == h and iw == w:
        return img
    ys = np.linspace(0, ih - 1, h, dtype=int)
    xs = np.linspace(0, iw - 1, w, dtype=int)
    return img[np.ix_(ys, xs)]


def _pick_python() -> str:
    """推理解释器: ACT_PYTHON > venv (容器) > 当前进程。"""
    env = os.environ.get("ACT_PYTHON")
    if env:
        return env
    if os.path.isfile(VENV_PYTHON):
        return VENV_PYTHON
    return sys.executable


class ACTProc:
    """推理子进程封装 (spawn + 行式 JSON + 定长图像体)。"""

    def __init__(self, python_exe: Optional[str] = None,
                 script: Optional[str] = None) -> None:
        script = script or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "process.py")
        self._proc = subprocess.Popen(
            [python_exe or _pick_python(), "-u", script],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=None)   # 继承主进程 stderr → info.log
        self._stdin, self._stdout = self._proc.stdin, self._proc.stdout

    def send(self, msg: dict, body: Optional[np.ndarray] = None) -> None:
        data = json.dumps(msg).encode("utf-8") + b"\n"
        if body is not None:
            data += np.ascontiguousarray(body).tobytes()
        self._stdin.write(data)
        self._stdin.flush()

    def recv(self) -> dict:
        line = self._stdout.readline()
        if not line:
            raise EOFError("act proc exited")
        return json.loads(line.decode("utf-8"))

    def close(self) -> None:
        """发 stop 正常退出, 超时强杀。"""
        if self._proc.poll() is None:
            try:
                self.send({"cmd": "stop"})
                self._proc.wait(timeout=5.0)
            except Exception:
                self._proc.kill()
                try:
                    self._proc.wait(timeout=2.0)
                except Exception:
                    pass
        for stream in (self._stdin, self._stdout):
            try:
                stream.close()
            except Exception:
                pass

    def kill(self) -> None:
        """强制终止 (不等待)。"""
        if self._proc.poll() is None:
            try:
                self._proc.kill()
            except Exception:
                pass
        for stream in (self._stdin, self._stdout):
            try:
                stream.close()
            except Exception:
                pass

    def poll(self) -> Optional[int]:
        """子进程退出码 (None=存活)。"""
        return self._proc.poll()


class ACTRunner:
    """子进程调度 + 三路图像订阅 + 异步动作队列。

    状态: idle → running → (done/failed); 子进程跨步骤复用 (同 ckpt
    不重复 spawn)。推理线程队空时跨进程推理, 完成后整 chunk 填队;
    tick() 只弹队首写 tc — 主循环 24Hz 永不被推理阻塞。

    完成判定 (对齐 act_infer.py early-stop): 双臂动作收敛
    (mean(|chunk[0][arm] - tc[arm]|) < tol 连续 converge_min 次,
    且执行时长 > min_exec_time); 时长兜底 max_exec_time_pick/put;
    failed → 直接完成。
    """

    def __init__(self, robot, proc: Optional[ACTProc] = None) -> None:
        self._robot = robot
        self._proc = proc                    # 单测注入; 缺省 start 时 spawn
        self._proc_owned = proc is None
        self._ckpt: Optional[str] = None
        self._device = "cuda"
        self._cam_ids: List[int] = [0, 1, 2]
        self._topics: Dict[int, str] = {
            0: "/head_camera/color/image_raw",
            1: "/left_camera/color/image_raw",
            2: "/right_camera/color/image_raw",
        }
        self._img_h = 480
        self._img_w = 640
        # 每次推理执行步数; 握手后由权重 chunk_size 覆盖 (act_pick: 40)
        self._n_action_steps = 40
        self._prefetch_level = 0     # 0=队空才推理 (同步, 对齐参考)
        self._vel_factor = 1.0      # 置 1.0 防 act 残留污染速度
        self._converge_tol = 0.12    # 双臂动作收敛阈值 (rad)
        self._converge_min = 5       # 连续收敛次数 (对齐 STABLE_THRESH)
        self._min_exec_time = 3.6    # 最少执行时长 (对齐 MIN_PHASE_TIME)
        self._max_exec_time_pick = 10.0   # pick 最长执行时长
        self._max_exec_time_put = 20.0    # put 最长执行时长
        self._img_wait_timeout = 2.0
        self._is_pick = True         # 由 ckpt 路径判断 (pick vs put)
        self._frozen: Optional[np.ndarray] = None
        self._state = "idle"
        self._queue: List[np.ndarray] = []
        self._converge_cnt = 0
        self._started_at = 0.0
        self._imgs: Dict[int, np.ndarray] = {}
        self._imgs_wait_done = False
        self._subs_done = False
        self._err: Optional[str] = None
        self._lock = threading.Lock()      # 保护共享状态 (异步推理)
        self._wake = threading.Event()     # 低水位时唤醒推理线程
        self._infer_thread: Optional[threading.Thread] = None
        # 异步预加载: 后台子进程加载下一个 ckpt, start 时无缝切换
        self._preload_lock = threading.Lock()
        self._preload_proc: Optional[ACTProc] = None   # 加载中 (worker 持有)
        self._preload_target: Optional[str] = None
        self._preload_cfg: Optional[str] = None
        self._preload_params: dict = {}
        self._preloaded_proc: Optional[ACTProc] = None  # 已就绪
        self._preloaded_ckpt: Optional[str] = None
        self._preloaded_cfg: Optional[str] = None

    # ── 生命周期 ──────────────────────────────────────────────────────

    def start(self, ckpt: str, cfg_path: Optional[str] = None) -> None:
        """读配置 → spawn/复用子进程 → 订阅图像 → 加载模型 → 启动推理线程。

        握手同步阻塞 (仅步骤进入时一次); 失败抛异常 → 超时兜底推进。
        """
        self.stop()
        cfg = self._load_cfg(cfg_path)
        ckpt = _resolve_ckpt(ckpt or str(cfg.get("ckpt", "")))
        self._is_pick = "pick" in ckpt.lower()
        self._cam_ids = [int(c) for c in cfg.get("cam_ids", [0, 1, 2])]
        topics = cfg.get("cam_topics")
        if isinstance(topics, dict):
            self._topics = {int(k): str(v) for k, v in topics.items()}
        self._img_h = int(cfg.get("image_h", 480))
        self._img_w = int(cfg.get("image_w", 640))
        self._n_action_steps = int(cfg.get("n_action_steps", 40))
        self._prefetch_level = int(cfg.get("prefetch_level", 0))
        self._vel_factor = float(cfg.get("vel_factor", 1.0))
        self._converge_tol = float(cfg.get("converge_tol", 0.12))
        self._converge_min = int(cfg.get("converge_min", 5))
        self._min_exec_time = float(cfg.get("min_exec_time", 3.6))
        self._max_exec_time_pick = float(cfg.get("max_exec_time_pick", 10.0))
        self._max_exec_time_put = float(cfg.get("max_exec_time_put", 20.0))
        self._img_wait_timeout = float(cfg.get("img_wait_timeout", 2.0))
        self._device = str(cfg.get("device", "cuda"))

        robot = self._robot
        # 冻结滑台/头 = 进入时 tc 命令值 (训练时滑台/头是初始化目标值)
        self._frozen = np.asarray(robot.tc[2:5], float).copy()
        robot.hold_base_position = True
        robot.base_hold_target = np.asarray(robot.base_xy, float).copy()
        pub = getattr(robot, "pub", None)
        if pub is not None and hasattr(pub, "set_vel_factor"):
            pub.set_vel_factor(self._vel_factor)
        if pub is not None and hasattr(pub, "set_ratio_interp"):
            pub.set_ratio_interp(True)

        try:
            self._ensure_subs()
            # 预加载就绪则无缝切换; 否则取消同目标加载, 走同步 spawn
            if not self._take_preloaded(ckpt, cfg_path):
                self._cancel_preload_if(ckpt)
                if self._proc is None or (self._proc_owned
                                          and self._ckpt != ckpt):
                    self._close_proc()
                    self._proc = ACTProc()
                    self._ckpt = ckpt
                    resp = self._proc.recv()     # {"status": "ready"}
                    if resp.get("status") != "ready":
                        raise RuntimeError(f"proc init: {resp}")
            self._proc.send({
                "cmd": "start", "ckpt": ckpt, "device": self._device,
                "n_cams": len(self._cam_ids),
                "img_h": self._img_h, "img_w": self._img_w,
                "n_action_steps": self._n_action_steps,
            })
            resp = self._proc.recv()
            if resp.get("status") != "loaded":
                raise RuntimeError(f"proc load: {resp}")
            # chunk_size 从权重 config 读取, 覆盖执行步数 (不丢弃预测)
            cs = int(resp.get("chunk_size", 0) or 0)
            if cs > 0:
                self._n_action_steps = cs
            _tlog(f"[act] loaded ckpt={_fmt_ckpt(ckpt)} chunk={cs}")
        except Exception as exc:
            self._state = "failed"
            self._err = str(exc)
            _tlog(f"[WARN] act start 失败: {exc}")
            raise

        self._imgs_wait_done = False
        self._err = None
        self._started_at = _time.monotonic()
        self._state = "running"
        _plog(f"start ckpt={_fmt_ckpt(ckpt)} is_pick={self._is_pick} "
              f"n_action_steps={self._n_action_steps} "
              f"prefetch_level={self._prefetch_level}")
        self._infer_thread = threading.Thread(
            target=self._infer_loop, daemon=True, name="act-infer")
        self._infer_thread.start()
        _log(f"[act] running ckpt={_fmt_ckpt(ckpt)}")

    def stop(self) -> None:
        """停推理: 清队列/收敛状态, 停推理线程, 恢复底盘保持/速度。"""
        with self._lock:
            self._state = "idle"
            self._queue = []
            self._converge_cnt = 0
            self._err = None
            self._wake.set()
        self._join_thread()
        if self._robot is not None:
            self._robot.hold_base_position = False
            pub = getattr(self._robot, "pub", None)
            if pub is not None and hasattr(pub, "set_vel_factor"):
                pub.set_vel_factor(1.0)
            if pub is not None and hasattr(pub, "set_ratio_interp"):
                pub.set_ratio_interp(False)

    def close(self) -> None:
        """完全释放: 停推理 + 终止子进程 + 清理预加载进程。"""
        self.stop()
        self._close_proc()
        with self._preload_lock:
            self._preload_target = None
            procs = [p for p in (self._preload_proc,
                                 self._preloaded_proc) if p is not None]
            self._preload_proc = None
            self._preloaded_proc = None
            self._preloaded_ckpt = None
            self._preloaded_cfg = None
        for p in procs:
            try:
                p.kill()
            except Exception:
                pass

    def _close_proc(self) -> None:
        if self._proc is not None:
            self._proc.close()
            self._proc = None
        self._proc_owned = True
        self._ckpt = None

    def _join_thread(self) -> None:
        t = self._infer_thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        self._infer_thread = None

    # ── 异步预加载 (双缓冲子进程) ─────────────────────────────────────

    def preload(self, ckpt: str, cfg_path: Optional[str] = None) -> None:
        """异步预加载下一个 ckpt (后台子进程, 不阻塞主循环)。

        幂等: 已加载/已就绪/加载中 → 跳过; 失败仅记日志, start() 回退
        同步加载。
        """
        if not PRELOAD_POLICY:
            return
        try:
            cfg = self._load_cfg(cfg_path)
            target = _resolve_ckpt(ckpt or str(cfg.get("ckpt", "")))
        except Exception:
            return
        with self._preload_lock:
            if (target == self._ckpt or target == self._preloaded_ckpt
                    or self._preload_target is not None):
                return
            self._preload_target = target
            self._preload_cfg = cfg_path
            self._preload_params = {
                "device": str(cfg.get("device", "cuda")),
                "n_cams": len([int(c) for c in cfg.get("cam_ids", [0, 1, 2])]),
                "img_h": int(cfg.get("image_h", 480)),
                "img_w": int(cfg.get("image_w", 640)),
                "n_action_steps": int(cfg.get("n_action_steps", 40)),
            }
        threading.Thread(target=self._preload_worker, daemon=True,
                         name="act-preload").start()
        _tlog(f"[act] preload 开始 ckpt={_fmt_ckpt(target)}")

    def _preload_worker(self) -> None:
        """后台加载: spawn 子进程 + 握手 → loaded 就绪 (失败静默)。"""
        with self._preload_lock:
            ckpt = self._preload_target
            cfg_path = self._preload_cfg
            params = dict(self._preload_params)
        proc = ACTProc()
        try:
            with self._preload_lock:
                if self._preload_target != ckpt:   # 已取消
                    proc.kill()
                    return
                self._preload_proc = proc
            resp = proc.recv()
            if resp.get("status") != "ready":
                raise RuntimeError(f"proc init: {resp}")
            proc.send({
                "cmd": "start", "ckpt": ckpt, "device": params["device"],
                "n_cams": params["n_cams"],
                "img_h": params["img_h"], "img_w": params["img_w"],
                "n_action_steps": params["n_action_steps"],
            })
            resp = proc.recv()
            if resp.get("status") != "loaded":
                raise RuntimeError(f"proc load: {resp}")
            with self._preload_lock:
                if self._preload_target != ckpt:   # 已取消
                    proc.kill()
                    return
                old = self._preloaded_proc
                if old is not None and old is not proc:
                    old.kill()          # 只保留最新就绪预加载
                self._preloaded_proc = proc
                self._preloaded_ckpt = ckpt
                self._preloaded_cfg = cfg_path
                self._preload_proc = None
                self._preload_target = None
            _tlog(f"[act] preload 完成 ckpt={_fmt_ckpt(ckpt)}")
        except Exception as exc:
            _tlog(f"[WARN] act preload 失败: {exc}")
            try:
                proc.kill()
            except Exception:
                pass
            with self._preload_lock:
                if self._preload_proc is proc:
                    self._preload_proc = None
                if self._preload_target == ckpt:
                    self._preload_target = None

    def _take_preloaded(self, ckpt: str, cfg_path: Optional[str]) -> bool:
        """采用已就绪预加载进程 (无缝切换)。成功返回 True。

        采用前查 poll 存活: 等待期间死亡 → 丢弃回退同步加载。
        """
        with self._preload_lock:
            if (self._preloaded_proc is not None
                    and self._preloaded_proc.poll() is not None):
                _tlog("[WARN] act preloaded proc died, fallback to sync")
                self._preloaded_proc = None
                self._preloaded_ckpt = None
                self._preloaded_cfg = None
            if (self._preloaded_proc is not None
                    and self._preloaded_ckpt == ckpt
                    and self._preloaded_cfg == cfg_path):
                proc = self._preloaded_proc
                self._preloaded_proc = None
                self._preloaded_ckpt = None
                self._preloaded_cfg = None
            else:
                proc = None
        if proc is None:
            return False
        if self._proc is not None and self._proc is not proc:
            self._proc.close()          # 旧进程空闲秒退
        self._proc = proc
        self._proc_owned = True
        self._ckpt = ckpt
        _tlog(f"[act] use preloaded ckpt={_fmt_ckpt(ckpt)}")
        return True

    def _cancel_preload_if(self, ckpt: str) -> None:
        """取消进行中的同目标预加载 (避免双份同权重同时加载)。"""
        with self._preload_lock:
            if self._preload_target != ckpt:
                return
            self._preload_target = None
            proc = self._preload_proc
            self._preload_proc = None
        if proc is not None:
            try:
                proc.kill()
            except Exception:
                pass

    # ── 推理线程 ──────────────────────────────────────────────────────

    def _infer_loop(self) -> None:
        """队空 (≤prefetch_level) → 跨进程推理 → 整 chunk 填队。

        推理完成后计算双臂收敛 delta, 连续达标计数供 done() 判定。
        """
        while True:
            self._wake.wait(timeout=0.05)
            with self._lock:
                if self._state != "running":
                    return
                if len(self._queue) > self._prefetch_level:
                    self._wake.clear()
                    continue
            # 锁外推理 (阻塞 send/recv; tick 不受影响)
            try:
                self._wait_imgs()
                body = self._build_body()
                state = self._build_state().tolist()
                t0 = _time.monotonic()
                self._proc.send({"cmd": "infer", "state": state}, body=body)
                resp = self._proc.recv()
                infer_ms = (_time.monotonic() - t0) * 1000
                chunk = np.asarray(resp.get("action"), float)
                if chunk.ndim == 1:
                    chunk = chunk[None, :]
                _plog(f"infer done {infer_ms:.0f}ms chunk={len(chunk)}")
            except Exception as exc:
                with self._lock:
                    self._state = "failed"
                    self._err = str(exc)
                _plog(f"infer FAILED: {exc}")
                _tlog(f"[WARN] act infer 失败: {exc}")
                return
            with self._lock:
                if self._state != "running":
                    return
                # 收敛判定 (对齐 act_infer): chunk[0] 双臂 vs 当前 tc
                n = self._n_action_steps
                self._queue = [a.copy() for a in chunk[:n]]
                arm_idx = list(range(5, 11)) + list(range(12, 18))
                delta = float(np.mean(
                    np.abs(chunk[0, arm_idx]
                           - np.asarray(self._robot.tc, float)[arm_idx])))
                if delta < self._converge_tol:
                    self._converge_cnt += 1
                else:
                    self._converge_cnt = 0
                _plog(f"queue={len(self._queue)} "
                      f"converge={self._converge_cnt}/{self._converge_min} "
                      f"delta={delta:.4f}")
                self._wake.clear()
                if len(self._queue) <= self._prefetch_level:
                    _time.sleep(0.1)   # 短 chunk: 限推理频率, 防忙循环

    def _wait_imgs(self) -> None:
        """首轮推理前等三路图像就绪 (超时零图兜底, 不阻塞主循环)。"""
        if self._imgs_wait_done:
            return
        t0 = _time.monotonic()
        while _time.monotonic() - t0 < self._img_wait_timeout:
            with self._lock:
                ready = all(cid in self._imgs for cid in self._cam_ids)
            if ready:
                break
            _time.sleep(0.05)
        self._imgs_wait_done = True

    # ── 每帧驱动 (sequence.update 调用) ───────────────────────────────

    def tick(self) -> None:
        """每帧: 弹队首动作写 tc; 队空冻结机器人并唤醒推理 (永不阻塞)。"""
        with self._lock:
            if self._state != "running":
                return
            if self._queue:
                action = self._queue.pop(0)
            else:
                self._freeze_pose()
                self._wake.set()
                return
        self._apply(action)

    def _freeze_pose(self) -> None:
        """队空冻结 (锁内调用): 滑台/头用冻结值, 双臂写实测, 轮速 0。"""
        robot = self._robot
        if self._frozen is not None:
            robot.tc[2:5] = self._frozen
        robot.tc[5:11] = np.asarray(robot.larm_meas, float)
        robot.tc[12:18] = np.asarray(robot.rarm_meas, float)
        robot.tc[0:2] = 0.0

    def done(self) -> bool:
        """完成判定: 双臂动作收敛或时长兜底 (对齐 act_infer early-stop)。"""
        with self._lock:
            if self._state == "failed":
                return True
            if self._state != "running":
                return False
            elapsed = _time.monotonic() - self._started_at
            converge = self._converge_cnt >= self._converge_min
        if elapsed < self._min_exec_time:
            return False                      # 前 N 秒不判定 (防初始误判)
        if converge:
            _plog(f"done ch1 converge t={elapsed:.1f}s "
                  f"cnt={self._converge_cnt}")
            _tlog(f"[act] converge ({elapsed:.1f}s)")
            return True
        max_t = self._max_exec_time_pick if self._is_pick \
            else self._max_exec_time_put
        if elapsed > max_t:
            _plog(f"done ch2 max_exec t={elapsed:.1f}s")
            _tlog(f"[act] max exec time ({elapsed:.1f}s)")
            return True
        return False

    @property
    def error(self) -> Optional[str]:
        """最近一次失败原因。"""
        with self._lock:
            return self._err

    # ── 内部: 配置 / 图像 / 观测 / 动作 ───────────────────────────────

    def _load_cfg(self, cfg_path: Optional[str]) -> dict:
        cfg: dict = {}
        path = cfg_path or DEFAULT_CFG_PATH
        if path and os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as fp:
                loaded = yaml.safe_load(fp)
            if isinstance(loaded, dict):
                cfg = loaded
        return cfg

    def _ensure_subs(self) -> None:
        """注册三路图像订阅 (仅一次; 无 ROS 环境时跳过, 供单测注入)。"""
        if self._subs_done:
            return
        try:
            from sensor_msgs.msg import Image as ImageMsg
        except ImportError:
            self._subs_done = True
            return
        for cam_id in self._cam_ids:
            topic = self._topics.get(cam_id)
            if topic:
                self._robot.create_subscription(
                    ImageMsg, topic,
                    lambda m, c=cam_id: self._on_image(c, m), 5)
        self._subs_done = True

    def _on_image(self, cam_id: int, msg) -> None:
        """图像回调 (executor 线程): 解码缓存最新帧, 坏帧丢弃。"""
        try:
            h, w = int(msg.height), int(msg.width)
            img = np.frombuffer(msg.data, np.uint8).reshape((h, w, 3))
            if msg.encoding == "bgr8":
                img = img[:, :, ::-1]
            elif msg.encoding != "rgb8":
                return
            with self._lock:
                self._imgs[cam_id] = img
        except Exception:
            pass

    def _build_state(self) -> np.ndarray:
        """26 维 state: 19 jq + [x, y, 0] + yaw 四元数 (与训练一致)。

        与 smolvla 同构; 轮子无位置反馈 → 0; 滑台/头用冻结值;
        双臂/夹爪用实测 jpos (无反馈回退 tc 命令值)。
        """
        robot = self._robot
        tc = np.asarray(robot.tc, float)
        frozen = self._frozen if self._frozen is not None \
            else np.asarray([float(robot.slide_meas),
                             *np.asarray(robot.head_meas, float)])
        jq = np.concatenate([
            [0.0, 0.0], [float(frozen[0])],
            np.asarray(frozen[1:3], float),
            np.asarray(robot.larm_meas, float),
            [self._grip_meas(robot, "left_arm_eef_gripper_joint",
                             float(tc[IDX_GRIP_L]))],
            np.asarray(robot.rarm_meas, float),
            [self._grip_meas(robot, "right_arm_eef_gripper_joint",
                             float(tc[IDX_GRIP_R]))],
        ])
        x, y = float(robot.base_xy[0]), float(robot.base_xy[1])
        half = float(robot.base_yaw) * 0.5
        return np.concatenate(
            [jq, [x, y, 0.0], [np.cos(half), 0.0, 0.0, np.sin(half)]])

    def _grip_meas(self, robot, joint: str, fallback: float) -> float:
        """夹爪实测值 (jpos 同名关节, 0~1 归一化); 无反馈回退命令值。"""
        jpos = getattr(robot, "jpos", None)
        if jpos and joint in jpos:
            return float(jpos[joint])
        return fallback

    def _build_body(self) -> np.ndarray:
        """图像体: n_cams × img_h × img_w × 3 uint8 (缺帧零图, 不裁剪)。"""
        with self._lock:
            imgs = {cid: self._imgs.get(cid) for cid in self._cam_ids}
        frames = []
        for cam_id in self._cam_ids:
            img = imgs.get(cam_id)
            if img is None:
                img = np.zeros((self._img_h, self._img_w, 3), np.uint8)
            else:
                img = _resize_img(img, self._img_h, self._img_w)
            frames.append(img)
        return np.ascontiguousarray(np.stack(frames, axis=0))

    def _apply(self, action: np.ndarray) -> None:
        """写 tc: 锁轮速 + 冻结滑台/头部 (与 DISCOVERSE 推理一致)。"""
        robot = self._robot
        robot.tc[:] = action
        robot.tc[0:2] = 0.0
        if self._frozen is not None:
            robot.tc[2:5] = self._frozen
