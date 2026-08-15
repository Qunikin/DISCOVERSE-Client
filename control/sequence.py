"""sequence.py — state_sequence.yaml 驱动的步骤序列执行器。

主循环调用模式 (robot.py):

    if seq.trigger():          # 新步骤首帧
        seq.enter_step()       # 解析条目 → 调用 MaNip 函数
    seq.update()               # 每帧 (perceive 持续扫描 / move_arm 重试)
    if seq.step_done():
        seq.next()             # 完成 → 推进
    MaNip.step_action(robot)   # 每帧动作管线

yaml 条目字段见 state_sequence.yaml 头部说明。
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import yaml

from core.constants import SEQUENCE, TASK_TIMEOUT, PRELOAD_POLICY
import control.manipulation as MaNip

#: 默认序列文件 (由 core.constants.SEQUENCE 统一控制, 部署 cwd 为 /workspace/baseline)
DEFAULT_SEQUENCE_PATH = SEQUENCE

#: 步骤类型 → (MaNip 函数, 允许字段集)
_STEP_FUNCS = {
    "move_arm":         (MaNip.move_arm, {"target", "raw_off", "raw_grip",
                                          "raw_rot", "side"}),
    "move_dualarm":     (MaNip.move_dualarm, {"target", "raw_off", "raw_grip",
                                              "raw_rot"}),
    "hoist":            (MaNip.hoist, {"target", "offset_z", "head_pitch"}),
    "lower":            (MaNip.lower, set()),
    "raise_head_slide": (MaNip.raise_head_slide, set()),
    "arm_reset":        (MaNip.arm_reset, set()),
    "rotate":           (MaNip.rotate, {"target", "offset", "speed"}),
    "move_forward":     (MaNip.move_forward, {"target", "offset", "speed",
                                              "yaw"}),
    "reverse":          (MaNip.reverse, {"dist"}),
    "perceive":         (MaNip.perceive, {"target", "color"}),
    # 策略推理 (smolvla/act): 真逻辑在 enter_step/update/step_done 分支,
    # runner 懒加载 lerobot — 旧镜像无 lerobot 时 start 失败 + 超时兜底
    "smolvla":          (None, {"ckpt", "task", "cfg"}),
    "act":              (None, {"ckpt", "cfg"}),
}

#: perceive 步骤 (每帧持续调用)
_PERCEIVE = "perceive"

#: smolvla 步骤 (策略推理, runner 懒加载)
_SMOLVLA = "smolvla"

#: act 步骤 (ACT 策略推理, runner 懒加载)
_ACT = "act"


@dataclass
class Step:
    """单个序列步骤。"""
    manip: str
    entry: dict                       # yaml 原始条目 (字段值在进入时求值)
    settle: float = 0.0
    timeout: float = TASK_TIMEOUT
    # 运行期状态
    t0: float = 0.0
    perceive_args: dict = field(default_factory=dict)
    arm_kwargs: dict = field(default_factory=dict)
    retry_cnt: int = 0
    arm_solved: bool = False   # move_arm IK 已求解成功 (成功后不再重算, 防颤抖)


def _resolve(robot, value):
    """字段值求值: 数字/列表原样; 字符串尝试 eval (表达式), 失败按字面量。

    列表递归求值 (支持 ``raw_rot: [pi/4+pi/2, 0, pi/2+pi/4]`` 这类
    元素级表达式)。注意: yaml 表达式在启动时执行, yaml 必须可信
    (通用 eval, 用户选定)。
    """
    if isinstance(value, str):
        try:
            return eval(value, {"robot": robot, "np": np,
                                "math": math, "pi": math.pi,
                                **MaNip.EVAL_REGISTRY},
                        {})
        except Exception:
            return value
    if isinstance(value, (list, tuple)):
        return type(value)(_resolve(robot, v) for v in value)
    return value


class SequenceRunner:
    """按 state_sequence.yaml 逐步执行任务序列。"""

    def __init__(self, robot, path: Optional[str] = None) -> None:
        self.robot = robot
        self.path = path or DEFAULT_SEQUENCE_PATH
        self._load(self.path)
        # 启动即预加载第一个 policy 步骤权重 (不阻塞状态机)
        self._preload_next_policy()

    def _load(self, path: str) -> None:
        """读 yaml 并构建任务/步骤列表 (构造与 reload 共用)。"""
        with open(path, "r", encoding="utf-8") as fp:
            data = yaml.safe_load(fp) or {}

        self.tasks: List[List[Step]] = []
        # task 键按数字排序 (task0/task1/.../task10), 非数字键按字典序
        for tkey in sorted(data,
                           key=lambda k: int(k[4:]) if str(k).startswith("task")
                           and k[4:].isdigit() else str(k)):
            steps = []
            for skey in sorted(data[tkey],
                               key=lambda k: int(k) if str(k).isdigit() else str(k)):
                entry = data[tkey][skey]
                if not isinstance(entry, dict) or "manip" not in entry:
                    raise ValueError(
                        f"state_sequence: {tkey}[{skey}] 缺少 manip 字段")
                steps.append(self._make_step(entry))
            if steps:
                self.tasks.append(steps)

        if not self.tasks:
            raise ValueError(f"{path} 未定义任何任务")
        self.task_idx = 0
        self.step_idx = 0
        self.new_step = True
        self._step_cnt = 0
        self._last_log = 0.0

    # ── 运行期重载 / 中断 (agent 多轮任务 / 中断用) ───────────────────

    def reload(self, path: Optional[str] = None) -> None:
        """重新加载 yaml (默认同一路径) 并重置运行态。

        agent 每轮新指令渲染覆盖写 state_sequence_agent.yaml 后调用,
        从 task0 重新开始执行 (多轮连续对话)。加载失败保持原序列不变。
        """
        new_path = path or self.path
        old_tasks = self.tasks
        old_state = (self.task_idx, self.step_idx, self.new_step)
        try:
            self._load(new_path)
        except Exception:
            # 回滚: 保持原任务与运行态 (调用方捕获后提示重输)
            self.tasks = old_tasks
            self.task_idx, self.step_idx, self.new_step = old_state
            raise
        self.path = new_path
        self._preload_next_policy()

    def abort(self) -> None:
        """清空剩余任务 → all_done=True (中断: 机器人停下等待新指令)。"""
        self.tasks = []
        self.task_idx = 0
        self.step_idx = 0
        self.new_step = True

    # ── 构造 ────────────────────────────────────────────────────────────

    def _make_step(self, entry: dict) -> Step:
        manip = str(entry["manip"])
        if manip not in _STEP_FUNCS:
            raise ValueError(f"state_sequence: 未知 manip '{manip}'")
        _, allowed = _STEP_FUNCS[manip]
        unknown = set(entry) - allowed - {"manip", "settle", "timeout"}
        if unknown:
            raise ValueError(f"state_sequence: manip '{manip}' 不支持的字段 {unknown}")
        return Step(
            manip=manip,
            entry=entry,
            settle=float(entry.get("settle", 0.0)),
            timeout=float(entry.get("timeout", TASK_TIMEOUT)),
        )

    # ── 运行期驱动 ──────────────────────────────────────────────────────

    @property
    def current(self) -> Step:
        return self.tasks[self.task_idx][self.step_idx]

    @property
    def all_done(self) -> bool:
        return self.task_idx >= len(self.tasks)

    def trigger(self) -> bool:
        """新步骤首帧返回 True (SimpleStateMachine 风格)。"""
        if self.new_step:
            self.new_step = False
            self.current.t0 = time.monotonic()
            self._step_cnt = 0
            return True
        return False

    def update(self) -> None:
        """每帧: 计数 + perceive 持续扫描 + move_arm 失败重试 + 检测触发。"""
        self._step_cnt += 1
        if self.all_done:
            return
        s = self.current
        if s.manip == _PERCEIVE:
            args = self._perceive_args()
            MaNip.perceive(self.robot,
                           target_name=args["target"],
                           color=args.get("color", ""))
        elif s.manip == _SMOLVLA:
            self._smolvla_tick()
        elif s.manip == _ACT:
            self._act_tick()
        elif s.manip in ("move_arm", "move_dualarm"):
            # IK 可能在导航未到位/姿态未稳定时无解 → 每帧重试。
            # 成功后锁定目标不再重算: 避免每帧重解 IK 导致目标振荡
            # (语义: 每步仅求解一次)。
            self._retry_arm(s)
        # YOLO 检测触发: perceive 高频; smolvla/act 0.25s 节流
        # (不与推理子进程抢 GPU); 其他低频保活
        MaNip.detect_tick(
            self.robot,
            high_rate=(s.manip == _PERCEIVE),
            period=(0.25 if s.manip in (_SMOLVLA, _ACT) else None))

    def _retry_arm(self, s: Step) -> None:
        """move_arm 步骤每帧重试 IK, 成功即锁定 (防目标振荡)。

        锁定后每帧推进笛卡尔轨迹 (位置直线 + 姿态 slerp, 夹爪指向
        单调对准 — 消除"先内收再到达")。
        """
        if s.arm_solved:
            MaNip.update_cartesian(self.robot)
            return
        kwargs = self._arm_kwargs()
        func = MaNip.move_dualarm if s.manip == "move_dualarm" \
            else MaNip.move_arm
        if func(self.robot, **kwargs):
            s.arm_solved = True
        else:
            s.retry_cnt += 1
            if s.retry_cnt > 300:      # ~12.5s 连续失败, 允许超时兜底
                self._log(f"move_arm 持续 IK 失败 {s.retry_cnt} 次")

    def next(self) -> None:
        """推进到下一步; 当前任务完成则进入下一任务。

        离开 smolvla/act 步骤时停止推理 (恢复底盘保持), 防跨步骤串扰。
        """
        if self.current.manip == _SMOLVLA:
            self._smolvla_stop()
        elif self.current.manip == _ACT:
            self._act_stop()
        self.new_step = True
        if self.step_idx + 1 < len(self.tasks[self.task_idx]):
            self.step_idx += 1
        else:
            self.task_idx += 1
            self.step_idx = 0
        # 前一个权重用完即预加载下一个 (幂等)
        self._preload_next_policy()

    def enter_step(self) -> None:
        """进入当前步骤: 求值字段 → 调用对应 MaNip 函数 (仅一次)。

        move_arm / move_dualarm 除外: 由 update() 每帧重试驱动
        (IK 可能在导航未到位时无解)。终端输出 taskN stepM <manip>。
        """
        s = self.current
        # 终端输出与 yaml 键对齐: task0/step0 起始
        print(f"task{self.task_idx} step{self.step_idx} {s.manip}",
              flush=True)
        func, allowed = _STEP_FUNCS[s.manip]
        kwargs = {}
        for k in allowed:
            if k in s.entry:
                kwargs[k] = _resolve(self.robot, s.entry[k])
        if s.manip in (_PERCEIVE, "move_arm", "move_dualarm"):
            # perceive 由 update() 每帧调用; move_arm 由 update() 重试
            if s.manip == _PERCEIVE:
                s.perceive_args = kwargs
                # 进入即重置扫描状态 + 清空检测缓冲 (任务间样本过期)
                MaNip.perceive_reset(self.robot)
            return
        if s.manip == _SMOLVLA:
            # 策略推理: 懒加载 runner, 失败记日志 (超时兜底推进),
            # 不阻塞纯状态机 (旧镜像无 lerobot)。
            self._smolvla_enter(kwargs)
            return
        if s.manip == _ACT:
            # ACT 策略推理 (无语言指令/物理判定, 仅 ckpt+cfg)
            self._act_enter(kwargs)
            return
        func(self.robot, **kwargs)
        self._log_step(kwargs)

    def _arm_kwargs(self) -> dict:
        """move_arm 步骤参数 (缓存求值结果, 避免每帧重复 eval)。"""
        if not self.current.arm_kwargs:
            s = self.current
            _, allowed = _STEP_FUNCS[s.manip]
            self.current.arm_kwargs = {
                k: _resolve(self.robot, s.entry[k])
                for k in allowed if k in s.entry}
        return self.current.arm_kwargs

    def _perceive_args(self) -> dict:
        if not self.current.perceive_args:
            s = self.current
            self.current.perceive_args = {
                k: _resolve(self.robot, s.entry[k])
                for k in ("target", "color") if k in s.entry}
        return self.current.perceive_args

    # ── smolvla 策略推理步骤 ────────────────────────────────────────

    def _smolvla_runner(self):
        """懒加载 runner (缓存复用; 顶层不 import lerobot)。"""
        runner = getattr(self, "_smolvla_runner_inst", None)
        if runner is None:
            from policy.smolvla.policy import SmolVLARunner
            runner = SmolVLARunner(self.robot)
            self._smolvla_runner_inst = runner
        return runner

    def _smolvla_enter(self, kwargs: dict) -> None:
        """进入 smolvla 步骤: 启动推理 (字段已求值)。

        start 失败 (旧镜像无 lerobot / ckpt 缺失) → 记日志,
        由步骤超时兜底推进, 不阻塞纯状态机。
        """
        try:
            self._smolvla_runner().start(
                ckpt=kwargs.get("ckpt") or "",
                task=kwargs.get("task") or "",
                cfg_path=kwargs.get("cfg"),
            )
            self._log_step(kwargs)
        except Exception as exc:
            self._log(f"smolvla start 失败: {exc} (超时兜底推进)")
            MaNip._tlog(f"[WARN] smolvla start 失败: {exc}")
            MaNip._plog(f"start FAILED: {exc}")

    def _smolvla_tick(self) -> None:
        """每帧驱动推理 (runner 内部状态机: idle/failed 空转)。"""
        self._smolvla_runner().tick()

    def _smolvla_done(self) -> bool:
        """完成判定: 执行末端收敛 / 时长兜底。"""
        done = self._smolvla_runner().done()
        if done:
            MaNip._plog(f"step_done=True (t={time.monotonic():.1f})")
        return done

    def _smolvla_stop(self) -> None:
        """离开步骤: 停止推理 (恢复底盘保持), 防跨步骤串扰。"""
        runner = getattr(self, "_smolvla_runner_inst", None)
        if runner is not None:
            runner.stop()

    # ── act 策略推理步骤 ────────────────────────────────────────────

    def _act_runner(self):
        """懒加载 runner (缓存复用; 顶层不 import lerobot)。"""
        runner = getattr(self, "_act_runner_inst", None)
        if runner is None:
            from policy.act.policy import ACTRunner
            runner = ACTRunner(self.robot)
            self._act_runner_inst = runner
        return runner

    def _act_enter(self, kwargs: dict) -> None:
        """进入 act 步骤: 启动推理 (字段已求值)。

        start 失败 (旧镜像无 lerobot / ckpt 缺失, 如 act_put 未训练)
        → 记日志, 由步骤超时兜底推进, 不阻塞纯状态机。
        """
        try:
            self._act_runner().start(
                ckpt=kwargs.get("ckpt") or "",
                cfg_path=kwargs.get("cfg"),
            )
            self._log_step(kwargs)
        except Exception as exc:
            self._log(f"act start 失败: {exc} (超时兜底推进)")
            MaNip._tlog(f"[WARN] act start 失败: {exc}")
            MaNip._plog(f"start FAILED: {exc}")

    def _act_tick(self) -> None:
        """每帧驱动推理 (runner 内部状态机: idle/failed 空转)。"""
        self._act_runner().tick()

    def _act_done(self) -> bool:
        """完成判定: 双臂动作收敛 / 时长兜底。"""
        done = self._act_runner().done()
        if done:
            MaNip._plog(f"step_done=True (t={time.monotonic():.1f})")
        return done

    def _act_stop(self) -> None:
        """离开步骤: 停止推理 (恢复底盘保持), 防跨步骤串扰。"""
        runner = getattr(self, "_act_runner_inst", None)
        if runner is not None:
            runner.stop()

    # ── policy 权重异步预加载 ─────────────────────────────────────────

    def _preload_next_policy(self) -> None:
        """预加载下一个 policy 步骤权重 (后台子进程, 不阻塞状态机)。

        从当前位置向后找第一个 smolvla/act 步骤调 runner.preload()
        (内部幂等); 失败只记日志, 不影响推进。
        """
        if not PRELOAD_POLICY:
            return
        for t in range(self.task_idx, len(self.tasks)):
            steps = self.tasks[t]
            # 当前任务从当前步骤起 (已推进到 policy 步骤本身则幂等跳过)
            start = self.step_idx if t == self.task_idx else 0
            for s in steps[start:]:
                if s.manip not in (_SMOLVLA, _ACT):
                    continue
                entry = s.entry
                ckpt = entry.get("ckpt")
                if not ckpt:
                    continue
                try:
                    if s.manip == _SMOLVLA:
                        runner = self._smolvla_runner()
                        if hasattr(runner, "preload"):
                            runner.preload(ckpt=str(ckpt),
                                           task=str(entry.get("task", "")),
                                           cfg_path=entry.get("cfg"))
                    else:
                        runner = self._act_runner()
                        if hasattr(runner, "preload"):
                            runner.preload(ckpt=str(ckpt),
                                           cfg_path=entry.get("cfg"))
                except Exception as exc:
                    self._log(f"preload 失败: {exc}")
                return          # 每次只预加载最近目标

    # ── 完成判定 ────────────────────────────────────────────────────────

    def step_done(self) -> bool:
        """当前步骤是否完成: 动作收敛 + settle 延时, 超时强制推进。"""
        s = self.current
        now = time.monotonic()
        if now - s.t0 > s.timeout:
            self._log(f"TIMEOUT {s.timeout:.0f}s, skip")
            MaNip._tlog(f"[WARN] timeout {s.timeout:.0f}s, skip")
            return True

        if s.manip == _PERCEIVE:
            tgt = self._perceive_args().get("target")
            done = tgt in getattr(self.robot, "_targets", {})
        elif s.manip == _SMOLVLA:
            done = self._smolvla_done()
        elif s.manip == _ACT:
            done = self._act_done()
        elif s.manip in ("move_arm", "move_dualarm") and not s.arm_solved:
            # IK 未求解成功: 不算完成 (否则首帧失败会误判完成 → 空跑步骤)
            return False
        elif s.manip == "rotate":
            # 原地旋转: nav_done 后还需 yaw 真正收敛到期望值。
            # drive_to 的 yaw_tol=0.03 会让接近目标时第一帧即判到位 →
            # 盒子朝向偏几度; 收紧到死区级 0.005 (nav_target 清空后由
            # step_action 的 _lock_yaw 纠偏继续微转, 真正对准再推进)。
            done = bool(getattr(self.robot, "nav_done", False))
            if done:
                lock = getattr(self.robot, "_lock_yaw", None)
                yaw = getattr(self.robot, "base_yaw", None)
                if lock is not None and yaw is not None:
                    done = abs(MaNip._wrap(lock - yaw)) < 0.005
        elif s.manip in ("move_forward", "reverse"):
            # 导航步骤: 只判底盘到位 (nav_done), 不检查双臂收敛。
            # 双臂在导航加减速惯性下被推离抱取姿态是正常物理 (lerr 可达
            # 0.1+ rad); 由后续 move_arm 步骤重新求解拉回, 无需阻塞。
            done = bool(getattr(self.robot, "nav_done", False))
        elif s.manip in ("hoist", "lower", "raise_head_slide"):
            # 纯滑台/头步骤: 只查滑台+头部收敛, 跳过双臂误差检查。
            # 抱取箱子后双臂被重力/惯性推离目标 (lerr 0.05~0.1) 是正常
            # 物理, 用 actions_done 会让纯滑台步骤卡满超时; 双臂姿态由
            # 后续 move_arm 步骤重新 IK 求解拉回。
            done = bool(self.robot.pub.slide_head_done(
                self.robot.tc, self.robot))
        else:
            done = MaNip.actions_done(self.robot)
        if not done:
            return False
        # 步骤完成: 终端一行 + 文件摘要
        if getattr(self.robot, "_debug", False):
            MaNip._tlog(f"done {now - s.t0:.2f}s")
            self._log(f"done {s.manip} in {now - s.t0:.2f}s"
                      f" (ik_solved={s.arm_solved}, retry={s.retry_cnt})")
        return now - s.t0 >= s.settle

    # ── 日志 (动作细节 → 日志文件; 终端仅 taskN stepM) ───────────────────

    def _log_step(self, kwargs: dict) -> None:
        """步骤进入摘要 (与终端 taskN stepM 对应, 含参数详情)。"""
        if not getattr(self.robot, "_debug", False):
            return
        now = time.monotonic()
        if now - self._last_log < 0.5:
            return
        self._last_log = now
        MaNip._log(f"task{self.task_idx} step{self.step_idx} "
                   f"{self.current.manip} {kwargs}")

    def _log(self, msg: str) -> None:
        if getattr(self.robot, "_debug", False):
            MaNip._log(f"task{self.task_idx} step{self.step_idx} {msg}")
