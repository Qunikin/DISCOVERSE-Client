"""robot.py — 文旅搬运 ROS2 客户端 (state_sequence.yaml 全驱动)。

新架构 (与旧状态机 State 枚举/转移表完全解耦):
    任务与步骤    → state_sequence.yaml (control/sequence.py 执行)
    操控原语      → control/manipulation.py (DISCOVERSE manipulation_utils 风格)
    主循环        → trigger → enter_step → update → step_done → next
                    → MaNip.step_action (导航驱动 + 平滑发布)

感知 (YOLO) 并入 yaml 序列: perceive 步骤每帧扫描 + 锁定, 结果缓存
到 ``robot._targets``, 供后续 move_arm / move_forward / hoist 引用。
"""
from __future__ import annotations

import os
import threading
import time
import traceback

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

import control.manipulation as MaNip
from control import pathfinding as Pf
from control.arm_controller import ArmController
from control.nav_controller import NavController
from control.publishers import ActionPublisher
from control.sequence import SequenceRunner
from core.constants import CTRL_DIM, USE_AGENT, USE_WEBUI
from control.libs.mmk2_kdl import MMK2Kdl
from perception import Perception
from ros.io import RosIoMixin


class MaterialSortingClient(RosIoMixin, Node):
    """文旅搬运 ROS2 客户端, 步骤序列由 state_sequence.yaml 全权驱动。"""

    # ── 初始化 ───────────────────────────────────────────────────────────

    def __init__(self) -> None:
        super().__init__("material_sorting_client")
        self._init_motion()
        self._init_perception()
        self._init_nav()
        self._init_sequence()
        self._init_io()

    def _init_motion(self) -> None:
        """运动控制: 19 维控制向量 + IK/导航/发布器 (参数使用默认标定值)。"""
        self.tc = np.zeros(CTRL_DIM)   # 夹爪初始闭合 (0.0), 张开仅由 yaml raw_grip 驱动
        self._dt = 1.0 / 24.0
        self.arms = ArmController(MMK2Kdl(), self.tc, {})
        self.nav = NavController({}, self._dt)
        self.pub = ActionPublisher(self, self._dt)

    def _init_perception(self) -> None:
        """感知: 目标锁定模块 (perceive 步骤调用)。"""
        self.percep = Perception()

    def _init_nav(self) -> None:
        """导航运行期状态: 里程计 / 关节 / 目标。"""
        self.base_xy: np.ndarray | None = None
        self.base_yaw = 0.0
        self.base_vel: np.ndarray | None = None   # 底盘线速度 (世界系)
        self.jpos: dict | None = None
        # YOLO 节点就绪标记: 就绪前主循环暂停, 避免 perceive 触发在
        # 订阅建立前被丢弃 → 检测死等
        self._yolo_ready = False
        self._yolo_warmed = False   # 预热完成信号 (io._on_detect_ready 置位)
        self._yolo_wait_start: float | None = None
        self._yolo_proc = None       # client.py 拉起后注入 (退出保护用)
        self.held_center = None          # 夹持盒中心 (hoist 升降时同步)
        self.nav_target = None           # (x, y, yaw)
        self._lock_yaw = None            # 无导航任务时的朝向锁定
        #: lock 死区 (rad): rotate 精调 0.005 (完成判定依赖);
        #: move_forward/reverse 放宽 0.03 (与 yaw_tol 一致, 到位即达标)
        self._lock_tol = 0.005
        # 真倒车请求 (reverse 原语设置, step_action → nav.drive_reverse
        # 每帧闭环, 走满即清): {"start": 起点xy, "dist": 距离, "yaw": 保持朝向}
        self.reverse_req: dict | None = None
        self.nav_pos_tol = 0.06
        self.nav_done = True
        #: 到位段是否做 yaw 修正: rotate=True (精调 <0.005 才推进);
        #: move_forward=False (位置到位即停, 锁当前朝向, 朝向由后续步骤接管)
        self.nav_correct_yaw = True
        # 底盘位置保持 (抱取/升降时抗反作用力漂移)
        self.hold_base_position = False
        self.base_hold_target: np.ndarray | None = None
        # move_arm 笛卡尔插值轨迹 (manipulation._setup_cart 设置, 每帧推进)
        self.cart_traj: dict | None = None
        # agent 中断稳住阶段: 保持 pub 启用 (rotate 锁朝向 + lock_yaw 纠偏)
        # 直到下一条指令; 置位期间 all_done 分支不 disable (disable 后零发布
        # → 锁朝向命令发不出去 → 底盘漂移)
        self._agent_holding = False

    def _init_sequence(self) -> None:
        """步骤序列: 加载 yaml + 注册场地/指令函数 (control/pathfinding.py)。"""
        self._debug = os.environ.get("DISC_DEBUG", "0") == "1"
        if self._debug:
            MaNip.set_debug(True)
            # 动作日志 → 日志文件 (终端仅输出 taskN stepM, 2026-08-04 重构);
            # 策略推理日志独立 policy.log (与 manip.log 平行)
            log_dir = os.environ.get("MANIP_LOG_DIR", "logs")
            MaNip.setup_log_file(log_dir)
            MaNip.setup_policy_log_file(log_dir)
        self._targets: dict = {}

        # ── 裁判指令 (io._on_instruction 填充; agent 模式不订阅/不使用) ──
        self._instructions = None        # 指令任务数组 (None=未收到, 待机)
        self._last_instr_raw = None      # 去重: 最近一次原始指令串

        # yaml 表达式注册 (场地/指令函数, 见 control/pathfinding.py)
        Pf.register(self)

        if USE_AGENT:
            self._init_agent_controller()
        if USE_WEBUI:
            self._init_webui()
        self._seq = SequenceRunner(self)
        if USE_AGENT:
            # 占位序列仅供构造成功; 启动即清空 → 停车等待首条终端指令
            self._seq.abort()
        self.get_logger().info(
            f"sequence loaded: {len(self._seq.tasks)} tasks, "
            f"{sum(len(t) for t in self._seq.tasks)} steps")
        if USE_AGENT:
            self.get_logger().info(
                "agent mode: waiting for terminal instruction ...")
        else:
            self.get_logger().info(
                "waiting for /material/instruction ...")

    def _init_agent_controller(self) -> None:
        """agent 模式: 启动输入线程 + 渲染默认占位序列 (taskE)。

        占位序列保证 SequenceRunner 构造成功 (启动时 state_sequence_agent.yaml
        必须存在); 首条终端指令到达后由 _agent_tick 渲染覆盖写 + reload。
        """
        from agent import config as agent_config
        from agent import controller as agent_controller
        from agent import renderer as agent_renderer

        # 启动前渲染默认占位 (taskE 返回结束区, 无参数), 失败即启动失败
        try:
            agent_renderer.render_multi(
                [{"template": "taskE", "params": {}}],
                agent_config.TASK_DIR, agent_config.OUTPUT_YAML)
        except Exception as exc:
            self.get_logger().error(f"agent 占位渲染失败: {exc}")
            raise
        self._agent_controller = agent_controller.AgentController(
            out_path=agent_config.OUTPUT_YAML, task_dir=agent_config.TASK_DIR,
            input_mode="webui" if USE_WEBUI else "stdin")
        self._agent_controller.start()

    def _init_webui(self) -> None:
        """webui 模式: 启动 WebUI 中枢 (图像订阅/日志 tail) + uvicorn 线程。

        内嵌 client.py 进程 (daemon 线程), 不创建独立 rclpy 节点;
        失败仅告警不阻断主流程 (日志/状态机不受影响)。
        """
        try:
            from frontend.webui.hub import WebUiHub
            from frontend.webui.server import create_app
            import uvicorn
            from core.constants import WEBUI_HOST, WEBUI_PORT
        except Exception as exc:  # 依赖缺失 → 禁用 webui
            self.get_logger().error(f"webui 初始化失败 (依赖缺失?): {exc}")
            return

        hub = WebUiHub(self, getattr(self, "_agent_controller", None))
        self._webui_hub = hub
        hub.start()
        app = create_app(hub)
        t = threading.Thread(
            target=uvicorn.run,
            kwargs=dict(app=app, host=WEBUI_HOST, port=WEBUI_PORT,
                        log_level="warning", access_log=False),
            daemon=True, name="webui-server")
        t.start()
        self.get_logger().info(
            f"webui server: http://{WEBUI_HOST}:{WEBUI_PORT} "
            f"(agent={'on' if USE_AGENT else 'off'})")

    def _init_io(self) -> None:
        """ROS IO: 订阅 + 检测触发发布器 + 24 Hz 主循环定时器。"""
        self._setup_subscribers()
        # YOLO 检测触发 (manipulation.detect_tick 每帧驱动; perceive 高频)
        self.detect_trig_pub = self.create_publisher(
            String, "/material/detect_trigger", 10)
        self.timer = self.create_timer(self._dt, self._tick)
        self._last_log_t = 0.0
        self.get_logger().info("ready")

    # ── 只读属性 / 工具 ──────────────────────────────────────────────────

    @property
    def larm_meas(self) -> np.ndarray:
        """左臂 6 关节实测值 (无反馈时回退到目标值)。"""
        if self.jpos is None:
            return self.tc[5:11].copy()
        return np.array([self.jpos.get(f"left_arm_joint{i+1}", float(self.tc[5 + i]))
                         for i in range(6)])

    @property
    def rarm_meas(self) -> np.ndarray:
        """右臂 6 关节实测值 (无反馈时回退到目标值)。"""
        if self.jpos is None:
            return self.tc[12:18].copy()
        return np.array([self.jpos.get(f"right_arm_joint{i+1}", float(self.tc[12 + i]))
                         for i in range(6)])

    @property
    def slide_meas(self) -> float:
        """滑台实测值 (无反馈时回退到目标值)。"""
        if self.jpos is None:
            return float(self.tc[2])
        return float(self.jpos.get("slide_joint", float(self.tc[2])))

    @property
    def head_meas(self) -> np.ndarray:
        """头部 [yaw, pitch] 实测值 (无反馈时回退到目标值)。

        供 arms_done 到位判定使用 (对齐官方 checkActionDone head 分支)。
        """
        if self.jpos is None:
            return np.array([float(self.tc[3]), float(self.tc[4])])
        return np.array([
            float(self.jpos.get("head_yaw_joint", float(self.tc[3]))),
            float(self.jpos.get("head_pitch_joint", float(self.tc[4]))),
        ])

    @property
    def arm_vel(self) -> np.ndarray:
        """双臂 12 关节实测速度 (jpos_vel 无反馈时回退全零)。"""
        if getattr(self, "jpos_vel", None) is None:
            return np.zeros(12)
        out = []
        for prefix in ("left_arm_joint", "right_arm_joint"):
            for i in range(1, 7):
                out.append(self.jpos_vel.get(f"{prefix}{i}", 0.0))
        return np.asarray(out, float)

    # ── 主循环 ──────────────────────────────────────────────────────────

    def _check_yolo_ready(self) -> None:
        """YOLO 节点就绪检查 (非阻塞): 发布者出现 + 预热完成才放行。

        YOLO 模型加载 ~10s + 首次推理冷启动 ~3.2s; 就绪前主循环停车
        (不发布 perceive 触发), 否则触发消息在订阅建立前被丢弃 / 预热
        期间 perceive 干等。预热完成信号 /material/detect_ready 由
        box_detect 发布, io._on_detect_ready 置位 _yolo_warmed。

        兜底: 子进程异常退出 / 30s 超时 → 告警放行; 测试桩无查询
        能力 → 直接放行。
        """
        if self._yolo_ready:
            return
        proc = self._yolo_proc
        if proc is not None and proc.poll() is not None:
            self.get_logger().error("YOLO node exited, check yolo.log")
            self._yolo_ready = True
            return
        if self._yolo_wait_start is None:
            self._yolo_wait_start = time.monotonic()
        elif time.monotonic() - self._yolo_wait_start > 30.0:
            self.get_logger().warn("YOLO ready timeout, continuing")
            self._yolo_ready = True
            return
        try:
            count = self.get_publisher_count("/material/detections")
        except AttributeError:
            try:
                count = self.count_publishers("/material/detections")
            except AttributeError:
                self._yolo_ready = True      # 测试桩无查询能力 → 放行
                return
        if count >= 1 and self._yolo_warmed:
            self._yolo_ready = True
            self.get_logger().info("YOLO node ready (warmed)")

    def _tick(self) -> None:
        """24 Hz 主循环: 等 YOLO 就绪 → 指令/序列驱动 → 每帧动作管线。"""
        if not self._yolo_ready:
            self._check_yolo_ready()
            return
        if self.base_xy is None or self.jpos is None:
            return

        if USE_AGENT:
            self._agent_tick()
            return

        if self._instructions is None:
            # 未收到 /material/instruction: 原地停车等待
            self.nav.set_target(0.0, 0.0)
            MaNip.step_action(self)
            return

        if self._seq.all_done:
            # 全部完成: 原地停车 + 禁用发布 (收尾期零动作, 保持最后姿态)
            self.nav.set_target(0.0, 0.0)
            self.pub.disable()
            MaNip.step_action(self)
            return

        if self._seq.trigger():
            self._seq.enter_step()
        self._seq.update()
        if self._seq.step_done():
            self._seq.next()
            if self._seq.all_done:
                # 终端输出与 yaml 键对齐 (task0 起始)
                print(f"task{len(self._seq.tasks) - 1} done — all tasks complete")

        MaNip.step_action(self)

        now = self._now()
        # 反馈跟踪 → 日志文件 (每 5s; lerr/rerr = 实测与目标差, slide_meas =
        # 真机滑台; 持续 >0.05 不收敛 → 目标不可达/反馈失效)
        if now - self._last_log_t > 5.0:
            s = self._seq.current
            lerr = float(np.max(np.abs(self.larm_meas - self.tc[5:11])))
            rerr = float(np.max(np.abs(self.rarm_meas - self.tc[12:18])))
            MaNip._log(
                f"task{self._seq.task_idx} step{self._seq.step_idx} "
                f"track xy=({self.base_xy[0]:.2f},{self.base_xy[1]:.2f}) "
                f"yaw={self.base_yaw:.2f} slide={self.slide_meas:.3f}"
                f" lerr={lerr:.3f} rerr={rerr:.3f}")
            self._last_log_t = now

    # ── agent 模式 (USE_AGENT=1): 本地终端指令驱动, 多轮循环 ────────────

    def _agent_tick(self) -> None:
        """agent 模式每帧: 中断检测 → 任务门控 → 序列驱动 → 中断监听。

        多轮循环: IDLE(停车等待) → 终端指令渲染 → reload 执行 →
        all_done 停车 → 回 IDLE 等待下一条指令。中断 → abort + 锁朝向。
        """
        ctrl = self._agent_controller

        # 1. 中断请求 → 清空剩余任务 + 原地锁当前朝向 (稳住底盘) + 回 IDLE
        if ctrl.interrupt_requested():
            self._seq.abort()
            self._hold_heading()
            self._agent_holding = True   # 稳住阶段: 保持发布锁朝向
            ctrl.notify_done()
            print("[agent] 已中断: 剩余任务取消, 底盘稳住, 等待新指令", flush=True)
            return

        # 2. 新任务已渲染 → reload (读最新 state_sequence_agent.yaml) + 清缓存
        if ctrl.task_pending():
            self._agent_holding = False  # 新任务 → 退出稳住阶段
            try:
                self._seq.reload()
            except Exception as exc:  # 渲染层已预校验, 失败仅提示
                print(f"[agent] 任务加载失败: {exc}", flush=True)
                ctrl.notify_done()
                return
            self._targets.clear()
            MaNip.perceive_reset(self)
            self.pub.enable()
            ctrl.notify_loaded()
            print(f"[agent] 任务已加载: {len(self._seq.tasks)} 个", flush=True)
            return

        # 3. 序列驱动 (与状态机模式同构)
        if self._seq.all_done:
            if self._agent_holding:
                # 中断稳住: 保持发布, 持续驱动 rotate 锁朝向 +
                # lock_yaw 纠偏 (不 disable, 否则命令发不出去底盘漂移)
                MaNip.step_action(self)
                return
            # 全部完成/中断后: 原地停车 + 禁用发布, 等待下一条指令
            self.nav.set_target(0.0, 0.0)
            self.pub.disable()
            MaNip.step_action(self)
            # 执行完毕通知 controller 回 IDLE (幂等)
            if ctrl.state == "running":
                ctrl.notify_done()
                print("[agent] 任务执行完毕, 等待下一条指令", flush=True)
            return

        if self._seq.trigger():
            self._seq.enter_step()
        self._seq.update()
        if self._seq.step_done():
            self._seq.next()
            if self._seq.all_done:
                print("task done — all tasks complete", flush=True)

        # 4. 中断监听轮询 (pynput 全局键 / stdin 关键字), 非阻塞
        ctrl.poll_interrupt()

        MaNip.step_action(self)

    def _hold_heading(self) -> None:
        """中断后稳住底盘: 原地旋转锁定当前朝向 (rotate 到位后 lock_yaw)。

        目标点取当前朝向前方 1m (世界系) → 期望 yaw ≈ 当前朝向,
        旋转量接近 0, 到位即锁 yaw, 底盘不再漂移。
        """
        if self.base_xy is None:
            return
        fx = self.base_xy[0] + float(np.cos(self.base_yaw))
        fy = self.base_xy[1] + float(np.sin(self.base_yaw))
        MaNip.rotate(self, target=None, offset=(fx, fy))


def main() -> None:
    """独立运行入口 (仅调试用; 正常入口为 client.py)。"""
    rclpy.init()
    node = MaterialSortingClient()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception:
        traceback.print_exc()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
