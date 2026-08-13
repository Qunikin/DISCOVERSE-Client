"""nav_controller.py — 底盘导航控制。

参数来源: YAML ``nav`` 段 (PID 增益/速度/加速度限制)。
提供: ``drive_to`` 正向 PID 导航 / ``drive_reverse`` 真倒车。
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from core.constants import SPEED

#: 导航目标: (x, y, yaw)
NavTarget = Tuple[float, float, float]

#: 倒车线速度 (m/s, 负=后退; drive_reverse 用), 乘全局速度系数 SPEED
REVERSE_LIN = 0.30 * SPEED

#: 角速度阻尼系数 (PD 的 D 项)。乘 sqrt(SPEED) 保持阻尼比恒定
#: (Kp∝SPEED 时 ζ∝Kd/√Kp, 高速才不震荡)
KD_YAW = 0.35


def _derive_cruise_speed(speed: float = SPEED, d_ref: float = 20.0
                         ) -> Tuple[float, float]:
    """推导直线巡航速度与配套加速度 (返回 (v, lin_acc))。

    ramp 加减速使实际平均速度低于名义巡航 (0.45×speed), 为让典型行程
    d_ref 内平均速度等于名义值: d_ref/v + v/a = d_ref/V_nom, 取正根。
    判别式 ≤0 (speed ≳ 19.6) 时回退不补偿。
    """
    v_nom = 0.45 * speed
    acc = 0.8 * speed
    disc = 1.0 - 4.0 * v_nom * v_nom / (acc * d_ref)
    if disc <= 0.0:
        return v_nom, acc
    v = (acc * d_ref / (2.0 * v_nom)) * (1.0 - math.sqrt(disc))
    return v, v * acc / v_nom


#: 自动推导的直线巡航速度 (m/s) / 配套加速度 (m/s²), 随 SPEED 缩放
CRUISE_SPEED, CRUISE_LIN_ACC = _derive_cruise_speed()

#: 到位判定角速度死区 (rad/s): 位置 + 角速度同时收敛才算到位。
#: 0.15: 旋转末端 omega 自然衰减到 0.15 即停, 过冲仅 ~0.001 rad;
#: 更小 (0.05) 时衰减期 PD 命令反相 → 停止后来回摆
OMEGA_TOL = 0.15

#: 到达前 yaw 预修正距离 (m): 前进阶段 dist 小于此值后, 期望朝向从
#: "指向目标点"平滑过渡到"最终 yaw", 到达时朝向基本到位, 省去到位
#: 后的纯旋转
YAW_BLEND_DIST = 0.5

#: 预修正完全收敛距离 (m): dist ≤ 此值即 w=1, 到达时朝向已到位
#: (旧公式 w=1-dist/0.5 到位瞬间仅 88%, 残余角留给到位分支猛转)
YAW_CONVERGE_DIST = 0.20

#: 近距偏行修正参考延伸点距离 (m): dist < 此值后, 偏行目标从"目标点"
#: 线性过渡到"机器人正前方延伸点" (沿当前朝向, 偏行误差恒 0),
#: 到达时不再猛转, 停止后保持当前朝向 (由后续 rotate/move_arm 接管)
YAW_EXTEND_DIST = 0.15

#: 预修正限幅放宽阈值 (rad, 80°): |yaw_off| < 此值不截断 (到达即到位);
#: ≥此值维持 YAW_BLEND_MAX 限幅; ≥90° 不插值 (先对点后转)
YAW_BLEND_UNLIMITED = 80.0 * math.pi / 180.0

#: 预修正插值角上限 (rad, ±60°): 仅对 ≥80° 大角差生效 (线速已与
#: 插值解耦, 60°~80° 完全转到位), 残余角由到位分支低速转完
YAW_BLEND_MAX = math.pi / 3.0

#: 到位分支角速度限幅 (rad/s): 满速刹停滑行过冲 ~20° 使 ye 反号
#: → 反向回摆; 限幅后过冲 ~3° 不可见
ARRIVAL_MAX_ANG = 1.2

#: 到位段 omega_f 清零阈值 (rad/s): 前进转弯残留 (>此值) 使阻尼项
#: 反相微扭 → 清零; 旋转衰减期残留 (≤此值) 保留作阻尼
ARRIVAL_OMEGA_F_RESET = 0.5

#: 前进/纯旋转分支切换阈值 (rad): |ye_point|>0.30 进纯旋转,
#: <0.08 恢复前进 (0.08~0.30 迟滞带防抖动)。0.30 保证前进中
#: ≤17° 偏航一律边走边修, 不触发纯旋转减速
TURN_ON = 0.30
TURN_OFF = 0.08

#: 过冲判定: 曾接近到该距离内才算"经过目标" (防初始背对误判)
OVERSHOOT_NEAR_DIST = 0.15

#: 过冲判定: dist 比最接近距离大此值才算"正在离开" (滤 odom 抖动)
OVERSHOOT_LEAVE_EPS = 0.02

#: 过冲判定 (兜底): 目标在身后 (|ye|>π/2) 且仍近于此距离 → 已在转身/
#: 远离途中, 继续修向只会循环。正常接近时目标在前方, 初始背对时
#: _min_dist 大, 均不会误触发
OVERSHOOT_FAR_DIST = 0.5


def _wrap(a: float) -> float:
    """角度归一化到 (-pi, pi]。"""
    return (a + math.pi) % (2 * math.pi) - math.pi


class NavController:
    """底盘 PID + 加速度斜坡。所有参数从 cfg dict 读取。"""

    def __init__(self, cfg: dict, dt: float = 1.0 / 24.0) -> None:
        n = cfg.get("nav", {})
        self.dt = dt
        # 默认值乘全局速度系数 SPEED (cfg 显式传入时不缩放); 直线巡航
        # 用自动推导值 (见 _derive_cruise_speed), 旋转上限保持 1.2*SPEED
        self.max_lin = n.get("max_lin", CRUISE_SPEED)
        self.max_ang = n.get("max_ang", 1.2 * SPEED)
        self.max_lin_acc = n.get("max_lin_acc", CRUISE_LIN_ACC)
        self.max_ang_acc = n.get("max_ang_acc", 5.0 * SPEED)
        self.pos_tol = n.get("pos_tol", 0.06)
        self.yaw_tol = n.get("yaw_tol", 0.03)
        self.cur_lin = 0.0
        self.cur_ang = 0.0
        self.des_lin = 0.0
        self.des_ang = 0.0
        #: 角速度低通滤波值 (一阶 IIR, α=0.4): 阻尼项用它, 避免 odom
        #: 噪声激励 D 项 (到位判定仍用原始 omega)
        self.omega_f = 0.0
        #: 前进/纯旋转分支迟滞状态 (TURN_ON 进 / TURN_OFF 退)
        self._turning = False
        #: 到位段转换标志 (前进→到位首帧清 omega_f, 只清一次)
        self._in_arrival = False
        #: 过冲检测: 本目标最接近距离 (inf=尚未接近) + 置位标志
        #: (越过/掠过目标后保持, 每帧判完成停车, 防转身循环)
        self._min_dist = float("inf")
        self._overshot = False

    def reset_heading_state(self) -> None:
        """重置迟滞/滤波/过冲状态 (导航目标切换时调用, 防跨步骤串扰)。"""
        self._turning = False
        self.omega_f = 0.0
        self._in_arrival = False
        self._min_dist = float("inf")
        self._overshot = False

    def set_target(self, lin: float, ang: float) -> None:
        """设置期望速度 (限幅)。"""
        self.des_lin = float(np.clip(lin, -self.max_lin, self.max_lin))
        self.des_ang = float(np.clip(ang, -self.max_ang, self.max_ang))

    def ramp(self) -> Tuple[float, float]:
        """加速度斜坡: 当前速度向期望速度逼近一步。"""
        dl = np.clip(self.des_lin - self.cur_lin,
                     -self.max_lin_acc * self.dt, self.max_lin_acc * self.dt)
        da = np.clip(self.des_ang - self.cur_ang,
                     -self.max_ang_acc * self.dt, self.max_ang_acc * self.dt)
        self.cur_lin += dl
        self.cur_ang += da
        return self.cur_lin, self.cur_ang

    def drive_to(self, nav_target: Optional[NavTarget],
                 base_xy: np.ndarray, base_yaw: float,
                 pos_tol: Optional[float] = None,
                 omega: float = 0.0,
                 correct_yaw: bool = True) -> Tuple[float, float, bool]:
        """PID 导航到 (x, y, yaw)。返回 (lin, ang, arrived)。

        omega 经一阶低通滤波 (α=0.4) 进入阻尼项; 到位判定用原始 omega
        (滤波残留会造成过冲振荡)。correct_yaw=False (move_forward 专用):
        位置到位 + omega 收敛才判完成 (锁停稳后的朝向), 朝向由后续
        rotate / move_arm 步骤接管。
        """
        if nav_target is None:
            self.set_target(0.0, 0.0)
            return 0.0, 0.0, True
        if pos_tol is None:
            pos_tol = self.pos_tol
        # 角速度低通滤波 (一阶 IIR): 滤 odom 高频噪声, 稳定 D 项
        self.omega_f += 0.4 * (omega - self.omega_f)
        kd = self._kd_yaw()
        tx, ty, tyaw = nav_target
        d = np.array([tx, ty]) - base_xy
        dist = float(np.linalg.norm(d))
        if dist > pos_tol:
            ye_point = _wrap(math.atan2(d[1], d[0]) - base_yaw)
            # 过冲检测: 越过/掠过目标后置位, 判完成停车
            # (目标在身后时 |ye_point|≈π 会触发纯旋转转身循环)
            if not self._overshot:
                self._check_overshot(dist, ye_point)
            if self._overshot:
                # 等角速度收敛再判完成: 过冲瞬间可能仍处转弯中, 立即判
                # 完成会锁"转弯中间态"朝向, 停稳后 idle 纠偏转回 →
                # 错误旋转。等待期间输出纯角速度阻尼刹停 (不做方向修正)
                if abs(omega) > OMEGA_TOL:
                    ang = float(np.clip(-kd * self.omega_f,
                                        -ARRIVAL_MAX_ANG, ARRIVAL_MAX_ANG))
                    self.set_target(0.0, ang)
                    return self.cur_lin, self.cur_ang, False
                self.set_target(0.0, 0.0)
                return 0.0, 0.0, True
            # 迟滞判定基于对点方向 (预修正插值不误触发纯旋转);
            # 近距强制退出纯旋转: 横向偏差可忽略, 由前进分支 ye 衰减
            # 自然过渡, 过冲检测兜底判完成
            if abs(ye_point) > TURN_ON and dist >= YAW_EXTEND_DIST:
                self._turning = True
            elif abs(ye_point) < TURN_OFF or dist < YAW_EXTEND_DIST:
                self._turning = False
            if self._turning:
                self.set_target(0.0, 2.0 * SPEED * ye_point - kd * self.omega_f)
            else:
                # 到达前 yaw 预修正: 期望朝向从"指向目标点"随距离平滑
                # 过渡到"最终 yaw" (差 ≥90° 时保持先对点后转)
                ye = ye_point
                ye_final = _wrap(tyaw - base_yaw)
                if ye_final - ye_point > math.pi:
                    ye_final -= 2.0 * math.pi
                elif ye_final - ye_point < -math.pi:
                    ye_final += 2.0 * math.pi
                yaw_off = ye_final - ye_point
                if abs(yaw_off) < math.pi / 2.0:
                    # 插值权重: dist ≤ YAW_CONVERGE_DIST 时 w=1 完全收敛
                    # (到位判定 0.06 < 0.20 → 到达时朝向已到位)
                    w = float(np.clip(
                        (YAW_BLEND_DIST - dist)
                        / (YAW_BLEND_DIST - YAW_CONVERGE_DIST), 0.0, 1.0))
                    # 限幅: <80° 完全转到位 (无残余猛转);
                    # ≥80° 截断到 60°, 残余角由到位分支低速转完
                    if abs(yaw_off) < YAW_BLEND_UNLIMITED:
                        ye = float(ye_point + w * yaw_off)
                    else:
                        ye = float(np.clip(ye_point + w * yaw_off,
                                           -YAW_BLEND_MAX, YAW_BLEND_MAX))
                # 近距偏行修正参考延伸点: 偏行目标从"目标点"线性过渡
                # 到"正前方" (误差恒 0), 到达时线/角速度自然归零
                if dist < YAW_EXTEND_DIST:
                    ye *= dist / YAW_EXTEND_DIST
                # 巡航段满速, 近距按 2*CRUISE*dist 半程线性减速;
                # 线速只用对点方向余弦 — 插值只影响方向, 不压线速
                fwd = min(CRUISE_SPEED, 2.0 * CRUISE_SPEED * dist) \
                    * max(0.0, math.cos(ye_point))
                self.set_target(fwd, 2.0 * SPEED * ye - kd * self.omega_f)
            return self.cur_lin, self.cur_ang, False
        # ── 到位段 (dist ≤ pos_tol) ──
        if not correct_yaw:
            # move_forward 专用: 位置到位 + omega 收敛才判完成 (锁真正
            # 停稳后的朝向, 避免停稳后 idle 纠偏转回 → 错误旋转);
            # 等待期间纯角速度阻尼刹停, 不做方向修正
            if abs(omega) > OMEGA_TOL:
                ang = float(np.clip(-kd * self.omega_f,
                                    -ARRIVAL_MAX_ANG, ARRIVAL_MAX_ANG))
                self.set_target(0.0, ang)
                return self.cur_lin, self.cur_ang, False
            self.set_target(0.0, 0.0)
            return 0.0, 0.0, True
        # 到位段 (只纠 yaw): 前进→到位转换清转弯角速度残留
        # (防阻尼项反相微扭), 衰减期残留保留作阻尼
        if not self._in_arrival:
            self._in_arrival = True
            if self.omega_f > ARRIVAL_OMEGA_F_RESET:
                self.omega_f = 0.0
        ye = _wrap(tyaw - base_yaw)
        if abs(ye) > self.yaw_tol or abs(omega) > OMEGA_TOL:
            # 到位限速: 满速刹停过冲 ~20° 使 ye 反号回摆, 限幅后 ~3°
            ang = float(np.clip(1.6 * SPEED * ye - kd * self.omega_f,
                                -ARRIVAL_MAX_ANG, ARRIVAL_MAX_ANG))
            self.set_target(0.0, ang)
            return self.cur_lin, self.cur_ang, False
        self.set_target(0.0, 0.0)
        return 0.0, 0.0, True

    def _check_overshot(self, dist: float, ye_point: float) -> None:
        """过冲检测: 越过/掠过目标后置位 `_overshot` (每帧更新 _min_dist)。

        判据 1 (快速): 正在远离 (dist > _min_dist+EPS) + 曾接近 (<NEAR)
        + 对点偏航超 TURN_ON。判据 2 (兜底): 曾接近 + 目标在身后
        (|ye_point|>π/2) + 仍近 (<OVERSHOOT_FAR_DIST) — 覆盖过冲瞬间
        `_turning` 抢先置位使线速归零、leaving 永不满足的转身循环场景。
        """
        self._min_dist = min(self._min_dist, dist)
        if (dist > self._min_dist + OVERSHOOT_LEAVE_EPS
                and self._min_dist < OVERSHOOT_NEAR_DIST
                and abs(ye_point) > TURN_ON):
            self._overshot = True
        elif (self._min_dist < OVERSHOOT_NEAR_DIST
                and abs(ye_point) > math.pi / 2.0
                and dist < OVERSHOOT_FAR_DIST):
            self._overshot = True

    def drive_reverse(self, start_xy: np.ndarray, dist: float, yaw: float,
                      base_xy: np.ndarray,
                      base_yaw: float,
                      omega: float = 0.0) -> Tuple[float, float, bool]:
        """真倒车: 保持朝向 yaw 直线后退 dist 米 (里程计闭环)。

        与 drive_to 不同 — drive_to 目标在正后方会先原地转 180° 再前进,
        货架旁转身有碰撞风险; 本方法直接负线速后退, 走满即停。
        返回 (lin, ang, arrived)。
        """
        moved = float(np.linalg.norm(np.asarray(base_xy, float)
                                     - np.asarray(start_xy, float)))
        if moved >= dist:
            self.set_target(0.0, 0.0)
            return 0.0, 0.0, True
        # 角速度低通滤波 (与 drive_to 一致; 倒车到位走位移闭环, 不涉及 omega)
        self.omega_f += 0.4 * (omega - self.omega_f)
        ye = _wrap(yaw - base_yaw)
        # 死区: odom yaw 噪声 ~±0.003 rad
        if abs(ye) < 0.005:
            ye = 0.0
        ang = float(np.clip(1.5 * SPEED * ye - self._kd_yaw() * self.omega_f,
                            -self.max_ang, self.max_ang))
        self.set_target(-REVERSE_LIN, ang)
        return self.cur_lin, self.cur_ang, False

    @staticmethod
    def _kd_yaw() -> float:
        """角速度阻尼系数: KD_YAW × √SPEED (阻尼比随 Kp 缩放保持恒定)。"""
        return KD_YAW * math.sqrt(SPEED)