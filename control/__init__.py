"""control — 运动控制层: 底盘导航 / 机械臂 IK / 坐标变换 / 平滑发布 / 序列执行。

模块职责:
    arm_controller  机械臂 IK (to_base / ik_arm / move_slide)
    nav_controller  底盘 PID 导航 (drive_to)
    transforms      坐标系变换与旋转常量 (raw_off/raw_rot → base_link 系)
    manipulation    操控原语 (move_arm / hoist / rotate / perceive ...)
    publishers      19 维目标平滑插值发布 (100 Hz)
    sequence        state_sequence.yaml 步骤序列执行器
    pathfinding     场地几何 + 裁判指令目标函数 (yaml 表达式注册)
"""
