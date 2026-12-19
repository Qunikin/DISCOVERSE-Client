# 文旅搬运 ROS2 操控端

> 项目DISCOVERSE的下游延伸，通过其完成的ROS操控的机器人操控端。本项目为完整源码，Docker镜像以及部署流程见百度网盘：
> 链接:https://pan.baidu.com/s/1UxLb5J5m9H04Y7xGSoRn9g 
> 提取码:8hg2

## 目录结构

```
client/baseline/
├── client.py              # ★ 入口薄壳: rclpy init + spin (~40 行)
├── robot.py               # ★ 宿主 MaterialSortingClient (序列驱动主循环)
├── state_sequence.yaml    # ★ 唯一任务/参数源 (步骤序列)
├── perception.py          #   YOLO 检测 → 世界坐标锁定
│
├── ros/                   # ── ROS 输入输出层 ──
│   └── io.py              #   RosIoMixin: 订阅注册 + 消息回调
│
├── core/                  # ── 基础层 ──
│   ├── core.yaml          #   运行配置 (use_agent/use_webui/端口/速度等)
│   └── constants.py       #   全局常量 + 19 维控制向量索引 (配置从 core.yaml 读)
│
├── agent/                 # ── agent 模式 (use_agent: true) ──
│   ├── agent.yaml        #   LLM/模板/中断配置 (含 API Key, gitignore)
│   ├── llm.py             #   LLM 客户端 (langchain, OpenAI 兼容)
│   ├── planner.py         #   LLM 规划: 指令 → 模板 + 参数 (强校验)
│   ├── renderer.py        #   模板渲染: 占位符替换 → state_sequence_agent.yaml
│   ├── controller.py      #   输入/中断线程 (stdin/webui 双模式)
│   ├── task/              #   taskA~F.yaml 模板 (带 <> 占位符)
│   └── README.md          # ★ 完整说明文档
│
├── frontend/              # ── WebUI 控制台 (use_webui: true) ──
│   ├── README.md          # ★ 完整说明文档
│   └── webui/             #   hub.py (图像/日志/agent 桥接) + server.py + static/
│
├── control/               # ── 运动控制层 ──
│   ├── manipulation.py    # ★ 高层操控 API (move_arm/hoist/rotate/...)
│   ├── sequence.py        # ★ 步骤序列执行器 (yaml → MaNip 调用)
│   ├── transforms.py      #   坐标系变换 + 旋转常量 (raw_off/raw_rot → base_link)
│   ├── nav_controller.py  #   底盘 PID 导航
│   ├── arm_controller.py  #   机械臂 IK
│   ├── publishers.py      #   ActionPublisher 平滑插值发布
│   ├── pathfinding.py     #   场地几何 + 指令目标函数 (yaml 表达式)
│   └── libs/              #   ── 第三方运动学库 (仅 numpy, 不做修改) ──
│       ├── mmk2_kdl.py    #     MMK2 运动学 (IK 选型保留)
│       └── arm_kdl.py     #     手臂解析 IK
│
├── policy/                # ── 学习型策略推理 ──
│   ├── smolvla/           #   SmolVLA 策略 (manip: smolvla)
│   │   ├── policy.py      # 主进程 runner (spawn 子进程/订阅图像/动作队列)
│   │   ├── process.py     # 推理服务子进程 (venv python 运行, 管道协议)
│   │   └── smolvla.yaml  #     推理配置 (ckpt/vlm/相机/收敛阈值)
│   └── act/               #   ACT 策略 (manip: act)
│       ├── policy.py      # 主进程 runner (子进程推理/动作队列)
│       ├── process.py     # 推理服务子进程 (venv python 运行, 管道协议)
│       └── act.yaml      #     推理配置 (ckpt/相机/收敛阈值)
│
├── ckpt/                  #   模型权重 (client-final 镜像内置)
│   ├── smolvla_arm/       #   lerobot 检查点 (checkpoints/last/pretrained_model)
│   └── SmolVLM2-500M-Video-Instruct/   # VLM 基座
│
├── mjcf/                  #   MuJoCo 场景 XML (box_detect 使用)
├── models/                #   3D 网格 (DISCOVERSE_ASSETS_DIR)
├── discoverse/            # 框架包 (已瘦身: 仅 MMK2FK + utils, box_detect 依赖)
├── yolo/                  # YOLO 感知节点
├── example/               # 仿真采集 / 训练 / 推理测试流程 (见第 11 节)
│   ├── task_smolvla/      #   SmolVLA: collect_*.py + smolvla_train.sh + smolvla_infer.py
│   ├── task_act/          #   ACT:    collect_*.py + act_train.sh + act_infer*.py
│   ├── memory_fix.py      #   训练内存泄漏 monkey-patch
│   └── README.md          # ★ 完整流程文档 (采集→训练→推理)
├── tests/                 #   零依赖 unittest 测试 (405 例, 见第 7 节)
├── scripts/               #   安装工具: setup_submodules / check_installation / check_mujoco_install 等
├── recording/             #   修改记录文档 (修改记录_YYYYMMDD.md, 见第 8 节)
├── Makefile / pyproject.toml / README.md / INSTALL.md
```
