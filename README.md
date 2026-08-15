# 文旅搬运 ROS2 客户端

> 状态机完全由 `state_sequence.yaml` 驱动 (每步 = 一次 manipulation 函数调用),
> 操控 API 对齐 DISCOVERSE 仿真框架的 `manipulation_utils.py` (pick_to_shelf 风格)。
> 旧状态机 (State 枚举 / 转移表 / task_planner) 与 `task_params.yaml` 已删除。
>
> 可选 **agent 模式** (`use_agent: true`): 客户端本地终端/WebUI 输入中文指令 → LLM 规划 →
> 模板渲染 → 状态机执行 (详见 [agent/README.md](./agent/README.md))。
>
> 可选 **WebUI 控制台** (`use_webui: true`): 内嵌 FastAPI 网页, 三路相机实时画面 +
> 日志滚动 + Agent 指令输入 (详见 [frontend/README.md](./frontend/README.md))。
> 以上开关统一在 `core/core.yaml` 配置 (不再用环境变量/代码常量)。

## 0. 安装

> 单一 `pyproject.toml` 管理整个 conda 环境的依赖 (含 discoverse 精简框架 + lerobot 0.3.2 + 3DGS 渲染全家桶)。

```bash
conda create -n discoverse python=3.10 && conda activate discoverse
cd client/baseline && pip install -e .        # 一步到位: 仿真+采集+训练+3DGS 全部依赖
python scripts/check_installation.py          # 验证安装
python scripts/check_mujoco_install.py        # MuJoCo 渲染冒烟测试
```

详细安装文档见 [INSTALL.md](./INSTALL.md) (含 uv 安装方法)。

## 1. 目录结构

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

**依赖方向** (单向无环):

```
robot.py → ros/io (ROS 输入) → control/sequence (yaml 驱动)
         → control/manipulation → control/{arm,nav,publishers} → core
         └── libs (第三方)

box_detect (yolo/) → discoverse (MMK2FK) + mjcf/ models/ (场景资源)
policy/smolvla (smolvla 步骤) → venv python 子进程 (纯计算, 管道协议)
```

## 2. 架构

```mermaid
flowchart TD
    SEQ["state_sequence.yaml"] --> RUNNER[control/sequence.py<br/>步骤执行器]
    RUNNER --> MANIP[control/manipulation.py<br/>操控原语]
    RUNNER --> SMOLA["manip: smolvla 步骤"]
    SMOLA --> RUNNER2[policy/smolvla/policy.py<br/>runner: 订阅图像/动作队列]
    RUNNER2 -->|spawn + 管道协议| PROCP[process.py<br/>venv python 推理服务]
    RUNNER2 -->|tc 19 维| ROBOT
    MANIP --> ARM[arm_controller.py<br/>IK 求解]
    MANIP --> NAV[nav_controller.py<br/>PID + 斜坡]
    MANIP --> PUB[publishers.py<br/>平滑插值]
    ODOM["/odom"] --> ROBOT[robot.py<br/>24Hz 主循环]
    JS["/joint_states"] --> ROBOT
    DET["/material/detections (YOLO)"] --> PERC[perception.py<br/>锁定 box_world]
    PERC --> MANIP["perceive 原语"]
    ROBOT --> RUNNER
    NAV --> CMD["/cmd_vel"]
    ARM --> ARMS["4× controller/commands"]
    PUB --> CMD & ARMS
```

**模块职责**

| 模块 | 职责 | 关键接口 |
|---|---|---|
| `robot.py` | 宿主: 序列驱动主循环、场地函数注册 | `_tick` |
| `sequence.py` | yaml 步骤加载 / 推进 / 完成判定 | `SequenceRunner` |
| `manipulation.py` | 高层操控 API (pick_to_shelf 语义) | `move_arm`, `hoist`, `perceive` |
| `arm_controller.py` | 双臂 IK、滑台运动学 | `ik_arm`, `move_slide` |
| `nav_controller.py` | 底盘 PID 导航 | `drive_to` |
| `perception.py` | 检测缓冲、锁定 | `lock`, `ingest` |
| `policy/smolvla/policy.py` | 推理 runner: 子进程调度 / 图像订阅 / 动作队列 | `SmolVLARunner.start/tick/done` |
| `policy/smolvla/process.py` | 推理服务子进程 (venv python, 纯计算) | `predict_action_chunk` 管道协议 |

## 3. 状态机 (state_sequence.yaml)

任务与步骤完全由 `state_sequence.yaml` 定义, 每步 = 一次 manipulation 调用:

```yaml
taskN:
  序号: {manip: 函数名, target: ..., raw_off: [...], raw_grip: ..., ...}
```

支持的原语: `perceive` `move_arm` `move_dualarm` `hoist` `lower`
`raise_head_slide` `rotate` `move_forward` `reverse` `smolvla` (策略推理)。

smolvla 步骤示例 (task0 pick):

```yaml
5:  {manip: smolvla, ckpt: ckpt/smolvla_arm/checkpoints/last,
    task: "Pick up the box in front", timeout: 90}
```

详见第 5 节「SmolVLA 策略推理」与 `policy/smolvla/smolvla.yaml`。

主循环: `trigger()` (新步骤首帧) → `enter_step()` (解析并调用) →
`update()` (perceive 每帧扫描) → `step_done()` (收敛 + settle + 超时) →
`next()` → `MaNip.step_action()` (每帧导航 + 发布)。

字段值支持 eval 表达式 (注入 `robot`/`np`/`pi` 及注册函数)。注册函数统一在
`control/pathfinding.py` (`register(robot)`, 命名对齐服务端指令字段):

- 指令: `target_body(i)` / `place_world(i)` / `place_type(i)`
- 场地: `endzone()` / `shelf(i)` (i=层号 1 基) / `table()`
- 固定布局盒: `tablesidebox()` / `tabletopbox()` / `shelfbox()`
- 动态: `targets(key)` (感知缓存查询)

## 4. 启动

```bash
# 终端 1 — 服务端
cd client && bash docker_server.sh

# 终端 2 — 客户端 (自动启动 YOLO + 序列执行)
cd client && bash docker_client_final.sh    # client-final 镜像 (状态机 + agent + webui)
```

启动脚本位于 `client/`: `docker_server.sh` / `docker_client.sh` (旧, 挂载代码 + 启动命令
bash -c 传入) / `docker_client_final.sh` (新, 代码/ckpt/配置全量内置镜像, 零代码挂载)。
`docker_client_final.sh` 仅挂载 `client/logs` 可写 (日志持久化); 运行配置
(控制模式/WebUI 端口等) 统一在 `core/core.yaml`。

> 运行配置 (控制模式/WebUI 端口等) 统一在 `core/core.yaml`。

## 4.1 agent 模式 (use_agent: true)

在 `core/core.yaml` 设 `use_agent: true` 后, 机器人**不再接收 server 指令**,
改由客户端终端输入中文指令驱动 (多轮循环):

```
终端输入 "把桌面的粉色盒子放到货架第4层"
  → LLM 规划: {"tasks": [{"template": "taskA",
     "params": {"target_body": "box_pink", "level": 3}}]}
  → 渲染 taskA 模板 → 原子写 state_sequence_agent.yaml (SEQUENCE 条件路由)
  → SequenceRunner.reload() → 状态机执行 → 完成后等待下一条指令
```

- 指令来源: 客户端 stdin 或 WebUI 输入框 (`use_webui: true` 时自动切换, 终端不阻塞);
  `use_agent: true` 时不订阅 `/material/instruction`
- 任务执行期间可中断 (pynput 全局键 X / 终端输入 `stop` / WebUI 中断按钮):
  剩余任务取消 + 底盘锁当前朝向稳住, 等待新指令
- 详细文档: [agent/README.md](./agent/README.md)

## 4.2 WebUI 控制台 (use_webui: true)

在 `core/core.yaml` 设 `use_webui: true` 后, 浏览器访问 `http://<IP>:7860`
(端口由 `core/core.yaml` 的 `webui_port` 控制):

- **三路相机**: Head 大窗 + 左/右腕画中画 (腕部旋转 90° 对齐物理朝向)
- **日志**: info/manip/policy/stdout 四路实时滚动 (文件 tail, 限速)
- **Agent 指令**: `use_agent: true` 时输入框可用, 状态圆点红/绿/蓝实时显示
- **项目说明**: 顶栏按钮查看 README (内置 markdown 渲染)

架构要点: 内嵌 client.py 进程 (uvicorn daemon 线程), 图像回调只存零拷贝视图
(不挤占 24Hz 主循环), 无客户端不编码。
详细文档: [frontend/README.md](./frontend/README.md)

## 5. SmolVLA 策略推理

`manip: smolvla` 步骤用学习型策略代替手写 move_arm 序列完成抓取。

### 5.1 环境分工 (只有推理用 venv)

| 进程 | 解释器 | 职责 |
|---|---|---|
| 主进程 (client.py) | 系统 python | 状态机 / YOLO / ROS / runner (订阅图像、动作队列) |
| 推理子进程 | `/opt/lerobot-venv/bin/python` (镜像内置) | 纯计算: lerobot 策略加载 + `predict_action_chunk` |

推理异步化: 推理线程 (daemon) 队空时跨进程推理 (prefetch=0), 整
chunk 填队; tick() 弹队首写 tc — 主循环 24Hz 永不被推理阻塞, 推理
间隙队空冻结 (双臂写实测, 等价参考的物理暂停)。

### 5.2 推理流程

1. `start()`: 读 `smolvla.yaml` → spawn 子进程 → 握手 (ready→start→loaded,
   加载 ~20s) → 注册三路图像订阅 (`/head_camera`、`/left_camera`、`/right_camera`)
2. `tick()` (每帧 24Hz): 弹队首写 `tc`; 队空时推理线程填充 (永不阻塞)
3. 观测: 26 维 state (19 jq, 轮子填 0 + 3 底盘位置 + 4 四元数;
   夹爪用 jpos 实测) + 三路 480×480 中心裁剪图像 (订阅 640×480) + task 指令
4. 动作直写 `tc` 19 维, 轮速锁定 + 滑台/头部冻结 (进入时 tc 命令值,
   对齐参考 `frozen = target_control[2:5]` — 训练时滑台/头是初始化目标值)
5. `done()`: 执行末端连续收敛 (策略稳定) 或时长兜底

> **执行速度**: 推理期必须开启比例同步插值 (`set_ratio_interp(True)`,
> `publishers.py._RATIO_SPEED=1.6`) — 对齐参考 `MOVE_SPEED=1.6`
> (smolvla 采集 `collect_*.py` 与推理 `smolvla_infer.py` 一致)。
> 速度不匹配 → 状态超前于训练分布 → 相邻 chunk 目标矛盾 → 抖动拉回。

> **推理频率**: `n_action_steps=30` (= chunk_size), 一次执行完整 chunk
> (~1.25s) — 训练数据初始看不到手, 推理太频繁会反复从头规划 → 来回拉扯。

### 5.3 推理配置 (policy/smolvla/smolvla.yaml)

```yaml
ckpt: ckpt/smolvla_arm/checkpoints/last      # lerobot 检查点
vlm_path: ckpt/SmolVLM2-500M-Video-Instruct  # VLM 基座 (覆盖 config 宿主路径)
device: cuda
n_action_steps: 30        # = chunk_size, 一次执行完整 chunk
prefetch_level: 0         # 0=队空才推理 (同步队空, 对齐参考)
vel_factor: 1.0           # 推理期比例插值不乘此值; 仅恢复默认插值速度
cam_ids: [0, 1, 2]        # head/left/right 三路
image_h: 480              # 中心裁剪尺寸 (训练输入 480×480)
image_w: 480
converge_tol: 0.15        # 相邻推理执行末端动作差 (rad)
converge_min: 2           # 连续收敛次数
min_exec_time: 2.0        # 最少执行时长 (s, 防初始误判)
max_exec_time: 10.0       # 最长执行时长 (s, 兜底推进)
img_wait_timeout: 2.0     # 首轮推理前等三路图像就绪 (s)
```

ckpt 与 VLM 权重位于 `ckpt/` (client-final 镜像内置, 构建时 COPY 进镜像), yaml
中 `ckpt` 相对 `/workspace/baseline`。

### 5.4 镜像构建

```bash
# v2: lerobot venv (SmolVLA 推理)  — docker/Dockerfile.lerobot
cd Program && docker build -f client/baseline/docker/Dockerfile.lerobot \
    -t material_sorting:offline-client_v2 .

# v3: v2 + agent 依赖 (langchain/pynput)  — docker/Dockerfile.agent
cd Program && docker build -f client/baseline/docker/Dockerfile.agent \
    -t material_sorting:offline-client_v3 .

# v4: v3 + webui 依赖 (fastapi/uvicorn)  — docker/Dockerfile.webui
cd Program && docker build -f client/baseline/docker/Dockerfile.webui \
    -t material_sorting:offline-client_v4 .

# client-final: v4 + 代码/ckpt/配置全量内置 (最终交付, 当前默认) — docker/Dockerfile.final
cd client/baseline && docker build -f docker/Dockerfile.final \
    -t material_sorting:client-final .
```

v2 要点: 独立 venv `/opt/lerobot-venv` (torch 2.8.0+cu128 + lerobot[smolvla]==0.3.2);
apt 只更新主源 (`-o Dir::Etc::sourceparts=-`); pip 清华源。
v3/v4 依赖均装系统环境 (主进程内运行, 与 torch/lerobot 无冲突, 构建期 import 验证)。

## 6. 调参

- **任务序列/步骤参数**: `state_sequence.yaml` (唯一参数源)
- **场地标定** (货架/桌子/结束区/层高, 镜像服务端): `control/pathfinding.py` 顶部常量
- **感知目标/颜色映射**: `control/pathfinding.py` 的 `BODY_COLOR` (body 名 → 颜色, perceive 过滤用)
- **IK 标定**: `control/manipulation.py` 的 `ROT_FIXED` (真机固定姿态)
- **导航 PID / 限速**: `control/nav_controller.py` 构造默认值
- **单步超时**: yaml 步骤 `timeout` 字段 (默认 30s)
- **策略推理**: `policy/smolvla/smolvla.yaml` (收敛阈值/相机/步数)

## 7. 开发检查 (零依赖)

```bash
make check    # compileall + unittest (405 例) + 可选 ruff/mypy
make test     # pytest (有) / unittest (无, 默认)
make lint     # ruff, 缺失自动跳过
make type     # mypy, 缺失自动跳过
make agent-deps   # 安装 agent 依赖 (langchain 全家 + pynput)
make webui-deps   # 安装 webui 依赖 (fastapi + uvicorn)
make test-docker  # docker v4 容器内测试 (IMAGE 变量可指定镜像)
```

测试不依赖 rclpy / lerobot (推理模块通过注入 fake 子进程桩测试), conda 或
docker 环境均可运行:

```bash
conda activate discoverse && make test
make test-docker   # 默认 material_sorting:client-final (含 agent + webui 依赖)
```

## 8. IK 选型说明 (阶段 0 实验结论)

对比实验 (DISCOVERSE/scripts_ik_compare/compare_ik.py) 结论: 保留 client 现有
`MMK2Kdl` (纯 numpy):

| 指标 | MMK2Kdl (client) | MMK2IK (DISCOVERSE) |
|---|---|---|
| 成功率 | **80.0%** | 74.8% |
| 位置/姿态误差 | **0.00 mm / 0.00°** | 5.87 mm / 18.64° |
| 单次耗时 | 269 μs | 141 μs |

两模型几何/姿态约定不同 (client: base_link 系固定 `ROT_FIXED`; DISCOVERSE:
arm_base 系 `_ACTION_ROT@euler`), 关节角不可互换。`raw_rot` 按 client 链换算:
`R = R_spine @ R_spine2arm @ Rzyx(euler)` (arm_base 系, 与 raw_off 同基准,
不受 base_yaw 影响 — 同姿态同值)。

## 9. 日志

自动保存到 `logs/client_YYYYMMDD_HHMMSS/` 目录 (保留最近 10 次):
`info.log` (rclpy/推理子进程)、`manip.log` (动作详情)、`policy.log`
(SmolVLA 推理详情, 与 manip 平行)、`yolo.log` (感知)。
关键行:

```
task0 step4 smolvla                          # 步骤进入 (与 yaml 键对齐)
[smolvla] loaded ckpt=... chunk=30          # 策略加载完成
[MaNip] [perceive] locked 'pink_box' -> [-0.447 2.327 0.836]
[Policy] infer#1 done 340ms chunk=30        # 推理节奏
[Policy] infer#1 obs larm=[...] grip=[...]  # 观测内容 (state)
[Policy] infer#1 act0 larm=[...] act29 [...] # 动作内容 (chunk 首末步)
[Policy] infer#1 queue=30 converge=0/2      # 队列/收敛计数
[Policy] done ch1 converge t=4.2s           # 完成通道 (收敛/兜底)
```

`policy.log` 每行 `[Policy]` 前缀: 策略加载参数、每次推理耗时/观测/动作内容
(chunk 首末步)、收敛计数、完成判定通道 (ch1 收敛 / ch2 兜底) 与失败原因 —
排查推理问题先看此文件。

## 10. 常见问题

| 问题 | 解决 |
|---|---|
| `No module named 'rclpy'` | 确认 `docker_client*.sh` 中 source ROS humble 在 PYTHONPATH 之前 |
| 渲染窗口黑屏 | `nvidia-smi` 检查 GPU; 尝试 `MUJOCO_GL=osmesa` |
| YOLO 检测不到盒子 | 检查 perceive 前一步的头部姿态 (perceive 为纯感知, 不设置滑台/头部) 或调整 `yolo/backends.py` 的 conf 阈值 |
| 抓取位置偏差大 | 调整 yaml 中 `move_arm` 的 `raw_off` / `raw_rot` (真机标定) |
| 某个步骤卡住 | 检查 `timeout` 字段 (默认 30s 自动跳过) 或 `settle` 过长 |
| smolvla 步骤提示缺 lerobot | 确认镜像为 v4 (含 venv lerobot); 否则步骤会超时兜底跳过 |
| smolvla 推理卡满 timeout | 放宽 `policy/smolvla/smolvla.yaml` 的 `converge_tol` / 减小 `converge_min`, 或调 `n_action_steps` |
| 推理子进程报错 (协议乱码) | 子进程 stdout 只走 JSON 协议; 排查日志看 `info.log` 中 `[smolvla-proc]` 行 |
| 测试报 perception 导入错误 | 已由 `tests/__init__.py` 的路径引导防护 |
| agent 模式 LLM 返回 404 | 模型不存在或 API Key 无权限 (微调模型需对应工作空间 Key), 见 [agent/README.md](./agent/README.md) |
| agent 模式无输入提示 | `core/core.yaml` 设 `use_agent: true` 后重启 |
| agent 模式容器内中断键无效 | 无 X11 时自动降级终端输入 `stop`; 全局按键需 X 透传 (docker_client.sh 已处理) |
| WebUI 画面黑屏 | 帧首字节需转 `Uint8Array` 取 (app.js 已修); 确认容器内话题在发布 (`stdout.log` 有 `[webui] 收到首帧`) |
| WebUI 抱取不稳定 | 确认 client-final 镜像 + hub 回调只存零拷贝视图 (旧版 rot90 挤占主循环), 见 [frontend/README.md](./frontend/README.md) |
| WebUI 端口占用 | 改 `core/core.yaml` 的 `webui_port` 后重启 |

## 11. 采集 / 训练 / 推理测试流程 (example/)

`example/` 是从 DISCOVERSE demo 迁移并适配的**独立仿真闭环**:
采集数据 → 训练策略 → 推理测试, 全部在 `client/baseline/` 内完成,
**不依赖 DISCOVERSE 源码** (discoverse 包 / models 资产 / lerobot 均用本目录内或环境版本)。

```bash
# 一键闭环 (conda discoverse 环境):
bash example/task_smolvla/collect_hand.sh all    # 1. 采集 8×N episodes → datasets/move_arm
bash example/task_smolvla/smolvla_train.sh       # 2. 训练 → outputs/smolvla_arm/
cp -r outputs/smolvla_arm/checkpoints/last/pretrained_model ckpt/smolvla_arm/checkpoints/last/
python example/task_smolvla/smolvla_infer.py -d  # 3. 推理测试

# ACT 同理 (pick/put/push 三个数据集):
bash example/task_act/collect_hand.sh all
bash example/task_act/act_train.sh pick && bash example/task_act/act_train.sh put
cp -r outputs/act_pick/checkpoints/last/pretrained_model ckpt/act_pick/checkpoints/last/
python example/task_act/act_infer_te.py
```

> ⚠️ 训练产出在 `outputs/` (推理读 `ckpt/`, 需手动拷贝/软链, 见各 sh 末尾提示);
> `collect_hand.sh` 与训练 sh 会**清空** `data/` / `outputs/` 旧数据, 训练前先备份。

**成功判定与失败重采** (`collect_*.py`): 每 episode 结束按物理状态自动判定成功 —
pick: 盒子抬离初始面 > 4cm 且方向位移 > 10cm (桌侧面朝 +y 判 |Δy|, 货架面朝 -x 判 |Δx|);
put/push: 抓取段抱起成功 (`_pick_ok`) 且落点进入放置原点半径 20cm (货架场景加 z 容差 16cm)。
失败不保存、同一 idx 重采 (换随机种子), 连续失败 5 次 (`RETRY_LIMIT`) 跳过该 idx。
数据落盘在 `client/baseline/datasets/move_arm` (editable 安装已指向本目录, 不再写入旧 DISCOVERSE 仓库)。

**详细文档: [`example/README.md`](example/README.md)** — 环境准备、数据格式、
采集/训练参数、推理测试、常见问题。
