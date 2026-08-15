# 📦 安装与快速开始

> 本仓库 = 文旅搬运 ROS2 客户端 (`material-sorting-client`) + DISCOVERSE 精简仿真框架
> (`discoverse/`) + 完整数据采集 / 策略训练 / 推理流程 (`example/`)。
> 单一 `pyproject.toml` 管理整个 conda 环境的依赖安装, 无需分别安装 DISCOVERSE。

---

## 1. 环境要求

| 项目 | 要求 |
|---|---|
| 操作系统 | Linux (开发/验证基于 Ubuntu22.04) |
| Python | 3.10 (推荐, `requires-python = ">=3.10"`) |
| 包管理器 | conda / miniconda |
| GPU | **必需** (NVIDIA + CUDA 11.8+, 3DGS 渲染与策略训练均依赖) |
| 磁盘 | ≥ 20 GB (模型权重 + 数据集 + torch) |

---

## 2. 快速开始

### 2.1 创建 conda 环境

```bash
conda create -n discoverse python=3.10
conda activate discoverse
```

### 2.2 安装依赖

```bash
cd client/baseline
pip install -e .
```

**主依赖已包含** (无需额外 extras):

- MuJoCo 仿真: `mujoco` / `numpy` / `scipy` / `opencv-python`
- 数据采集与训练: `lerobot==0.3.2` + `[smolvla]` (`transformers` / `num2words` / `accelerate` / `safetensors` / `torchcodec`)
- 3DGS 高保真渲染: `torch` / `torchvision` / `gsplat` / `gaussian_renderer` / `plyfile` / `trimesh`

#### 🚀 推荐: 使用 uv 安装 (更快)

[uv](https://docs.astral.sh/uv/) 是 Rust 编写的 pip 替代品, 并行下载 + 全局缓存, 安装 torch 等大包时快数倍。

```bash
# 1) 安装 uv
curl -LsSf https://astral.sh/uv/install.sh | sh
#    或: pip install uv

# 2) 激活 conda 环境后, 用 uv 安装
conda activate discoverse
uv pip install -e .

# 3) 后续依赖更新同理
uv pip install -e ".[dev]"
```

> `uv pip install` 与 `pip install` 行为一致 (写入当前环境 site-packages), 两者可混用。

### 2.3 (可选) 按需安装扩展

以下 extras 仅当需要对应功能时安装:

```bash
# ACT 策略训练额外依赖
pip install -e ".[act]"

# Agent 智能体编排 (LangChain + LangGraph, 多任务调度)
pip install -e ".[agent]"

# 开发/测试工具
pip install -e ".[dev]"

# 全部可选功能
pip install -e ".[full]"
```

### 2.4 下载所需子模块

> 需要本目录的 `.git` (已随仓库提供)。

```bash
# 查看可用子模块及状态
python scripts/setup_submodules.py --list

# 自动检测子模块并设置
python scripts/setup_submodules.py
```

子模块映射:

| 功能 | 子模块 |
|---|---|
| `act` | `policies/act` (Imitate-All) |
| `lidar` | `submodules/MuJoCo-LiDAR` |
| `xml-editor` | `submodules/XML-Editor` |
| `rdt` / `diffusion-policy` | `submodules/lerobot` |
| `randomain` | `submodules/ComfyUI` |
| `urdf2mjcf` | `submodules/urdf2mjcf` |

> 注: 策略训练默认使用环境内安装的 `lerobot==0.3.2`, 无需下载 `submodules/lerobot`。

### 2.5 验证安装

```bash
# 一键检查: 核心模块 / 依赖 / GPU / 子模块状态
python scripts/check_installation.py [--verbose]

# MuJoCo 渲染冒烟测试
python scripts/check_mujoco_install.py
```

示例输出:

```
🔍 DISCOVERSE Installation Check / 安装状态检查
============================================================
Python Version / 版本: 3.10.x
============================================================
DISCOVERSE Core Modules / 核心模块
============================================================
✓ DISCOVERSE Core / 核心
✓ Environments / 环境模块
✓ Robots / 机器人模块
✓ Utils / 工具模块
...
```

---

## 3. 功能模块速览

| 模块 | 安装命令 | 功能 | 适用场景 |
|------|----------|------|----------|
| **核心 (含 3DGS)** | `pip install -e .` | 仿真 + 采集 + lerobot 训练 + 高斯渲染 | **已默认安装** |
| **激光雷达** | `.[lidar]` | Taichi 加速 LiDAR 仿真 | SLAM 研究 |
| **XML 编辑器** | `.[xml-editor]` | PyQt5 场景编辑 | 场景设计 |
| **ACT** | `.[act]` | ACT 策略训练依赖 | 策略学习 |
| **Diffusion Policy** | `.[diffusion-policy]` | 扩散模型策略 | 策略学习 |
| **RDT** | `.[rdt]` | 大模型策略 (DeepSpeed) | 策略学习 |
| **数据采集** | `.[data-collection]` | 采集工具依赖 | 数据收集 |
| **Agent (LangChain)** | `.[agent]` | LangChain + LangGraph 智能体编排 (多任务解析/规划/调度) | 任务调度 |
| **Web UI** | `.[webui]` | FastAPI + WebSocket 可视化控制台 | 网页操控 |
| **RealSense** | `.[realsense]` | 相机硬件支持 | 真实机器人 |
| **ROS** | `.[ros]` | rospkg 等 | ROS 集成 |
| **开发** | `.[dev]` | pytest / pre-commit 等 | 开发测试 |
| **全部** | `.[full]` | 上述全部 (除 dev) | 完整安装 |

---

## 4. 快速开始

### 4.1 采集 → 训练 → 推理
完整流程见 [`example/README.md`](./example/README.md)。

```bash
# 1) 数据采集 (以 tableside 为例, 5 条)
cd example/task_smolvla
python collect_tableside.py --mode pick --data_set_size 5 --use_gs
python collect_tableside.py --mode put  --data_set_size 5 --use_gs

# 2) 策略训练
./smolvla_train.sh

# 3) 推理测试
./smolvla_infer.sh
```

### 4.2 使用 Docker 运行客户端

推荐直接用启动脚本 (`client/docker_client_final.sh`, client-final 镜像):

```bash
cd client && bash docker_client_final.sh
```

client-final 镜像**全量内置**: 代码 + ckpt 权重 + models 资产 + 配置 yaml +
运行环境变量 (ROS_DOMAIN_ID/RMW/TZ/DISC_DEBUG/MANIP_LOG_ROOT/TORCH_HOME),
启动命令在镜像 CMD 内 (source ROS + PYTHONPATH + python3 client.py)。
脚本仅挂载 `logs/` 可写 (日志持久化) + X11 透传 (动态变量, 无法固化), 无任何代码/配置挂载。

手动等价命令 (镜像包加载 + 启动):

```bash
# 加载镜像包
docker load -i <镜像包>.tar.gz

# 启动 (仅 logs 可写; 环境变量已内置, 需要覆盖时追加 -e)
LOG_DIR=/path/to/logs
mkdir -p "$LOG_DIR"

docker run --rm -it \
  --gpus all \
  --network host \
  --ipc host \
  --name material_sorting_client \
  -v "$LOG_DIR":/workspace/logs \
  material_sorting:client-final
```


---

## ❔ 故障排除

| 现象 | 处理 |
|---|---|
| `import discoverse` 失败 | 确认已 `pip install -e .` (在本目录执行) |
| 3DGS 渲染报错 | 确认主依赖已装 (`pip show gaussian_renderer`), 并确认 CUDA 可用 (`nvidia-smi`) |
| 训练报 gsplat/ninja 错误 | 激活 conda 环境后再运行 (`conda activate discoverse`) |
| 子模块下载失败 | 确认 `.git` 存在且网络可达 GitHub |
| SmolVLA 训练报 transformers 缺失 | 确认主依赖已装 (`pip show transformers num2words accelerate safetensors torchcodec`) |
| uv 找不到 python | 先 `conda activate discoverse`, 或用 `uv pip install --python <解释器绝对路径>` |
