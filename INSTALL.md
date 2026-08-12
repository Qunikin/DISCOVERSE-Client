# 📦 安装与快速开始

> 本仓库 = 文旅搬运 ROS2 客户端 (`material-sorting-client`) + DISCOVERSE 精简仿真框架
> (`discoverse/`) + 完整数据采集 / 策略训练 / 推理流程 (`example/`)。
> 单一 `pyproject.toml` 管理整个 conda 环境的依赖安装, 无需分别安装 DISCOVERSE。

---

## 1. 环境要求

| 项目 | 要求 |
|---|---|
| 操作系统 | Linux (开发/验证基于 Ubuntu) |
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

### 2.2 安装全部依赖 (一步到位, 与开发环境一致)

```bash
cd client/baseline
pip install -e .
```

**主依赖已包含** (无需额外 extras):

- MuJoCo 仿真: `mujoco` / `numpy` / `scipy` / `opencv-python`
- 数据采集与训练: `lerobot==0.3.2` + `[smolvla]` 等价依赖 (`transformers` / `num2words` / `accelerate` / `safetensors` / `torchcodec`)
- 3DGS 高保真渲染: `torch` / `torchvision` / `gsplat` / `gaussian_renderer` / `plyfile` / `trimesh`

> ⚠️ 采集脚本 (`collect_hand.sh`) 固定使用 `--use_gs` 高斯渲染, 因此 3DGS 依赖为必需而非可选。

#### 🚀 推荐: 使用 uv 安装 (更快)

[uv](https://docs.astral.sh/uv/) 是 Rust 编写的极速 Python 包管理器 (pip 替代品), 并行下载 + 全局缓存, 安装 torch 等大包时可节省数倍时间。

```bash
# 1) 安装 uv (独立于 conda, 一次性)
curl -LsSf https://astral.sh/uv/install.sh | sh
#    或: pip install uv
#    或: conda install -c conda-forge uv

# 2) 激活 conda 环境后, 用 uv 安装 (会自动识别当前环境的 python)
conda activate discoverse
uv pip install -e .

#    也可以不激活, 显式指定 python:
#    uv pip install --python /path/to/conda/envs/discoverse/bin/python -e .

# 3) 与 pip 完全等价, 但更快; 后续依赖更新同理
uv pip install -e ".[dev]"
```

> 说明: `uv pip install` 与 `pip install` 行为一致 (写入当前环境 site-packages), 只是解析与下载更快。两者可混用。

### 2.3 (可选) 按需安装扩展

以下 extras 仅当需要对应功能时安装:

```bash
# ACT 策略训练额外依赖 (一般无需, lerobot 已带 torch 等)
pip install -e ".[act]"

# 开发/测试工具 (pytest / pre-commit / debugpy)
pip install -e ".[dev]"

# 全部可选功能
pip install -e ".[full]"
```

### 2.4 下载所需子模块

> 需要本目录的 `.git` (已随仓库提供)。只按需下载, 不要全部安装。

```bash
# 查看可用子模块及状态
python scripts/setup_submodules.py --list

# 下载指定功能模块的子模块 (例: gs 渲染)
python scripts/setup_submodules.py --module gs

# 下载全部子模块 (不推荐, 仅了解全貌时使用)
python scripts/setup_submodules.py --all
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

# MuJoCo 渲染冒烟测试 (输出渲染图像尺寸)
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
| **核心 (含 3DGS)** | `pip install -e .` | 仿真 + 采集 + lerobot 训练 + 高斯渲染 | **默认必装** |
| **激光雷达** | `.[lidar]` | Taichi 加速 LiDAR 仿真 | SLAM 研究 |
| **XML 编辑器** | `.[xml-editor]` | PyQt5 场景编辑 | 场景设计 |
| **ACT** | `.[act]` | ACT 策略训练依赖 | 策略学习 |
| **Diffusion Policy** | `.[diffusion-policy]` | 扩散模型策略 | 策略学习 |
| **RDT** | `.[rdt]` | 大模型策略 (DeepSpeed) | 策略学习 |
| **数据采集** | `.[data-collection]` | 采集工具依赖 | 数据收集 |
| **RealSense** | `.[realsense]` | 相机硬件支持 | 真实机器人 |
| **ROS** | `.[ros]` | rospkg 等 | ROS 集成 |
| **开发** | `.[dev]` | pytest / pre-commit 等 | 开发测试 |
| **全部** | `.[full]` | 上述全部 (除 dev) | 完整安装 |

---

## 4. 快速开始 (采集 → 训练 → 推理)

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

---

## 5. 目录结构

```
client/baseline/
├── client.py              # ★ ROS2 客户端入口
├── robot.py               # ★ 序列驱动主循环
├── state_sequence.yaml    # ★ 任务/参数源
├── pyproject.toml         # ★ 唯一安装入口 (本仓库全部依赖)
├── discoverse/            # 精简仿真框架 (包)
├── example/               # 采集 / 训练 / 推理流程 (见 example/README.md)
├── scripts/               # 子模块下载 / 安装验证 / 工具脚本
├── policy/  control/  core/  ros/  yolo/   # 客户端各层
├── mjcf/  models/  ckpt/                   # 场景 / 资源 / 权重
└── tests/                 # 单元测试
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
