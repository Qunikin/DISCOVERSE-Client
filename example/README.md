# example — 采集 / 训练 / 推理测试流程

从 DISCOVERSE demo 迁移并适配的**独立仿真闭环**，在 `client/baseline/` 内即可完成
数据采集 → 策略训练 → 推理测试，**不依赖 DISCOVERSE 源码**：

- `discoverse` 包 → 本目录 `discoverse/`（已补齐 envs/robots/utils，可独立运行）
- 场景资产 → `models/3dgs/` + `models/mjcf/task_scene/`
- lerobot → 环境安装版本（conda `discoverse` 0.3.2 / 容器 venv 0.3.2）

```
example/
├── task_smolvla/            # SmolVLA 策略（语言指令，双臂抓取）
│   ├── collect_hand.sh      # 批量采集入口 (pick/put/push/all)
│   ├── collect_shelf.py     #   货架位 (SHELF) 采集
│   ├── collect_tableside.py #   桌侧位 (TABLESIDE) 采集
│   ├── collect_tabletop.py  #   桌顶位 (TABLETOP) 采集
│   ├── collect_slot_push.py #   货架底层推入 (SLOT_PUSH) 采集
│   ├── smolvla_train.sh     # 训练入口 (+ smolvla_train.yaml)
│   ├── smolvla_infer.py     # 推理测试 (Pick→Put 连续流程)
│   └── smolvla.py           # 数据集回放/元数据查看示例
├── task_act/                # ACT 策略（无语言指令，ckpt 区分任务）
│   ├── collect_hand.sh      # 批量采集入口
│   ├── collect_*.py         #   与 smolvla 同 4 个采集脚本
│   ├── act_train.sh         # 训练入口 (pick/put/push 三选一)
│   ├── act_train.yaml       # ACT 训练配置
│   ├── act_infer.py         # 推理 (pick→put 两模型切换)
│   └── act_infer_te.py      # 推理 (TEMPORAL ENSEMBLE 变体)
└── memory_fix.py            # 训练内存泄漏 monkey-patch（训练 sh 自动加载）
```

---

## 1. 环境准备

```bash
# 1) conda 环境（已含 discoverse 依赖 + lerobot 0.3.2 + GS 渲染）
conda activate discoverse

# 2) 验证依赖
python -c "import lerobot, mujoco, torch; print(lerobot.__version__)"
python -c "from discoverse.robots_env.mmk2_base import MMK2Base; print('discoverse OK')"
```

| 依赖 | 说明 |
|---|---|
| conda `discoverse` | 数据采集 + 训练 + 推理（GS 渲染需要 `conda run -n discoverse` 激活 PATH，否则 ninja 找不到） |
| 模型资产 | 已在 `models/`（3dgs ply + mjcf xml），由 `discoverse` 包自动解析 |
| VLM 基座 | `ckpt/SmolVLM2-500M-Video-Instruct/`（SmolVLA 训练/推理必需，完整目录 ~2GB，不含 onnx） |
| backbone 缓存 | `ckpt/torch_home/`（resnet18，ACT 训练用，训练 sh 已自动设 `TORCH_HOME`） |

> **GS 渲染注意**：脚本用 `MUJOCO_GL=egl` headless；若直接用绝对路径 python
> 而非 `conda run -n discoverse`，PATH 缺 ninja 会导致 gsplat JIT 编译失败
> （`Ninja is required to load C++ extensions`）。

---

## 2. 采集

### 2.1 SmolVLA 数据集（`task_smolvla/`）

```bash
cd example/task_smolvla
bash collect_hand.sh pick    # 4×N: SHELF + TABLESIDE + TABLETOP 2N
bash collect_hand.sh put     # 2×N: SHELF + TABLESIDE（不采 TABLETOP）
bash collect_hand.sh push    # 2×N: SLOT_PUSH（分两段各 N）
bash collect_hand.sh all     # 依次 pick + put + push = 8×N
```

- `DATA_SIZE`（脚本顶部，默认 80）：每种角色每模式的 episode 数
- 数据合并到**同一数据集** `datasets/move_arm`，`data_idx` 全局连续分配防覆盖：
  pick=0~4N-1、put=4N~6N-1、push=6N~8N-1
- 输出格式：LeRobot Dataset（meta/episodes_stats.jsonl + parquet/videos），
  与训练 `--dataset.root ./datasets/move_arm` 直接对接

### 2.2 ACT 数据集（`task_act/`）

```bash
cd example/task_act
bash collect_hand.sh all
```

- 与 smolvla 相同的 4 个场景脚本，但**按模式分数据集**：
  `datasets/arm_pick`（pick 模式）、`datasets/arm_put`（put 模式）、`datasets/arm_push`（push 模式）
- 与训练 `act_train.sh {pick|put|push}` 的 `REPO_ID` 一一对应

### 2.3 单场景调试

```bash
python collect_tableside.py --mode pick --data_set_size 1 --auto -d
# --auto 自动跑完指定轮数; -d 调试日志; 不加 --auto 为手动控制 (空格=进入下一步)
```

---

## 3. 训练

### 3.1 SmolVLA

```bash
cd example/task_smolvla
bash smolvla_train.sh                      # 完整训练 (steps=50000)
bash smolvla_train.sh --steps 1000 --batch_size 8   # 快速测试
```

- 配置：`smolvla_train.yaml`（chunk_size=30、VLM 基座、save_freq=10000）
- **VLM 基座路径由 sh 自动覆盖**为本地 `ckpt/SmolVLM2-500M-Video-Instruct`
  （yaml 里是训练宿主 autodl 路径，勿手动改）
- lerobot 使用**环境安装版 0.3.2**（无需 submodules）
- `memory_fix.py` 自动注入（训练循环每 500 步 gc + 每 200 次解码 gc）
- **输出**：`outputs/smolvla_arm/checkpoints/{last,040000,...}/pretrained_model/`
- 训练前会 `rm -rf outputs/smolvla_arm`（防 FileExistsError），注意备份

### 3.2 ACT

```bash
cd example/task_act
bash act_train.sh pick                     # 抱取
bash act_train.sh put                      # 放下
bash act_train.sh push                     # 推入
bash act_train.sh pick --steps 1000 --batch_size 2   # 快速测试
```

- 配置：`act_train.yaml`（chunk_size=40、resnet18 backbone）
- `TORCH_HOME` 由 sh 自动指向 `ckpt/torch_home/`（backbone 缓存，免联网）
- **输出**：`outputs/act_pick/`、`outputs/act_put/`、`outputs/act_push/`

### 3.3 权重 → 推理目录（关键）

推理脚本读 `ckpt/`，训练产出在 `outputs/`，**需手动拷贝/软链**（sh 末尾有提示）：

```bash
# SmolVLA（替换前先备份旧权重）
cp -r outputs/smolvla_arm/checkpoints/last/pretrained_model \
      ckpt/smolvla_arm/checkpoints/last/

# ACT
cp -r outputs/act_pick/checkpoints/last/pretrained_model \
      ckpt/act_pick/checkpoints/last/
```

---

## 4. 推理测试

### 4.1 SmolVLA

```bash
cd example/task_smolvla
python smolvla_infer.py -d                 # 交互式渲染窗口
python smolvla_infer.py --use_gs -d        # 高斯渲染（更真实）
```

- 加载 `ckpt/smolvla_arm/checkpoints/last/pretrained_model`
  （`last` 是符号链接 → 最新 checkpoint）
- 每 episode：随机盒子 → PICK（≤600 步）→ HOLD 2s → PUT（≤800 步）→ 计数
- `-d` 每 30 步打印 `box_z / ee_z / grip`，Ctrl+C 退出

### 4.2 ACT

```bash
cd example/task_act
python act_infer_te.py                     # pick→put 连续流程（两模型切换）
python act_infer.py --episodes 3           # 简化版（early-stop 收敛判定）
```

- 加载 `ckpt/act_pick/` + `ckpt/act_put/`（TE 版每 episode 加载两次）
- 成功判定：双臂动作收敛（δ_arm < 阈值连续 N 次）→ early-stop

### 4.3 与真机 client 推理的关系

`example/` 的推理脚本是**仿真验证**用途（验证训练出的权重有效）；
真机运行走 `client.py` 状态机 + `policy/smolvla/`（runner + process 子进程），
两者共享同一 ckpt 目录与推理语义（n_action_steps=chunk、比例插值 1.6、收敛判定）。

---

## 5. 路径速查

| 内容 | 路径 |
|---|---|
| SmolVLA 数据集 | `datasets/move_arm/` |
| ACT 数据集 | `datasets/arm_pick/` `datasets/arm_put/` `datasets/arm_push/` |
| SmolVLA 训练输出 | `outputs/smolvla_arm/` |
| ACT 训练输出 | `outputs/act_{pick,put,push}/` |
| SmolVLA 推理权重 | `ckpt/smolvla_arm/checkpoints/last/pretrained_model/` |
| ACT 推理权重 | `ckpt/act_{pick,put,push}/checkpoints/last/pretrained_model/` |
| VLM 基座 | `ckpt/SmolVLM2-500M-Video-Instruct/` |
| backbone 缓存 | `ckpt/torch_home/` |
| 场景资产 | `models/3dgs/`（ply）+ `models/mjcf/task_scene/`（xml） |

---

## 6. 常见问题

| 问题 | 解决 |
|---|---|
| `Ninja is required to load C++ extensions` | 用 `conda run -n discoverse python ...` 或激活环境后运行（PATH 需含 ninja） |
| `ModuleNotFoundError: discoverse.envs.scene_alignment_gui` | 包不完整，重新拷贝 `DISCOVERSE/discoverse/envs/` 下缺失模块 |
| 训练时 `vlm_model_name` 报 autodl 路径 | 检查 smolvla_train.sh 的 `--policy.vlm_model_name` 覆盖（指向 `ckpt/SmolVLM2-500M-Video-Instruct`） |
| 训练找不到数据集 | 确认 `data/<repo_id>/meta/` 存在；采集用 `collect_hand.sh`（含 `--data_idx` 续采） |
| ACT 训练卡在下载 | `TORCH_HOME` 已自动指向 `ckpt/torch_home`（resnet18 缓存 45M）；仍下载说明缓存缺失 |
| 推理没有窗口 | `DISPLAY` 未设置；服务器上可改 `cfg.headless = True`（脚本内 build_task_config） |
| 权重拷贝后推理报 config 错误 | `last` 是软链，确认目标 checkpoint 目录含 `config.json` + `model.safetensors` |
