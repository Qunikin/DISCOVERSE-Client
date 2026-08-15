# agent — 语言指令控制模块

> 通过 `core/core.yaml` 的 `use_agent: true` 启用。启用后机器人**不再接收 server
> 下发的 `/material/instruction`**，改由**客户端本地终端输入中文指令**驱动：
> LLM 规划 → 模板渲染 → 状态机执行 → 多轮循环。

## 目录

- [快速开始](#快速开始)
- [工作流程](#工作流程)
- [目录结构](#目录结构)
- [任务模板](#任务模板)
- [配置](#配置)
- [LLM 规划与校验](#llm-规划与校验)
- [中断机制](#中断机制)
- [测试](#测试)
- [常见问题](#常见问题)

## 快速开始

```bash
# 1. 安装依赖 (langchain 全家 + pynput)
pip install -e ".[agent]" "pynput>=1.7.0"     # 或 make agent-deps

# 2. 修改 core/core.yaml 启用 agent 模式
use_agent: true

# 3. 启动 (本地 conda 环境或 docker client-final 镜像)
python3 client.py
```

启动后终端提示：

```
[agent] 语言指令模式已启动。输入中文任务指令开始执行; 输入 ('exit', 'quit', '退出', 'q') 退出。
```

输入指令示例：

| 输入 | 解析结果 |
|---|---|
| 把桌面的粉色盒子放到货架第4层 | `taskA` box_pink → shelf(3) |
| 把货架第3层的棕色盒子放到桌面左侧 | `taskB` level=3, box_brown → table('left') |
| 把桌面的黄色盒子放到货架第3层，然后把棕色盒子放到桌面右侧 | `taskA` + `taskD`（多任务连续执行） |
| 返回结束区 | `taskE`（无参数） |

任务执行完成后会再次进入等待态，**可继续输入下一条指令（多轮循环）**。

## 工作流程

```
┌─────────┐   中文指令   ┌────────┐   JSON   ┌──────────┐   plan   ┌──────────┐
│ 终端输入 │ ──────────▶ │ planner │ ──────▶ │ renderer │ ───────▶ │ controller│
│(controller)│           │ (LLM)  │ 校验通过  │ (渲染写盘) │         │ (置 pending)│
└─────────┘              └────────┘          └──────────┘          └──────────┘
                                                                       │
                                                                       ▼
┌─────────┐   reload()   ┌──────────────┐   执行    ┌───────────────┐
│ SequenceRunner │ ◀────── │ robot._tick │ ────────▶ │ state_sequence │
│ (状态机)   │             │ _agent_tick │ 每帧推进  │ _agent.yaml    │
└─────────┘              └──────────────┘          └───────────────┘
```

1. **IDLE**：`controller` 线程阻塞 `input()` 等待中文指令（`exit`/`q` 退出）
2. **规划**：`planner.plan()` 调 LLM（langchain，OpenAI 兼容），LLM 输出
   `{"tasks": [{"template": "taskA", "params": {...}}]}`，经**强校验**（模板白名单、
   参数枚举）后返回；校验失败自动重试，仍失败提示重输
3. **渲染**：`renderer.render_multi()` 读模板 → 替换占位符 → 多任务重编号
   （task0..N-1）→ **原子写** `state_sequence_agent.yaml`（写前做 yaml + 字段
   白名单预校验）
4. **执行**：`robot._agent_tick` 检测到 `task_pending` → `seq.reload()` 加载最新
   文件 → 清感知缓存 → `pub.enable()` → 状态机逐步执行
5. **完成**：`seq.all_done` → 停车 + `pub.disable()` → `notify_done()` 回 IDLE →
   等待下一条指令

## 目录结构

```
agent/
├── __init__.py       # 模块说明 + 主循环集成点
├── config.py         # 配置加载器 (外部 agent.yaml, 强制完整, 缺键报错)
├── agent.yaml        # ★ 外部配置 (LLM/模板/中断/重试; 含 API Key, 已 gitignore)
├── llm.py            # LLM 客户端 (langchain init_chat_model + JSON 提取 + 重试)
├── renderer.py       # 模板渲染 (占位符替换/多任务拼接/原子写/白名单预校验)
├── planner.py        # LLM 规划 (模板清单 → 结构化 JSON → 强校验)
├── controller.py     # 输入/中断线程 (IDLE 收指令 ↔ RUNNING 监听中断, 多轮循环)
├── task/             # ★ 任务模板 (taskA~F.yaml + debug/ 渲染示例 + format.yaml 字段说明)
└── example/          # 参考项目 (langchain_agent1/policy_runners, 不参与运行)
```

## 任务模板

`task/taskA~F.yaml` 是**带占位符的模板**，覆盖 6 种搬运场景：

| 模板 | 场景 | 参数 |
|---|---|---|
| taskA | 桌面 → 货架 | `target_body`, `level` |
| taskB | 货架 → 桌面侧 | `level`, `target_body`, `side` |
| taskC | 白障顶 → 货架侧 | `target_body`, `level`（渲染 `shelf_left`） |
| taskD | 桌面 → 桌面侧 | `target_body`, `side` |
| taskE | 返回结束区 | 无 |
| taskF | 货架 → 货架 | `level`, `target_body`, `level_to` |

占位符 → 渲染值：

| 占位符 | 渲染为 | 示例 |
|---|---|---|
| `<target_body>` | `box_pink` / `box_yellow` / `box_brown` | `target: box_pink` |
| `<shelf(x)>` | `shelf(1\|2\|3)` | `target: shelf(3)` |
| `<shelf_left(x)>` | `shelf_left(1\|2\|3)`（taskC） | `target: shelf_left(1)` |
| `<shelf(y)>` | `shelf(1\|2\|3)`（taskF 目标层） | `target: shelf(3)` |
| `<table(x)>` | `"table('left'\|'right')"` | `target: "table('right')"` |

> 层号映射：`level` 是**层板序号**（可用层板 3 块）
> `第二/三/四层` = `1/2/3`（1 基索引，即"第 N 层" → level=N-1；`shelf(i)` 与
> `control/pathfinding.py` 的 `SHELF_BOARD_ZS` 对齐，`shelf(3)` = 货架第 4 层）。

新增模板步骤：在 `agent/task/` 放 `taskX.yaml`（首行 `#*taskX 描述` + `task0:` 步骤），
并在 `renderer.TEMPLATE_PARAMS` 注册所需参数即可，planner 会自动提取。

## 配置

编辑 `agent/agent.yaml`（重启生效；**必须完整**——缺失/缺键/解析失败会直接报错，
不会回退默认值）：

```yaml
llm:
  model: <模型名>                          # 主模型 (例: qwen3-vl-8b-instruct-xxxx)
  base_url: https://dashscope.aliyuncs.com/compatible-mode/v1
  api_key: <API Key>                      # 也可用环境变量 LLM_API_KEY 覆盖
  temperature: 0.0

llm_bak:
  model: <模型名>                          # 备用模型 (主模型失败时自动切换)
  base_url: <地址>                        # 例: https://api.deepseek.com
  api_key: <API Key>
  temperature: 0.0

task:
  dir: task                                  # 模板目录 (相对 agent 包)
  output_yaml: state_sequence_agent.yaml     # 渲染输出 (相对部署 cwd)

interrupt:
  key: x                                    # pynput 全局中断键 (x)
  words: [stop, 中断, 停下]                   # 终端降级中断关键字
  exit_words: [exit, quit, 退出, q]           # 退出 agent 线程

retries:
  llm: 2                                     # LLM 调用重试
  plan: 1                                    # 规划校验重试
```

> **llm_bak 备用模型**: 主模型连接失败/解析失败时自动切换 (llm.py 逐次回退),
> 可选配置 — 不写该段则只有主模型。

> ⚠️ `agent.yaml` 含 API Key，已被 `.gitignore` 排除；部署时需单独拷贝。

## LLM 规划与校验

`planner.plan()` 的可靠性由多层保证：

1. **规则拆解**：`parse_multiple_tasks()` 先用连接词/标点把连在一起的多任务
   指令拆成子任务列表（"…，然后把…"→2 个子任务）
2. **prompt 约束**：系统提示限定"只输出 JSON"；模板目录与参数取值枚举动态
   注入 prompt（新增模板无需改 prompt）
3. **结构化解析**：`llm.chat_json()` 从回复中用括号配对提取 JSON 块，容忍
   前后多余文字
4. **强校验**：`renderer.validate_params()` 白名单校验——
   - 模板必须是 `taskA~F` 之一
   - 参数必须齐全、无多余
   - 值必须在枚举内（`box_pink/yellow/brown`、`1/2/3`、`left/right`）
5. **规则修正**：`validate_and_fix_plan()` — LLM 漏拆任务时用规则补充、
   非法模板/参数用规则重新提取
6. **规则回退**：LLM 完全失败（网络/输出不合法）→ `generate_plan_by_rules()`
   纯规则生成（含参数默认值补齐），仍失败才返回 `None` 提示重输

**非法值永远不会进入渲染/执行**（规则回退同样经过白名单校验）。

## 中断机制

任务执行期间中断方式（`agent.yaml` 配置 + 输入模式）：

1. **pynput 全局按键**（默认 `x`）：延迟导入、监听全局热键，无需聚焦终端
   - 容器内需要 X11 透传（`docker_client.sh` 已处理 `DISPLAY` + `/tmp/.X11-unix`）
   - 无 X / 平台不支持时自动降级（见 2）
2. **终端关键字**（默认 `stop`/`中断`/`停下`）：`controller` 线程 `select`
   非阻塞轮询 stdin，任务执行期间输入即中断
3. **WebUI 中断按钮**（`use_webui: true` 时）：`request_interrupt()` → 状态机
   同 pynput/stdin 路径处理

中断行为（`robot._agent_tick`）：

```
中断请求 → seq.abort() (清空剩余任务) → _hold_heading() (rotate 锁当前朝向稳住底盘)
        → notify_done() 回 IDLE → 等待下一条指令
```

## WebUI 输入 (use_webui: true)

`AgentController(input_mode="webui")` 时指令来自 WebUI 输入框（不读 stdin，
终端不再阻塞 input），提交/中断经 `submit()` / `request_interrupt()` 线程安全
投递；状态变化经 `on_state_change` 回调广播给前端（圆点/按钮实时更新）。
详见 [frontend/README.md](../frontend/README.md)。

中断后**不会**自动回结束区，机器人原地稳住等指令。

## 测试

```bash
make test          # 全部测试 (本地, 含 tests/test_agent_*)
make test-docker   # docker v4 容器内测试
```

相关测试：

| 文件 | 覆盖 |
|---|---|
| `tests/test_agent_renderer.py` | 占位符替换、多任务重编号、原子写、字段白名单 |
| `tests/test_agent_planner.py` | FakeLLM 规划解析、校验拒绝、重试 |
| `tests/test_agent_controller.py` | 状态机流转、中断消费、pynput 降级 |
| `tests/test_agent_integration.py` | `_agent_tick` 全链路（加载/执行/多轮/中断） |
| `tests/test_sequence.py` | `SequenceRunner.reload/abort` |

## 常见问题

**Q: LLM 返回 404 model_not_found？**
A: 模型不存在或 API Key 无权限。微调模型需要**创建该模型的工作空间对应的
API Key**；确认模型名完整（dashscope 专属模型后缀通常为较长 hex）。

**Q: 多任务指令只解析出一个任务？**
A: 已由规则补充机制解决：`planner` 先拆解子任务列表，LLM 漏拆时用
`validate_and_fix_plan()` 按规则补齐缺失任务（"…，然后把…"→taskA+taskD）。
LLM 完全失败时还有 `generate_plan_by_rules()` 纯规则回退。

**Q: 容器内 pynput 不可用？**
A: 容器无 DISPLAY 时会自动降级为终端关键字中断（打印提示）。
如需全局按键：确保宿主有 X server，且 `docker_client.sh` 的 X11 透传生效。

**Q: agent 模式下 server 指令还生效吗？**
A: 不生效。`use_agent: true` 时 `ros/io.py` 不订阅 `/material/instruction`，
任务来源唯一：客户端终端输入。

**Q: 如何切换回状态机模式？**
A: `core/core.yaml` 中 `use_agent: false`，重启 client 即可。
