# 任务模板说明 (agent/task)

LLM 规划层把中文指令映射到以下 6 个任务模板 (taskA~F)，每个模板是一个
`*.yaml` 步骤序列（搬运动作编排），渲染时替换 `<>` 占位符生成
`state_sequence_agent.yaml` 执行。

## 模板一览

| 模板 | 动作 | 指令特征 | 参数 |
|---|---|---|---|
| taskA | 桌面 → 货架 | "把桌面的 X 盒子放到货架第 N 层" | `target_body`, `level` |
| taskB | 货架 → 桌面侧 | "把货架第 N 层的 X 盒子放到桌面左侧/右侧" | `level`, `target_body`, `side` |
| taskC | 白障顶 → 货架侧 | "把白障顶部的 X 盒子放到货架第 N 层长方体障碍物左侧" | `target_body`, `level` |
| taskD | 桌面 → 桌面侧 | "把桌面的 X 盒子放到桌面左侧/右侧" | `target_body`, `side` |
| taskE | 返回结束区 | "返回结束区" | 无 |
| taskF | 货架 → 货架 | "把货架第 N 层的 X 盒子放到货架第 M 层" | `level`, `target_body`, `level_to` |

## 参数取值

| 参数 | 合法值 | 说明 |
|---|---|---|
| `target_body` | `box_pink` / `box_yellow` / `box_brown` | 粉/黄/棕盒子 |
| `level` | `1` / `2` / `3` | 层板序号: 第2层=1, 第3层=2, 第4层=3 |
| `level_to` | `1` / `2` / `3` | taskF 目标层板序号 (同上) |
| `side` | `left` / `right` | 桌面左/右侧 |

> 注意: `level` 是**层板序号**不是用户说的层数——"第3层" → `level 2`。
> 用户说的层数减 1 即为 level。

## 举例任务

直接输入以下指令即可执行 (LLM 自动选模板填参数):

- 把桌面的粉色盒子放到货架第4层 → `taskA {box_pink, level 3}`
- 把货架第3层的棕色盒子放到桌面左侧 → `taskB {level 2, box_brown, left}`
- 把白障顶部的黄色盒子放到货架第2层的左侧 → `taskC {box_yellow, level 1}`
- 把桌面的棕色盒子放到桌面右侧 → `taskD {box_brown, right}`
- 返回结束区 → `taskE {}`
- 把货架第2层的粉色盒子放到货架第4层 → `taskF {level 1, box_pink, level_to 3}`

### 多任务连句

一句话可包含多个任务 (用"然后/接着/再"或逗号分隔):

- 把桌面的黄色盒子放到货架第3层，然后把棕色盒子放到桌面右侧
  → `taskA {box_yellow, level 2}` + `taskD {box_brown, right}`
- 把货架第3层的棕色盒子放到桌面左侧，然后返回结束区
  → `taskB {level 2, box_brown, left}` + `taskE {}`

## 模板文件

- `taskA.yaml` … `taskF.yaml` — 正式模板 (LLM 规划输出白名单)
- `format.yaml` — 步骤格式参考
- `debug/tmpA~F.yaml` — 调试用模板 (不参与 LLM 规划)
