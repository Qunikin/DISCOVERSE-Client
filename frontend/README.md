# WebUI 控制台 (frontend/webui)

内嵌于 client.py 进程的 Web 控制台: 实时三路相机 + 日志滚动 + Agent 指令输入。
FastAPI + WebSocket, 零独立进程 (uvicorn daemon 线程), 无 cv_bridge 依赖。

## 快速开始

```bash
# 1. 配置开关 (core/core.yaml)
use_agent: true
use_webui: true

# 2. 启动 (docker_client_final.sh)
./client/docker_client_final.sh

# 3. 浏览器访问
http://<宿主机IP>:7860   # 端口由 core/core.yaml 的 webui_port 控制
```

client-final 镜像 (`material_sorting:client-final`) 已内置 fastapi/uvicorn 依赖;
本地开发装 `make webui-deps`。

## 功能

| 功能 | 说明 |
|---|---|
| 三路相机 | Head 大窗 (4:3) + 左/右腕画中画 (3:4, 旋转 90° 对齐物理朝向) |
| 日志 | info/manip/policy/stdout 四路文件 tail, 限速防刷爆 |
| Agent 指令 | 中文指令输入 (`use_agent: true` 时可用), 执行中可中断 |
| 状态圆点 | Agent 输入框右上角: 红=不可用, 绿=空闲, 蓝=运行中 |
| 项目说明 | 顶栏按钮查看 README.md (内置 markdown 渲染) |

## 架构

```
client.py (主进程)
 ├── robot.py (MaterialSortingClient, rclpy 单线程 executor)
 │    └── _init_webui() → WebUiHub(robot, agent_controller)
 │         ├── 图像订阅 ×3 (回调只存零拷贝视图, 微秒级)
 │         ├── 编码线程 (旋转/翻转/JPEG, 有客户端才编码)
 │         └── 日志 tail 线程 (0.3s 轮询增量行)
 └── uvicorn daemon 线程 → FastAPI (create_app(hub))
      ├── /           静态页 (static/)
      ├── /api/health 状态摘要
      ├── /api/readme README.md 文本
      └── /ws         WebSocket (帧 + 事件)
```

### 线程模型 (关键约束)

- **图像回调与 24Hz 主循环同在 rclpy 单线程 executor** — 回调只做
  `np.frombuffer` 零拷贝视图 (微秒级), 旋转/翻转/JPEG 编码全部在编码线程。
  这是"webui 打开后抱取不稳定"问题的修复核心 (原实现回调里 rot90 拷贝
  921KB/帧 × 90 次/s, 挤占主循环 → IK 反馈抖动)。
- **无浏览器客户端时编码线程完全空闲** — 不空转吃 CPU。

### WebSocket 协议

二进制帧 (服务端 → 客户端):

```
[首字节通道] + [JPEG 数据]
  0x00 = head    0x01 = left    0x02 = right
```

JSON 事件 (服务端 → 客户端): `{"type": str, "payload": dict}`

| type | payload | 说明 |
|---|---|---|
| state | {agent_enabled, agent_state} | 连接时推送 + agent 状态变化实时广播 |
| log | {line} | 日志行 (带 [info]/[stdout]/[manip]/[policy] 前缀) |
| ack | {ok, message} | 客户端命令回执 |

JSON 命令 (客户端 → 服务端): `{"type": str, "payload": dict}`

| type | 说明 |
|---|---|
| agent_submit | {line: 中文指令} → AgentController.submit |
| agent_interrupt | 中断当前任务 → AgentController.request_interrupt |
| ping | 健康检查 → {ok: true} |

### 队列策略

每个浏览器连接一个 `WsClient` (有界队列 300): 满时**优先丢最旧视频帧**
(可丢弃), JSON 事件尽量保留 — 网络慢时画面降帧但日志/状态不丢。

## 目录结构

```
frontend/
├── __init__.py
└── webui/
    ├── __init__.py
    ├── hub.py       # WebUiHub: 客户端管理 + 图像/日志/agent 桥接
    ├── server.py    # FastAPI 应用 (create_app)
    └── static/
        ├── index.html
        ├── style.css
        └── app.js   # 帧解析 (Uint8Array 取通道) / markdown 渲染
```

## Agent 集成

- `core/core.yaml` 的 `use_agent: true` 时 robot 注入 AgentController 到 hub → 输入框可用,
  状态圆点绿 (空闲) / 蓝 (运行中)。
- `use_agent: false` 时输入框禁用, 占位符 "agent 不可用", 圆点红。
- AgentController 的 `on_state_change` 回调由 hub 注册 → 状态变化实时
  广播 state 事件 (中断按钮随状态启用/禁用)。
- 中断按钮 = `request_interrupt()` → 主循环 `_agent_tick` 消费 →
  `seq.abort()` + 锁当前朝向稳住底盘。

## 图像处理细节

- 解码: `np.frombuffer` 零拷贝 (与 policy 同源), 支持 bgr8/rgb8。
- 腕部旋转: left 逆时针 90° (np.rot90 k=1), right 顺时针 90° (k=-1),
  与物理安装朝向对齐; PiP 容器 3:4 竖屏无黑边。
- 编码: 10fps/路节流, JPEG quality 70。
- 排障: 收到首帧打印 `[webui] 收到首帧: head bgr8 640x480` (stdout.log)。

## 测试

```bash
make test          # 本地 (含 tests/test_webui_server.py 23 例)
make test-docker   # client-final 镜像内
```

覆盖: agent 桥接 / 状态回调广播 / 图像回调零拷贝 / 腕部旋转 /
队列满丢帧保事件 / 日志 tail 增量与轮转 / FastAPI 端点 (health/readme/ws)。

## 常见问题

- **画面黑屏**: 确认浏览器 `ws.binaryType = "arraybuffer"` (app.js 已设);
  帧首字节必须转 `Uint8Array` 取 (ArrayBuffer 无数字索引)。
- **抱取不稳定**: 确认镜像为 client-final 且 hub.py 回调只存视图 (旧版回调 rot90
  挤占主循环)。
- **端口占用**: 改 `core/core.yaml` 的 `webui_port` 后重启。
- **agent 不可用**: `core/core.yaml` 设 `use_agent: true`。
