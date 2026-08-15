# 文旅搬运客户端 — 开发辅助 Makefile
#
# 零依赖设计: 核心检查 (compileall + unittest) 只用 Python 标准库,
# 任何环境 (conda / docker / CI) 都能运行。ruff / mypy / pytest 存在时
# 自动启用, 缺失时跳过并提示 (不阻塞)。
#
# 用法:
#   make check        # 全部检查 (推荐, 提交前必跑)
#   make lint         # ruff (缺失则跳过)
#   make type         # mypy  (缺失则跳过)
#   make test         # pytest, 缺失则回退 python -m unittest
#   make compile      # compileall 语法检查 (总是执行)
#   make format       # ruff format (缺失则跳过)
#   make agent-deps   # 安装 agent 依赖 (langchain 全家 + pynput)
#   make webui-deps   # 安装 webui 依赖 (fastapi + uvicorn)
#   make test-docker  # docker 容器内跑单测

# 本地 conda discoverse 环境: make PYTHON=/home/qunikin/miniconda3/envs/discoverse/bin/python test
PYTHON ?= python3
# docker 测试镜像 (client-final = v4 + 启动命令 CMD/ENV 固化)
IMAGE ?= material_sorting:client-final

.PHONY: check lint type test compile format agent-deps webui-deps test-docker

check: compile lint type test
	@echo "✔ make check 全部通过"

compile:
	$(PYTHON) -m compileall -q client.py robot.py perception.py ros core control \
		discoverse tests yolo policy agent frontend
	@echo "✔ compileall 语法检查通过"

lint:
	@if command -v ruff >/dev/null 2>&1; then \
		ruff check . && echo "✔ ruff 检查通过"; \
	else \
		echo "⚠ ruff 未安装, 跳过 lint (安装: pip install ruff)"; \
	fi

type:
	@if command -v mypy >/dev/null 2>&1; then \
		mypy . && echo "✔ mypy 类型检查通过"; \
	else \
		echo "⚠ mypy 未安装, 跳过 type (安装: pip install mypy)"; \
	fi

test:
	@if command -v pytest >/dev/null 2>&1; then \
		$(PYTHON) -m pytest tests -q && echo "✔ pytest 通过"; \
	else \
		$(PYTHON) -m unittest discover -s tests -t . -v && echo "✔ unittest 通过"; \
	fi

format:
	@if command -v ruff >/dev/null 2>&1; then \
		ruff format . && echo "✔ ruff format 完成"; \
	else \
		echo "⚠ ruff 未安装, 跳过 format (安装: pip install ruff)"; \
	fi

# ── agent 依赖 (LLM 规划 + 全局中断键) ───────────────────────────────
# 与 pyproject.toml [agent] extra + lidar(pynput) 对齐; v3 镜像已内置。
agent-deps:
	$(PYTHON) -m pip install -e ".[agent]" "pynput>=1.7.0"
	@echo "✔ agent 依赖安装完成"

# ── webui 依赖 (FastAPI + uvicorn, 内嵌 client.py 进程) ──────────────
# 与 Dockerfile.webui 对齐; client-final 镜像已内置。
webui-deps:
	$(PYTHON) -m pip install "fastapi>=0.115" "uvicorn[standard]>=0.30"
	@echo "✔ webui 依赖安装完成"

# ── docker 容器内测试 (挂载 :ro, 与部署一致) ─────────────────────────
# 默认镜像 material_sorting:client-final;
# 可用 make test-docker IMAGE=material_sorting:offline-client_v4 指定旧镜像。
test-docker:
	@docker image inspect $(IMAGE) >/dev/null 2>&1 || \
		(echo "⚠ 镜像 $(IMAGE) 不存在, 跳过" && exit 0)
	docker run --rm --network host --name material_sorting_test \
		-v $(CURDIR):/workspace/baseline:ro \
		-e PYTHONDONTWRITEBYTECODE=1 \
		$(IMAGE) \
		bash -c 'cd /workspace/baseline && \
			python3 -m unittest discover -s tests -t . && \
			echo "✔ docker 内测试通过"'
