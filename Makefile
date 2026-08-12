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
#   make test-docker  # docker 容器内跑单测 (挂载 :ro, 需 material_sorting:offline-client)

PYTHON ?= python3

.PHONY: check lint type test compile format test-docker

check: compile lint type test
	@echo "✔ make check 全部通过"

compile:
	$(PYTHON) -m compileall -q client.py robot.py perception.py ros core control \
		discoverse tests yolo policy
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

# ── docker 容器内测试 (挂载 :ro, 与部署一致) ─────────────────────────
# 需要镜像 material_sorting:offline-client (同 docker_client.sh);
# PYTHONDONTWRITEBYTECODE=1: 挂载 :ro 时禁止写 pyc
test-docker:
	@docker image inspect material_sorting:offline-client >/dev/null 2>&1 || \
		(echo "⚠ 镜像 material_sorting:offline-client 不存在, 跳过" && exit 0)
	docker run --rm --network host --name material_sorting_test \
		-v $(CURDIR):/workspace/baseline:ro \
		-e PYTHONDONTWRITEBYTECODE=1 \
		material_sorting:offline-client \
		bash -c 'cd /workspace/baseline && \
			python3 -m unittest discover -s tests -t . && \
			echo "✔ docker 内测试通过"'
