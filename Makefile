.PHONY: install init clear help

help:
	@echo "可用命令："
	@echo "  make init    初始化项目环境"
	@echo "  make clear   删除"
	@echo "  make run-{filename}  运行tq.py(支持%)"

install:
	curl -LsSf https://astral.sh/uv/install.sh | sh
	@echo '请运行以下命令使 uv 在当前终端生效：'
	@echo 'export PATH="$$HOME/.local/bin:$$PATH"'

init:
	uv venv --python 3.12.2 --clear
	uv pip install --python .venv -r requirements.txt

clear:
	rm -rf .venv

run-%:
	uv run python $*.py $(ARGS)
