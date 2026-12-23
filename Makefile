.PHONY: check style types border test package

check: style types border test package

style:
	uv run ruff format --check
	uv run ruff check

types:
	uv run ty check

border:
	uv run lint-imports

test:
	uv run pytest --cov

# Installs the finished package alone, without any development tool.
package:
	uv build --quiet --clear
	uv run python -m zipfile --list dist/*.whl | grep --quiet licenses/LICENSE
	uv run --quiet --isolated --no-project --with dist/*.whl faintpath --version
