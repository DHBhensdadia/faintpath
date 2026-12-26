# "make check" runs everything the automatic checks on GitHub run.
.PHONY: check style types border workflows test package

check: style types border workflows test package

style:
	uv run ruff format --check
	uv run ruff check

types:
	uv run ty check

border:
	uv run lint-imports

workflows:
	uv run zizmor --offline --quiet .github

test:
	uv run pytest --cov --numprocesses auto --dist worksteal

# Installs the finished package alone, without any development tool.
package:
	uv build --quiet --clear
	uv run python -m zipfile --list dist/*.whl | grep --quiet licenses/LICENSE
	uv run --quiet --isolated --no-project --with dist/*.whl faintpath --version
	uv run --quiet --isolated --no-project --with dist/*.whl python -c "from faintpath import catalogues, halo, reflection, shapes; reflection.wavelengths(); shapes.corrections(); halo.Halo.of(1); catalogues.sensitivity(catalogues.BANDS[0])"
