# "make check" and "make oldest" run everything the automatic checks on GitHub run.
.PHONY: check style types border workflows test oldest package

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

# Runs the tests with the oldest libraries that pyproject.toml allows.
oldest:
	mkdir -p dist
	uv pip compile --quiet --resolution lowest-direct --python 3.13 --group dev pyproject.toml --output-file dist/oldest.txt
	uv run --isolated --no-project --python 3.13 --with-requirements dist/oldest.txt --with-editable . pytest --numprocesses auto --dist worksteal

# Installs the finished package alone, without any development tool.
package:
	uv build --quiet --clear
	uv run python -m zipfile --list dist/*.whl | grep --quiet licenses/LICENSE
	uv run --quiet --isolated --no-project --with dist/*.whl faintpath --version | tee dist/versions.txt
	uv run faintpath --version | grep "^source " | grep --quiet --line-regexp --file=- dist/versions.txt
	uv run --quiet --isolated --no-project --with dist/*.whl python -c "from faintpath import catalogues, focal_plane, halo, reflection, shapes; focal_plane.detector_map(); reflection.wavelengths(); shapes.corrections(); halo.Halo.of(1); catalogues.sensitivity(catalogues.BANDS[0])"
