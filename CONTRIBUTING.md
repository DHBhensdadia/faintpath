# Contributing

Bug reports, questions and pull requests are welcome. For a larger change, please open an issue first, so nobody works in vain.

## Set up

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and `make`. This installs everything and runs all checks:

```bash
git clone https://github.com/DHBhensdadia/faintpath
cd faintpath
make check
```

`make style`, `make types`, `make test` and the other names in the [Makefile](Makefile) run one check alone. `uv run ruff format` and `uv run ruff check --fix` repair most style problems. The same checks run on GitHub for every pull request, and `make oldest` as well: all tests with the oldest libraries that `pyproject.toml` allows.

## Making a change

1. Start a branch from `main`. Its name says what it is about: `feat/image-reader`, `fix/wavelength-offset`, `docs/method`.
2. Keep one topic per pull request, together with its tests.
3. Write commit subjects as an instruction of up to 72 characters: *Read only the needed rows of an image*. Use the body to explain why, when that is not obvious.
4. Merge when all checks are green.

## Rules for the science

- **Numbers need evidence.** A change that affects a result states the old and the new value, and the data they were measured on.
- **A search engine is judged by the benchmarks.** Show the output of `faintpath bench compare` for all open fields, also where the change makes things worse. [benchmarks/README.md](benchmarks/README.md) explains how, and why the locked fields are only for final checks.
- **Compare with an independent source** where one exists, for example Gaia for positions or JPL Horizons for the solar system.
- **Do not loosen a test** to make a change pass. If a limit was wrong, explain why in the pull request.
- **Every value has a unit and an uncertainty**, or says clearly that it is an assumption.
- **The engine stands alone.** `src/faintpath` never imports a web framework, a database driver or the web service. `make border` checks this.

## Data

Do not commit SPHEREx images or other downloaded data. Tests that need real images should read a small part of a public file, or build an artificial image.

## Reporting a problem

Please include the output of `faintpath --version`, the position and time you searched, and the full error message.

Report security problems privately, as described in [SECURITY.md](SECURITY.md).
