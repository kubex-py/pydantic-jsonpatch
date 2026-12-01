# Contributing

## Development setup

Tools are pinned in `mise.toml` (Python 3.10–3.15, uv, pre-commit):

```bash
mise run setup   # uv sync + the pre-commit hook
mise run ci      # ruff, mypy and pytest, like CI
```

Without mise, use `uv sync`, `uv run ruff check .`, `uv run mypy src tests` and `uv run pytest`.

mise doesn't provide the free-threaded interpreters. To run the tests on 3.14t or 3.15t like CI, let uv use its own, in a separate environment:

```bash
UV_PROJECT_ENVIRONMENT=/tmp/venv-3.14t uv run --managed-python --frozen --python 3.14t pytest
```

## Docs

```bash
mise run docs:serve   # live preview at http://127.0.0.1:8000/
mise run docs:build   # strict build, the same as CI
```

Pages live under `docs/`. The API reference is rendered from the docstrings (Google style) by mkdocstrings, so change the docstrings rather than `docs/reference/`.

## CI and publishing

- `ci.yaml` runs the organization's reusable workflow (`kubex-py/.github`): pre-commit, ruff, mypy, pytest on Python 3.10–3.15 and free-threaded 3.14t and 3.15t, and a strict docs build. A second job runs pytest with pydantic 2.0, the declared minimum, and with the latest pydantic 2.
- `publish-test.yaml` publishes a `.dev` build of every pull request to TestPyPI.
- `publish.yaml` publishes to PyPI when a `v*` tag is pushed. The tag must be on `main` and match `VERSION` in `src/pydantic_jsonpatcher/__version__.py`.
- `docs.yaml` deploys the site to GitHub Pages on every push to `main`. There is one version of the docs: the latest `main`.
