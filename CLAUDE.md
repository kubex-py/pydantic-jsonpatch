# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`pydantic-jsonpatcher` is a set of Pydantic 2.x models for JSON Patch (RFC 6902) documents. Paths are `JsonPointer` values from `pydantic-jsonpointer` (the sibling repo kubex-py/pydantic-jsonpointer). The package builds, validates, parses, serializes and applies patches.

## Toolchain

Dev tooling is pinned through `mise.toml` (Python 3.11–3.15, `uv` latest, `pre-commit` 4). `UV_NO_MANAGED_PYTHON=true` makes `uv` use the mise-provided interpreters. Always run tools through `uv run`, so the locked environment from `uv.lock` is used.

- Sync deps: `uv sync`
- Type check (strict mypy with the `pydantic.mypy` plugin): `uv run mypy src tests`
- Lint and format: `uv run ruff check .` and `uv run ruff format --check .`
- Tests: `uv run pytest`; a single test: `uv run pytest tests/test_models.py::test_name`
- Docs: `mise run docs:serve`, `mise run docs:build` (strict)
- Build: `uv build`

The version lives in `src/pydantic_jsonpatcher/__version__.py` (`VERSION`), read by hatch. Bump it there, not in `pyproject.toml`.

## Architecture

- `models.py`: one model per operation (`JsonPatchAdd`, `JsonPatchRemove`, `JsonPatchReplace`, `JsonPatchMove`, `JsonPatchCopy`, `JsonPatchTest`). Each has a `Literal[Operation.X]` `op` with a default, so the op is implied when constructing in Python.
- `JsonPatchOperation` is the `Annotated[Union[...], Field(discriminator="op")]` union of the six. `JsonPatch` is a `RootModel[list[JsonPatchOperation]]` with builder methods (`add`, `remove`, `replace`, `move`, `copy`, `test`) that append and return `self`, and `serialize()`, which is `model_dump_json(by_alias=True)`.
- `from` is a Python keyword: `JsonPatchMove` and `JsonPatchCopy` declare `from_: JsonPointer = Field(alias="from")` and accept both names through `ConfigDict(populate_by_name=True)`. Don't switch to `validate_by_name`/`validate_by_alias`: they need pydantic>=2.11, and the floor is 2.0. Serializing without `by_alias=True` writes `from_`, which is not valid JSON Patch.
- `JsonPatchMove` rejects a `from` that is a proper prefix of `path` (RFC 6902 §4.4), comparing `JsonPointer.tokens`.
- `_apply.py` implements `JsonPatch.apply()`. It works on a copy (so a failed patch needs no rollback) in which no two locations share an object, goes through pydantic-jsonpointer's `resolve`, and validates the model fields that changed after the last operation, innermost model first. Each changed field is validated once, through the model's own core schema, and the model validators run after the last one. Models around the changed one are not validated. Before that no validator runs on the copy, and no serializer of a model on a changed one, as its fields can hold plain JSON: what has to be known earlier comes from the original model (`_Record.origin`), or a copy of it. A part of a field can only be changed if the original value validates to itself (`check_stable`), and a changed model must do so when a field around it changed too (`_check_stable_model`). `models.py` imports it lazily, since it imports the operation models.
- `errors.py`: `JsonPatchError` for an operation that can't be applied (wrapping the pointer error), and its subclass `JsonPatchTestFailedError`. pydantic's `ValidationError` is raised as is.
- `tests/json_patch_tests/` is the vendored json-patch-tests suite (Apache-2.0); don't edit it.
- `JsonPatch.copy` overrides pydantic's deprecated `BaseModel.copy` on purpose (hence the `type: ignore[override]`).
- `constants.py`: `HTTP_CONTENT_TYPE_HEADER = "application/json-patch+json"`, also `JsonPatch.content_type_header` (a `ClassVar`, not a field). Per kubex-py/.github#7 (D5) the library stays generic: `serialize()` takes no arguments, and kubex adapts its request builder to it.

## Public API

`src/pydantic_jsonpatcher/__init__.py` re-exports the names in `__all__`. kubex (kubex-py/kubex) will use this package instead of its own `kubex.core.json_patch` (the MIG epic), so treat the public names and their behaviour as an API: see PATCH-4 (#5) for the parity work.
