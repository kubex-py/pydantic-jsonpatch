"""Applies the operations of a patch to a document."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any, assert_never

from pydantic import BaseModel, RootModel, TypeAdapter, ValidationError
from pydantic_core import to_jsonable_python
from pydantic_jsonpointer import JsonPointer, PointerError, resolve

from .errors import JsonPatchError, JsonPatchTestFailedError
from .models import (
    JsonPatchAdd,
    JsonPatchCopy,
    JsonPatchMove,
    JsonPatchOperation,
    JsonPatchRemove,
    JsonPatchReplace,
    JsonPatchTest,
)


def apply_operations(operations: Sequence[JsonPatchOperation], document: Any) -> Any:
    """Return a patched copy of `document`."""
    # Working on a copy makes the patch all-or-nothing: the caller's document is
    # never touched, so there is nothing to roll back when an operation fails.
    patcher = _Patcher(copy.deepcopy(document))
    for index, operation in enumerate(operations):
        try:
            patcher.apply(operation)
        except _TestFailed as exc:
            raise JsonPatchTestFailedError(str(exc), index, operation) from None
        except ValidationError:
            # From a model with validate_assignment=True; same as the final validation.
            raise
        except (PointerError, ValueError) as exc:
            raise JsonPatchError(str(exc), index, operation) from exc
    result = patcher.finish()
    if isinstance(document, BaseModel) and not isinstance(result, type(document)):
        # An operation on "" replaced the whole model.
        result = type(document).model_validate(result)
    return result


class _TestFailed(Exception):
    """Internal: the value of a `test` operation differs."""


class _Patcher:
    def __init__(self, document: Any) -> None:
        self._document = document
        # id of a model -> the model (so the id stays valid) and its changed fields.
        self._changed: dict[int, tuple[BaseModel, set[str]]] = {}

    def apply(self, op: JsonPatchOperation) -> None:
        match op:
            case JsonPatchAdd(path=path, value=value):
                self._add(path, copy.deepcopy(value))
            case JsonPatchRemove(path=path):
                self._remove(path)
            case JsonPatchReplace(path=path, value=value):
                self._replace(path, copy.deepcopy(value))
            case JsonPatchMove(from_=from_, path=path):
                self._move(from_, path)
            case JsonPatchCopy(from_=from_, path=path):
                self._add(path, copy.deepcopy(self._get(from_)))
            case JsonPatchTest():
                self._test(op)
            case _:
                assert_never(op)

    def finish(self) -> Any:
        """Validate the changed model fields and return the document."""
        self._validate(self._document, set())
        return self._document

    def _get(self, pointer: JsonPointer) -> Any:
        return resolve(self._document, pointer).get()

    def _add(self, pointer: JsonPointer, value: Any) -> None:
        if not pointer.tokens:
            self._document = value
            return
        resolve(self._document, pointer).add(value)
        self._mark_changed(pointer)

    def _replace(self, pointer: JsonPointer, value: Any) -> None:
        if not pointer.tokens:
            self._document = value
            return
        resolve(self._document, pointer).set(value)
        self._mark_changed(pointer)

    def _remove(self, pointer: JsonPointer) -> Any:
        if not pointer.tokens:
            msg = "cannot remove the whole document"
            raise ValueError(msg)
        value = resolve(self._document, pointer).remove()
        self._mark_changed(pointer)
        return value

    def _move(self, from_: JsonPointer, path: JsonPointer) -> None:
        value = self._get(from_)
        if from_.tokens == path.tokens:
            # No effect (RFC 6902, section 4.4), but the value must exist.
            return
        if path.tokens:
            self._remove(from_)
        self._add(path, value)

    def _test(self, op: JsonPatchTest) -> None:
        actual = to_jsonable_python(self._get(op.path), by_alias=True)
        if not _json_equal(actual, to_jsonable_python(op.value, by_alias=True)):
            msg = "the value differs"
            raise _TestFailed(msg)

    def _mark_changed(self, pointer: JsonPointer) -> None:
        """Record the innermost model field that contains the location."""
        innermost: tuple[BaseModel, str] | None = None
        for i in range(len(pointer.tokens)):
            value = resolve(
                self._document, JsonPointer.from_tokens(*pointer.tokens[:i])
            ).get()
            while isinstance(value, RootModel):
                innermost = (value, "root")
                value = value.root
            if isinstance(value, BaseModel):
                slot = resolve(
                    self._document, JsonPointer.from_tokens(*pointer.tokens[: i + 1])
                )
                innermost = (value, str(slot.key))
        if innermost is not None:
            model, field = innermost
            self._changed.setdefault(id(model), (model, set()))[1].add(field)

    def _validate(self, value: Any, seen: set[int]) -> None:
        """Validate changed fields of the models in `value`, innermost first.

        Pydantic doesn't validate assignments by default, so without this a patch
        parsed from JSON would leave plain dicts where the model has nested models.
        Walking the final document skips models that a later operation removed.
        """
        if id(value) in seen:
            return
        match value:
            case BaseModel():
                children = list(value.__dict__.values())
            case dict():
                children = list(value.values())
            case list() | tuple():
                children = list(value)
            case _:
                return
        seen.add(id(value))
        for child in children:
            self._validate(child, seen)
        if isinstance(value, BaseModel) and id(value) in self._changed:
            _validate_fields(value, sorted(self._changed[id(value)][1]))


def _validate_fields(model: BaseModel, fields: list[str]) -> None:
    """Validate the fields of `model` as if they were assigned together."""
    cls = type(model)
    if len(fields) > 1:
        # validate_assignment takes one field, and also runs the model validators. They
        # must not see another changed field that still holds plain JSON, so first
        # convert all of them to their types. A value this can't convert may still be
        # accepted by a field validator, which only validate_assignment runs.
        for field in fields:
            adapter: TypeAdapter[Any] = TypeAdapter(
                cls.model_fields[field].rebuild_annotation()
            )
            try:
                model.__dict__[field] = adapter.validate_python(getattr(model, field))
            except ValidationError:
                pass
    for field in fields:
        cls.__pydantic_validator__.validate_assignment(
            model, field, getattr(model, field)
        )


def _json_equal(a: Any, b: Any) -> bool:
    """Equality of JSON values (RFC 6902, section 4.6).

    Unlike Python's `==`, `true` is not equal to `1`.
    """
    match a, b:
        case (bool(), _) | (_, bool()):
            return a is b
        case dict(), dict():
            return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
        case list(), list():
            return len(a) == len(b) and all(map(_json_equal, a, b))
        case _:
            return bool(a == b)
