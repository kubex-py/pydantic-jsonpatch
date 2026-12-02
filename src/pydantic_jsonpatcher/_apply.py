"""Applies the operations of a patch to a document."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
from collections.abc import Callable, Iterator, Sequence
from typing import Any, NamedTuple, assert_never

from pydantic import BaseModel, RootModel
from pydantic_core import SchemaValidator, core_schema, to_jsonable_python
from pydantic_jsonpointer import (
    BySerializationAlias,
    JsonPointer,
    PointerError,
    Ptr,
    adapter_for,
    resolve,
)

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
    patcher = _Patcher(document)
    for index, operation in enumerate(operations):
        try:
            patcher.apply(operation, index)
        except _TestFailed as exc:
            raise JsonPatchTestFailedError(str(exc), index, operation) from None
        except (PointerError, ValueError) as exc:
            raise JsonPatchError(str(exc), index, operation) from exc
    try:
        result = patcher.finish()
    except _UnstableError as exc:
        index = exc.index
        raise JsonPatchError(str(exc), index, operations[index]) from exc
    return result


class _TestFailed(Exception):
    """Internal: the value of a `test` operation differs."""


class _Change(NamedTuple):
    """A change in the value of a field."""

    path: tuple[str, ...]
    """The tokens that lead from the value of the field to the change."""
    start: int | None
    """In a list at `path`, the first item that is not what or where it was."""

    def contains(self, rest: tuple[str, ...]) -> bool:
        """Whether the location is (in) what changed."""
        if rest[: len(self.path)] != self.path:
            return False
        if self.start is None:
            return True
        if len(rest) == len(self.path):
            return False
        token = rest[len(self.path)]
        # If it isn't an index, there is something else in the place of the list now.
        return not token.isdecimal() or int(token) >= self.start

    def is_in(self, rest: tuple[str, ...]) -> bool:
        """Whether a part of what is at the location changed, or all of it."""
        return self.path[: len(rest)] == rest or self.contains(rest)


class _Record(NamedTuple):
    """What is known about a model in the working copy."""

    model: BaseModel
    """The model itself. Holding it keeps its id valid."""
    origin: BaseModel
    """The model it is a copy of, which isn't changed: nothing in it is of the patch,
    unless a value of the patch is or has this model."""
    changed: dict[str, list[_Change]]
    """The fields the patch changed. They can hold plain JSON until `finish`."""
    last: dict[str, int]
    """The index of the last operation that changed each of them."""
    is_given: bool
    """Whether the model is in a value of the patch."""


class _Owner(NamedTuple):
    """The innermost model field that contains a location."""

    model: BaseModel
    field: str
    rest: tuple[str, ...]
    """The tokens that lead from the value of the field to the location."""

    def child(self, token: str) -> _Owner:
        return self._replace(rest=(*self.rest, token))


class _Patcher:
    """Applies operations to a copy of a document.

    The copy makes the patch all-or-nothing: the document is never touched, so there is
    nothing to roll back when an operation fails. Before `finish` no validator runs on
    the copy, and no serializer of a model on one that the patch changed, as its fields
    can hold plain JSON.
    """

    def __init__(self, document: Any) -> None:
        self._model_type = type(document) if isinstance(document, BaseModel) else None
        self._records: dict[int, _Record] = {}
        self._fields: dict[type[BaseModel], _FieldValidator] = {}
        self._dumps: dict[int, Any] = {}
        self._index = 0
        self._visiting: set[int] = set()
        self._document = _copy_tree(document, self._add_record)

    def apply(self, op: JsonPatchOperation, index: int) -> None:
        self._index = index
        match op:
            case JsonPatchAdd(path=path, value=value):
                self._add(path, _copy_tree(value, self._add_given_record))
            case JsonPatchRemove(path=path):
                self._remove(path)
            case JsonPatchReplace(path=path, value=value):
                self._replace(path, _copy_tree(value, self._add_given_record))
            case JsonPatchMove(from_=from_, path=path):
                self._move(from_, path)
            case JsonPatchCopy(from_=from_, path=path):
                value = _copy_tree(self._get(from_), self._copy_record)
                self._add(path, value, self._unstable_source(from_))
            case JsonPatchTest():
                self._test(op)
            case _:
                assert_never(op)

    def finish(self) -> Any:
        """Validate the changed model fields and return the document.

        Pydantic doesn't validate assignments by default, so without this a patch
        parsed from JSON would leave plain dicts where the model has nested models.
        Walking the final document skips models that a later operation removed.
        """
        validated: set[int] = set()
        for model in list(_models_in(self._document)):
            if self._record(model).changed:
                self._validate(model, validated)
                validated.add(id(model))
        if self._model_type is None or isinstance(self._document, self._model_type):
            return self._document
        # An operation on "" replaced the whole model.
        for model in _models_in(self._document):
            if id(model) in validated:
                _check_stable_model(model, max(self._record(model).last.values()))
        return self._model_type.model_validate(self._document)

    def _record(self, model: BaseModel) -> _Record:
        record = self._records.get(id(model))
        if record is None:
            # Reached through an adapter for another type, see pydantic_jsonpointer.
            msg = f"a {type(model).__name__} is not in a dict, list, tuple or model"
            raise ValueError(msg)
        return record

    def _add_record(self, origin: BaseModel, model: BaseModel) -> None:
        self._records[id(model)] = _Record(model, origin, {}, {}, False)

    def _add_given_record(self, origin: BaseModel, model: BaseModel) -> None:
        self._records[id(model)] = _Record(model, origin, {}, {}, True)

    def _copy_record(self, source: BaseModel, model: BaseModel) -> None:
        record = self._record(source)
        changed = {field: list(changes) for field, changes in record.changed.items()}
        self._records[id(model)] = record._replace(
            model=model, changed=changed, last=dict(record.last)
        )

    def _get(self, pointer: JsonPointer) -> Any:
        return resolve(self._document, pointer).get()

    def _owner(self, pointer: JsonPointer) -> _Owner | None:
        owner: _Owner | None = None
        for i, token in enumerate(pointer.tokens):
            value = self._get(JsonPointer.from_tokens(*pointer.tokens[:i]))
            while isinstance(value, RootModel):
                owner = _Owner(value, "root", pointer.tokens[i:])
                value = value.root
            if isinstance(value, BaseModel):
                key = resolve(value, JsonPointer.from_tokens(token)).key
                owner = _Owner(value, str(key), pointer.tokens[i + 1 :])
        return owner

    def _add(
        self, pointer: JsonPointer, value: Any, unstable: _UnstableError | None = None
    ) -> None:
        if not pointer.tokens:
            if unstable and self._model_type:
                raise unstable
            self._document = value
            return
        self._change(pointer, "add", value, unstable)

    def _replace(self, pointer: JsonPointer, value: Any) -> None:
        if not pointer.tokens:
            self._document = value
            return
        self._change(pointer, "set", value)

    def _remove(self, pointer: JsonPointer) -> None:
        if not pointer.tokens:
            msg = "cannot remove the whole document"
            raise ValueError(msg)
        self._change(pointer, "remove")

    def _move(self, from_: JsonPointer, path: JsonPointer) -> None:
        value = self._get(from_)
        if from_.tokens == path.tokens:
            # No effect (RFC 6902, section 4.4), but the value must exist.
            return
        unstable = self._unstable_source(from_)
        if path.tokens:
            self._remove(from_)
        self._add(path, value, unstable)

    def _change(
        self,
        pointer: JsonPointer,
        change: str,
        value: Any = None,
        unstable: _UnstableError | None = None,
    ) -> None:
        owner = self._owner(pointer)
        ptr = resolve(self._document, pointer)
        if owner is None:
            _change_slot(ptr, change, value)
            return
        model, field, rest = owner
        record = self._record(model)
        made = _Change(rest, None)
        if isinstance(ptr.parent, list) and change != "set":
            # The items after it move.
            at = len(ptr.parent) if ptr.key == "-" else int(str(ptr.key))
            made = _Change(rest[:-1], at)
        if rest or not model.model_config.get("validate_assignment") or ptr.is_frozen:
            _change_slot(ptr, change, value)
        else:
            _assign(ptr, change, value)
        if unstable:
            raise unstable
        validator = self._field_validator(type(model))
        if rest and field not in record.changed:
            # The rest of the value stays in the field, and is validated again.
            validator.check_stable(record.origin, field)
        record.changed.setdefault(field, []).append(made)
        record.last[field] = self._index

    def _unstable_source(self, pointer: JsonPointer) -> _UnstableError | None:
        """Return an error if the value at `pointer` is in a field, and not stable.

        Putting such a value in another field of the type would change it.
        """
        owner = self._owner(pointer)
        if owner is None:
            return None
        model, field, _ = owner
        record = self._record(model)
        try:
            if field not in record.changed:
                self._field_validator(type(model)).check_stable(record.origin, field)
        except _UnsupportedSchemaError:
            pass
        except _UnstableError as exc:
            return exc.with_consequence(_NO_COPY)
        try:
            for inner in _models_in(self._get(pointer)):
                # The type of the field can be Any. A changed model is validated and
                # checked in `finish`, and one of the patch is validated as it is given.
                inner_record = self._record(inner)
                if not inner_record.changed and not inner_record.is_given:
                    _check_stable_model(inner_record.origin)
        except _UnstableError as exc:
            return exc.with_consequence(_NO_COPY)
        return None

    def _test(self, op: JsonPatchTest) -> None:
        actual = self._to_json(self._get(op.path), self._owner(op.path))
        if not _json_equal(actual, _to_jsonable(op.value)):
            msg = "the value differs"
            raise _TestFailed(msg)

    def _to_json(
        self, value: Any, owner: _Owner | None = None, dumped: Any = ...
    ) -> Any:
        """Return the JSON form of a value, which is at `owner`.

        What the patch didn't change is as its model dumps it. The rest is plain JSON.
        `dumped` is what a model around it dumps for the value, if that is known.
        """
        changes = self._changes(owner)
        known = owner
        if any(change.contains(owner.rest) for change in changes if owner):
            known, dumped = None, ...
        is_changed = any(change.is_in(owner.rest) for change in changes if owner)
        if not is_changed and not self._has_changes(value):
            if dumped is ... and known is not None:
                dumped = self._dump_at(known)
            return _to_jsonable(value) if dumped is ... else dumped
        if dumped is ... and known is not None and isinstance(value, BaseModel):
            dumped = self._try_dump_at(known)
        if id(value) in self._visiting:
            msg = "circular reference"
            raise ValueError(msg)
        self._visiting.add(id(value))
        try:
            return self._parts_to_json(value, owner, dumped)
        finally:
            self._visiting.discard(id(value))

    def _parts_to_json(self, value: Any, owner: _Owner | None, dumped: Any) -> Any:
        if isinstance(value, RootModel):
            return self._to_json(value.root, _Owner(value, "root", ()), dumped)
        if isinstance(value, BaseModel):
            if not self._record(value).changed and not self._has_changes(value):
                return _to_jsonable(value)
            return self._model_to_json(value, dumped)
        if isinstance(value, dict):
            known = dumped if isinstance(dumped, dict) else {}
            result = {}
            for name, item in value.items():
                key = next(iter(to_jsonable_python({name: None})))  # as in JSON
                child = owner and owner.child(key)
                result[key] = self._to_json(item, child, known.get(key, ...))
            return result
        if isinstance(value, (list, tuple)):
            items = dumped if isinstance(dumped, list) else []
            return [
                self._to_json(
                    item,
                    owner and owner.child(str(i)),
                    items[i] if i < len(items) else ...,
                )
                for i, item in enumerate(value)
            ]
        return _to_jsonable(value)

    def _model_to_json(self, model: BaseModel, dumped: Any) -> dict[str, Any]:
        """Return the JSON form of a model that has changes."""
        record = self._record(model)
        if dumped is ...:
            try:
                dumped = self._dump(record.origin)
            except Exception:
                dumped = None
        result = dict(dumped) if isinstance(dumped, dict) else {}
        for name, info in type(model).model_fields.items():
            value = model.__dict__.get(name)
            is_changed = name in record.changed or self._has_changes(value)
            # If it has another shape, there is nothing to change in it.
            if is_changed or not isinstance(dumped, dict):
                if not info.exclude:
                    token = _token(model, name)
                    owner = _Owner(model, name, ())
                    result[token] = self._to_json(value, owner, result.get(token, ...))
        return result

    def _dump_at(self, owner: _Owner) -> Any:
        """Return what the original model dumps for a location, or `...` if nothing."""
        origin = self._record(owner.model).origin
        try:
            dumped = self._dump(origin, owner.field)
            return resolve(dumped, JsonPointer.from_tokens(*owner.rest)).get()
        except (KeyError, PointerError):
            return ...  # excluded, or dumped in another shape
        except ValueError:
            if owner.rest:
                return ...  # maybe because of another part
            raise

    def _try_dump_at(self, owner: _Owner) -> Any:
        try:
            return self._dump_at(owner)
        except ValueError:
            return ...

    def _dump(self, origin: BaseModel, field: str | None = None) -> Any:
        """Return the JSON form of a model, or of one of its fields.

        Raises `KeyError` if the model doesn't dump the field.
        """
        if field is None or isinstance(origin, RootModel):
            return self._dump_all(origin)
        try:
            # All of it, as a serializer of the model can need the other fields.
            dumped = self._dump_all(origin)
        except Exception:  # because of another field
            dumped = _dump(origin, {field})
        token = _token(origin, field)
        if not isinstance(dumped, dict):
            raise KeyError(token)
        return dumped[token]

    def _dump_all(self, origin: BaseModel) -> Any:
        if id(origin) not in self._dumps:
            self._dumps[id(origin)] = _dump(origin)
        return self._dumps[id(origin)]

    def _changes(self, owner: _Owner | None) -> list[_Change]:
        if owner is None:
            return []
        return self._record(owner.model).changed.get(owner.field, [])

    def _has_changes(self, value: Any) -> bool:
        return any(self._record(model).changed for model in _models_in(value))

    def _validate(self, model: BaseModel, validated: set[int]) -> None:
        """Validate the changed fields of `model` as if they were assigned together.

        Each field is validated once, in the order of the model. The model validators
        run with the last one. As with any assignment, those before the model get the
        value of the last field as it is given; they and the others see no other field
        that holds plain JSON. `validated` are the models in it that were changed.
        """
        _, origin, changed, last_changes, _ = self._record(model)
        cls = type(model)
        fields = [name for name in cls.model_fields if name in changed]
        values = {name: model.__dict__[name] for name in fields}
        for name in fields:
            for inner in _models_in(values[name]):
                # Validating the field validates it again.
                if id(inner) in validated and inner is not model:
                    _check_stable_model(inner, last_changes[name])
        data = {k: v for k, v in model.__dict__.items() if k not in changed}
        last = fields.pop()
        if fields:
            validator = self._field_validator(cls)
            for name in fields:
                value = validator.validate(data, name, values[name])
                data[name] = model.__dict__[name] = value
                model.__pydantic_fields_set__.add(name)
        if last in origin.__dict__:
            model.__dict__[last] = _copy_tree(origin.__dict__[last])
        else:
            del model.__dict__[last]
            model.__pydantic_fields_set__.discard(last)
        cls.__pydantic_validator__.validate_assignment(model, last, values[last])

    def _field_validator(self, cls: type[BaseModel]) -> _FieldValidator:
        if cls not in self._fields:
            self._fields[cls] = _FieldValidator(cls)
        return self._fields[cls]


_NO_PART = "only the whole field can be replaced"
_NO_COPY = "it can't be copied or moved to a field"
_NO_CHANGE = "what is around a changed model can't be changed too"


class _UnstableError(ValueError):
    """A value changes, or is not valid, when it is validated again."""

    def __init__(self, name: str, consequence: str = _NO_PART, index: int = 0) -> None:
        super().__init__(f"{consequence}, as {name} does not validate to itself")
        self.name = name
        self.index = index

    def with_consequence(self, consequence: str) -> _UnstableError:
        error = _UnstableError(self.name, consequence)
        error.__cause__ = self.__cause__
        return error


class _UnsupportedSchemaError(ValueError):
    """The core schema of a model has no fields, or not in a known place."""


class _FieldValidator:
    """Validates single fields of a model class, without its model validators.

    `validate_assignment` of the model also runs the model validators. This is the part
    of its core schema inside them, with the same config.
    """

    def __init__(self, cls: type[BaseModel]) -> None:
        self._validator: SchemaValidator | None = None
        self._schema: Any = cls.__pydantic_core_schema__
        self._definitions: list[Any] = []
        self._config: Any = None
        self._is_root = False
        while self._schema["type"] != "model-fields" and not self._is_root:
            schema = self._schema
            if schema["type"] == "definitions":
                self._definitions = schema["definitions"]
            elif schema["type"] == "model":
                self._config = schema.get("config")
                self._is_root = schema.get("root_model", False)
            if schema["type"] == "definition-ref":
                ref = schema["schema_ref"]
                inner = next((d for d in self._definitions if d["ref"] == ref), None)
            else:  # the model, or a model validator around or in it
                inner = schema.get("schema")
            if inner is None:
                msg = f"the fields of {cls.__name__} can't be validated on their own"
                raise _UnsupportedSchemaError(msg)
            self._schema = inner

    def validate(self, data: dict[str, Any], field: str, value: Any) -> Any:
        """Return the validated value. `data` are the fields validators can read."""
        if self._validator is None:
            self._validator = self._build()
        if self._is_root:
            return self._validator.validate_python(value)
        result: Any = self._validator.validate_assignment(dict(data), field, value)
        return result[0][field]

    def check_stable(self, model: BaseModel, field: str) -> None:
        """Raise `_UnstableError` if the value of a field doesn't validate to itself.

        The model is not changed, also not by validators that change what they get.
        """
        others = {k: v for k, v in model.__dict__.items() if k != field}

        def validate(copied: Any, copies: dict[int, Any]) -> Any:
            return self.validate(copy.deepcopy(others, copies), field, copied)

        name = f"the value of {type(model).__name__}.{field}"
        _check_stable(name, model.__dict__[field], validate)

    def _build(self) -> SchemaValidator:
        schema = self._schema
        if not self._is_root:
            # Frozen fields are read too, and extra values aren't validated here.
            fields: Any = {
                name: {**field, "frozen": False}
                for name, field in schema["fields"].items()
            }
            schema = core_schema.model_fields_schema(fields, extra_behavior="ignore")
        if self._definitions:
            refs = {definition["ref"] for definition in self._definitions}
            schema = core_schema.definitions_schema(
                _without_refs(schema, refs),
                [
                    {**_without_refs(definition, refs), "ref": definition["ref"]}
                    for definition in self._definitions
                ],
            )
        return SchemaValidator(schema, self._config)


def _without_refs(schema: Any, refs: set[str]) -> Any:
    """Return a core schema without its own name for what the definitions contain.

    Before 2.4 pydantic keeps such schemas in discriminated unions, and simplifies them
    only when it builds the validator.
    """
    if isinstance(schema, dict):
        # Other dicts in a schema, like the fields, have names as keys.
        is_schema = isinstance(schema.get("type"), str)
        result = {}
        for key, value in schema.items():
            if is_schema and key == "ref" and value in refs:
                continue
            is_data = is_schema and key in ("metadata", "default")
            result[key] = value if is_data else _without_refs(value, refs)
        return result
    if isinstance(schema, list):
        return [_without_refs(item, refs) for item in schema]
    return schema


def _check_stable(
    name: str,
    value: Any,
    validate: Callable[[Any, dict[int, Any]], Any],
    consequence: str = _NO_PART,
    index: int = 0,
) -> None:
    """Raise `_UnstableError` if `validate` doesn't return a copy of `value` unchanged.

    What it gets is a copy, as a validator can change it, and the memo of that.
    """
    copies: dict[int, Any] = {}
    error = _UnstableError(name, consequence, index)
    try:
        validated = validate(copy.deepcopy(value, copies), copies)
    except Exception as exc:
        raise error from exc
    if not _same(validated, value, copies):
        raise error


def _check_stable_model(model: BaseModel, index: int = 0) -> None:
    def validate(copied: Any, _: dict[int, Any]) -> Any:
        return type(model).__pydantic_validator__.validate_python(copied)

    _check_stable(f"a {type(model).__name__}", model, validate, _NO_CHANGE, index)


def _change_slot(ptr: Ptr, change: str, value: Any) -> None:
    if change == "add":
        ptr.add(value)
    elif change == "set":
        ptr.set(value)
    else:
        ptr.remove()


def _assign(ptr: Ptr, change: str, value: Any) -> None:
    """Change a field of a model that has `validate_assignment=True`.

    Assigning the attribute would validate now, when fields can hold plain JSON. So the
    adapter, which knows what can be changed, gets an object with the same attributes.
    """
    model, field = ptr.parent, str(ptr.key)
    adapter = adapter_for(model)
    fields = {"model_fields": type(model).model_fields}
    stand_in: Any = type(type(model).__name__, (), fields)()
    stand_in.__dict__.update(model.__dict__)
    if change == "add":
        adapter.add(stand_in, field, value)
    elif change == "set":
        adapter.set(stand_in, field, value)
    else:
        adapter.remove(stand_in, field)
    model.__dict__[field] = stand_in.__dict__[field]


def _token(model: BaseModel, field: str) -> str:
    return BySerializationAlias().to_token(type(model), field)


def _dump(model: BaseModel, include: set[str] | None = None) -> Any:
    # Not model_dump(), which a class can override.
    to_python = type(model).__pydantic_serializer__.to_python
    with _serializer_errors():
        # Of a copy, as a serializer can change it.
        return to_python(
            copy.deepcopy(model),
            mode="json",
            by_alias=True,
            include=include,
            warnings=False,
        )


def _to_jsonable(value: Any) -> Any:
    with _serializer_errors():
        return to_jsonable_python(copy.deepcopy(value), by_alias=True)


@contextlib.contextmanager
def _serializer_errors() -> Iterator[None]:
    """Make a `ValueError` of any error, as pydantic does for most of them."""
    try:
        yield
    except ValueError:
        raise
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        raise ValueError(msg) from exc


def _models_in(value: Any, seen: set[int] | None = None) -> Iterator[BaseModel]:
    """Yield the models in `value`, and itself. Inner ones come first."""
    seen = set() if seen is None else seen
    if id(value) in seen:
        return
    match value:
        case BaseModel():
            children = [value.__dict__.get(name) for name in type(value).model_fields]
        case dict():
            children = list(value.values())
        case list() | tuple():
            children = list(value)
        case _:
            return
    seen.add(id(value))
    for child in children:
        yield from _models_in(child, seen)
    if isinstance(value, BaseModel):
        yield value


def _copy_tree(
    value: Any, copied: Callable[[BaseModel, BaseModel], None] | None = None
) -> Any:
    """Return a deep copy of `value` in which no two locations share an object.

    `copy.deepcopy` keeps shared objects shared, and changing one location would change
    the other ones too. Only a reference to a parent stays one. `copied` is called with
    each model and its copy.
    """
    copies: dict[int, Any] = {}
    models: list[BaseModel] = []

    def visit(value: Any, parents: frozenset[int]) -> Any:
        if not isinstance(value, (dict, list, tuple, BaseModel)):
            return copy.deepcopy(value)
        if id(value) in parents and id(value) in copies:
            return copies[id(value)]
        parents |= {id(value)}
        if isinstance(value, tuple):
            items = [visit(item, parents) for item in value]
            return getattr(type(value), "_make", type(value))(items)  # or a namedtuple
        result: Any
        if isinstance(value, BaseModel):
            result = copy.copy(value)
        elif type(value) in (dict, list):
            result = type(value)()
        else:  # with what else a subclass has, like a defaultdict
            result = copy.copy(value)
            result.clear()
            result = copy.deepcopy(result)
        copies[id(value)] = result
        if isinstance(value, dict):
            for key, item in value.items():
                result[key] = visit(item, parents)
        elif isinstance(value, list):
            result.extend(visit(item, parents) for item in value)
        else:
            models.append(result)
            if copied is not None:
                copied(value, result)
            for name in type(value).model_fields:
                if name in value.__dict__:
                    result.__dict__[name] = visit(value.__dict__[name], parents)
            for name, item in (value.__pydantic_extra__ or {}).items():
                result.__pydantic_extra__[name] = visit(item, parents)
        return result

    result = visit(value, frozenset())
    for model in models:
        # What isn't a location can refer to other parts of the document.
        fields = type(model).model_fields
        rest = {k: v for k, v in model.__dict__.items() if k not in fields}
        for part in (rest, model.__pydantic_private__):
            if part:
                part.update(copy.deepcopy(part, copies))
        model.__dict__.update(rest)
    return result


def _same(
    new: Any, old: Any, copies: dict[int, Any], seen: set[tuple[int, int]] | None = None
) -> bool:
    """Whether `new` is like `old`, which was copied to get it. Types must be equal.

    What compares by identity must be the copy. A NaN is like a NaN. Of models the
    fields, extra values and private attributes count, not for example a cached property.
    """
    seen = set() if seen is None else seen
    if new is old or (id(new), id(old)) in seen:
        return True
    if type(new) is not type(old):
        return False
    seen.add((id(new), id(old)))

    def same(a: Any, b: Any) -> bool:
        return _same(a, b, copies, seen)

    def same_dicts(a: dict[Any, Any], b: dict[Any, Any]) -> bool:
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)

    if isinstance(old, BaseModel):
        fields = type(old).model_fields
        return (
            same_dicts(
                {k: v for k, v in new.__dict__.items() if k in fields},
                {k: v for k, v in old.__dict__.items() if k in fields},
            )
            and same_dicts(new.__pydantic_extra__ or {}, old.__pydantic_extra__ or {})
            and same_dicts(
                new.__pydantic_private__ or {}, old.__pydantic_private__ or {}
            )
        )
    if isinstance(old, dict):
        return same_dicts(new, old)
    if isinstance(old, (list, tuple)):
        return len(new) == len(old) and all(map(same, new, old))
    if dataclasses.is_dataclass(old):
        names = [field.name for field in dataclasses.fields(old)]
        return all(same(getattr(new, n, ...), getattr(old, n, ...)) for n in names)
    is_copy = copies.get(id(old)) is new
    if is_copy and getattr(type(old), "__eq__") is object.__eq__:
        return True
    try:
        return bool(new == old) or bool(new != new and old != old)
    except Exception:  # for example arrays, which compare by element
        return is_copy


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
