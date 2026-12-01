"""Applies the operations of a patch to a document."""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterator, Sequence
from typing import Any, NamedTuple

from pydantic import BaseModel, RootModel
from pydantic_core import SchemaValidator, core_schema, to_jsonable_python
from pydantic_jsonpointer import (
    BySerializationAlias,
    JsonPointer,
    PointerError,
    Ptr,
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
            patcher.apply(operation)
        except _TestFailed as exc:
            raise JsonPatchTestFailedError(str(exc), index, operation) from None
        except (PointerError, ValueError) as exc:
            raise JsonPatchError(str(exc), index, operation) from exc
    result = patcher.finish()
    if isinstance(document, BaseModel) and not isinstance(result, type(document)):
        # An operation on "" replaced the whole model.
        result = type(document).model_validate(result)
    return result


class _TestFailed(Exception):
    """Internal: the value of a `test` operation differs."""


class _Record(NamedTuple):
    """What is known about a model in the working copy."""

    model: BaseModel
    """The model itself. Holding it keeps its id valid."""
    origin: BaseModel
    """The model it is a copy of, which isn't changed. Its values are all validated."""
    changed: dict[str, list[tuple[str, ...]]]
    """The fields the patch changed, with the locations in them that it changed.

    They can hold plain JSON until `finish`.
    """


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
        self._is_model = isinstance(document, BaseModel)
        self._records: dict[int, _Record] = {}
        self._fields: dict[type[BaseModel], _FieldValidator] = {}
        self._dumps: dict[int, Any] = {}
        self._document = _copy_tree(document, self._add_record)

    def apply(self, op: JsonPatchOperation) -> None:
        if isinstance(op, JsonPatchAdd):
            self._add(op.path, _copy_tree(op.value, self._add_record))
        elif isinstance(op, JsonPatchRemove):
            self._remove(op.path)
        elif isinstance(op, JsonPatchReplace):
            self._replace(op.path, _copy_tree(op.value, self._add_record))
        elif isinstance(op, JsonPatchMove):
            self._move(op.from_, op.path)
        elif isinstance(op, JsonPatchCopy):
            value = _copy_tree(self._get(op.from_), self._copy_record)
            self._add(op.path, value, self._unstable_source(op.from_))
        else:
            self._test(op)

    def finish(self) -> Any:
        """Validate the changed model fields and return the document.

        Pydantic doesn't validate assignments by default, so without this a patch
        parsed from JSON would leave plain dicts where the model has nested models.
        Walking the final document skips models that a later operation removed.
        """
        for model in list(_models_in(self._document)):
            self._validate(model)
        return self._document

    def _add_record(self, origin: BaseModel, model: BaseModel) -> None:
        self._records[id(model)] = _Record(model, origin, {})

    def _copy_record(self, source: BaseModel, model: BaseModel) -> None:
        _, origin, changed = self._records[id(source)]
        changed = {field: list(paths) for field, paths in changed.items()}
        self._records[id(model)] = _Record(model, origin, changed)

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
        self, pointer: JsonPointer, value: Any, unstable_source: str | None = None
    ) -> None:
        if not pointer.tokens:
            if unstable_source and self._is_model:
                raise _UnstableError(unstable_source, _NO_COPY)
            self._document = value
            return
        self._change(pointer, "add", value, unstable_source)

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
        unstable_source = self._unstable_source(from_)
        if path.tokens:
            self._remove(from_)
        self._add(path, value, unstable_source)

    def _change(
        self,
        pointer: JsonPointer,
        change: str,
        value: Any = None,
        unstable_source: str | None = None,
    ) -> None:
        owner = self._owner(pointer)
        ptr = resolve(self._document, pointer)
        if owner is None:
            _change_slot(ptr, change, value)
            return
        model, field, rest = owner
        path = rest
        if isinstance(ptr.parent, list) and change != "set":
            # The items after it move, if there are any.
            is_last = change == "add" and ptr.key in ("-", len(ptr.parent))
            path = (*rest[:-1], str(len(ptr.parent))) if is_last else rest[:-1]
        if rest or not model.model_config.get("validate_assignment") or ptr.is_frozen:
            _change_slot(ptr, change, value)
        else:
            self._assign(ptr, change, value)
        if unstable_source:
            raise _UnstableError(unstable_source, _NO_COPY)
        record = self._records[id(model)]
        validator = self._field_validator(type(model))
        if rest and field not in record.changed:
            # The rest of the value stays in the field, and is validated again.
            validator.check_stable(record.origin, field)
        record.changed.setdefault(field, []).append(path)

    def _assign(self, ptr: Ptr, change: str, value: Any) -> None:
        """Change a field of a model that has `validate_assignment=True`.

        Assigning the attribute would validate now, when fields can hold plain JSON.
        """
        model = ptr.parent
        if change == "remove":
            # Whether the field can be None is up to the adapter. On another model, as
            # it assigns the attribute.
            probe = resolve(_copy_tree(self._records[id(model)].origin), _last(ptr))
            try:
                probe.remove()
            except PointerError:
                raise
            except Exception:
                pass  # validators have their say in `finish`
        elif change == "set" and not ptr.exists():
            ptr.set(value)  # raises the error
        model.__dict__[str(ptr.key)] = value

    def _unstable_source(self, pointer: JsonPointer) -> str | None:
        """Return the name of the field with the value at `pointer`, if not stable.

        Putting such a value in another field of the type would change it.
        """
        owner = self._owner(pointer)
        if owner is None or isinstance(self._get(pointer), BaseModel):
            return None  # an instance of a model isn't validated again
        model, field, _ = owner
        _, origin, changed = self._records[id(model)]
        if field in changed:
            return None
        try:
            self._field_validator(type(model)).check_stable(origin, field)
        except _UnsupportedSchemaError:
            return None
        except _UnstableError as exc:
            return exc.name
        return None

    def _test(self, op: JsonPatchTest) -> None:
        actual = self._to_json(self._get(op.path), self._owner(op.path))
        if not _json_equal(actual, to_jsonable_python(op.value, by_alias=True)):
            msg = "the value differs"
            raise _TestFailed(msg)

    def _to_json(self, value: Any, owner: _Owner | None = None) -> Any:
        """Return the JSON form of a value, which is at `owner`.

        What the patch didn't change is as its model dumps it. The rest is plain JSON.
        """
        if not self._has_changes(value):
            if owner is not None and not self._is_changed(owner):
                model, field, rest = owner
                try:
                    dumped = self._dump(self._records[id(model)].origin, field)
                    return resolve(dumped, JsonPointer.from_tokens(*rest)).get()
                except (KeyError, PointerError):
                    pass  # excluded, or dumped in another shape
            elif owner is None or not isinstance(value, (dict, list, tuple)):
                return to_jsonable_python(value, by_alias=True)
        if isinstance(value, RootModel):
            return self._to_json(value.root, _Owner(value, "root", ()))
        if isinstance(value, BaseModel):
            return self._model_to_json(value)
        if isinstance(value, dict):
            keys = to_jsonable_python(dict.fromkeys(value))  # as JSON has them
            return {
                key: self._to_json(item, owner and owner.child(key))
                for key, item in zip(keys, value.values(), strict=True)
            }
        if isinstance(value, (list, tuple)):
            return [
                self._to_json(item, owner and owner.child(str(i)))
                for i, item in enumerate(value)
            ]
        return to_jsonable_python(value, by_alias=True)

    def _model_to_json(self, model: BaseModel) -> Any:
        _, origin, changed = self._records[id(model)]
        try:
            dumped = self._dump(origin)
        except Exception:
            dumped = None
        result = dict(dumped) if isinstance(dumped, dict) else {}
        if not isinstance(dumped, dict):  # so there is nothing to change in it
            changed = dict.fromkeys(type(model).model_fields, [])
        for name, info in type(model).model_fields.items():
            value = model.__dict__.get(name)
            if not info.exclude and (name in changed or self._has_changes(value)):
                owner = _Owner(model, name, ())
                result[_token(model, name)] = self._to_json(value, owner)
        return result

    def _dump(self, origin: BaseModel, field: str | None = None) -> Any:
        """Return the JSON form of a model, or of one of its fields.

        Raises `KeyError` if the model doesn't dump the field.
        """
        # All of it, as a serializer of the model can need the other fields.
        if id(origin) not in self._dumps:
            try:
                self._dumps[id(origin)] = _dump(origin)
            except Exception:
                if field is None:
                    raise
        dumped = self._dumps.get(id(origin))
        if field is None or isinstance(origin, RootModel):
            return dumped
        if id(origin) not in self._dumps:  # because of another field
            dumped = _dump(origin, {field})
        token = _token(origin, field)
        if not isinstance(dumped, dict):
            raise KeyError(token)
        return dumped[token]

    def _is_changed(self, owner: _Owner) -> bool:
        paths = self._records[id(owner.model)].changed.get(owner.field, ())
        rest = owner.rest
        # Either can contain the other.
        return any(path[: len(rest)] == rest[: len(path)] for path in paths)

    def _has_changes(self, value: Any) -> bool:
        return any(self._records[id(model)].changed for model in _models_in(value))

    def _validate(self, model: BaseModel) -> None:
        """Validate the changed fields of `model` as if they were assigned together.

        Each field is validated once, in the order of the model. The model validators
        run with the last one. As with any assignment, those before the model get the
        value of the last field as it is given; they and the others see no other field
        that holds plain JSON.
        """
        _, origin, changed = self._records[id(model)]
        cls = type(model)
        fields = [name for name in cls.model_fields if name in changed]
        if not fields:
            return
        values = {name: model.__dict__[name] for name in fields}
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
        cls.__pydantic_validator__.validate_assignment(model, last, values[last])

    def _field_validator(self, cls: type[BaseModel]) -> _FieldValidator:
        if cls not in self._fields:
            self._fields[cls] = _FieldValidator(cls)
        return self._fields[cls]


_NO_PART = "only the whole field can be replaced"
_NO_COPY = "it can't be copied or moved to a field"


class _UnstableError(ValueError):
    """The value of a field changes, or is not valid, when it is validated again."""

    def __init__(self, name: str, consequence: str = _NO_PART) -> None:
        super().__init__(
            f"{consequence}, as the value of {name} does not validate to itself"
        )
        self.name = name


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
        value = _copy_tree(model.__dict__[field])
        data = {k: _copy_tree(v) for k, v in model.__dict__.items() if k != field}
        error = _UnstableError(f"{type(model).__name__}.{field}")
        try:
            # Leaves are the same objects in the copy, as some compare by identity.
            validated = self.validate(data, field, _copy_tree(value, leaf=_same_leaf))
        except Exception as exc:
            raise error from exc
        if not _same(validated, value):
            raise error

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


def _change_slot(ptr: Ptr, change: str, value: Any) -> None:
    if change == "add":
        ptr.add(value)
    elif change == "set":
        ptr.set(value)
    else:
        ptr.remove()


def _last(ptr: Ptr) -> JsonPointer:
    return JsonPointer.from_tokens(ptr.pointer.tokens[-1])


def _token(model: BaseModel, field: str) -> str:
    return BySerializationAlias().to_token(type(model), field)


def _dump(model: BaseModel, include: set[str] | None = None) -> Any:
    # Not model_dump(), which a class can override.
    serializer = type(model).__pydantic_serializer__
    return serializer.to_python(
        model, mode="json", by_alias=True, include=include, warnings=False
    )


def _models_in(value: Any, seen: set[int] | None = None) -> Iterator[BaseModel]:
    """Yield the models in `value`, and itself. Inner ones come first."""
    seen = set() if seen is None else seen
    if not isinstance(value, (BaseModel, dict, list, tuple)) or id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, BaseModel):
        children = [value.__dict__.get(name) for name in type(value).model_fields]
    else:
        children = list(value.values() if isinstance(value, dict) else value)
    for child in children:
        yield from _models_in(child, seen)
    if isinstance(value, BaseModel):
        yield value


def _same_leaf(value: Any) -> Any:
    return value


def _copy_tree(
    value: Any,
    copied: Callable[[BaseModel, BaseModel], None] | None = None,
    leaf: Callable[[Any], Any] = copy.deepcopy,
) -> Any:
    """Return a deep copy of `value` in which no two locations share an object.

    `copy.deepcopy` keeps shared objects shared, and changing one location would change
    the other ones too. Only a reference to a parent stays one. `copied` is called with
    each model and its copy, and `leaf` copies what isn't a model or a container.
    """
    copies: dict[int, Any] = {}
    models: list[BaseModel] = []

    def visit(value: Any, parents: frozenset[int]) -> Any:
        if not isinstance(value, (dict, list, tuple, BaseModel)):
            return leaf(value)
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


def _same(a: Any, b: Any) -> bool:
    """Whether two values are equal. Also true for NaN, and for copies of models."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, BaseModel) and isinstance(b, BaseModel):
        return type(a) is type(b) and all(
            _same(getattr(a, part), getattr(b, part))
            for part in ("__dict__", "__pydantic_extra__", "__pydantic_private__")
        )
    if a is b:
        return True
    try:
        return bool(a == b) or bool(a != a and b != b)
    except Exception:  # for example arrays, which compare by element
        return False


def _json_equal(a: Any, b: Any) -> bool:
    """Equality of JSON values (RFC 6902, section 4.6).

    Unlike Python's `==`, `true` is not equal to `1`.
    """
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(_json_equal, a, b))
    return bool(a == b)
