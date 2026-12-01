"""Applies the operations of a patch to a document."""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel, RootModel, ValidationError
from pydantic_core import SchemaValidator, core_schema, to_jsonable_python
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

# The innermost model that contains a location, the field of it that does, and the
# tokens that lead from the field's value to the location.
_Owner = tuple[BaseModel, str, tuple[str, ...]]


def apply_operations(operations: Sequence[JsonPatchOperation], document: Any) -> Any:
    """Return a patched copy of `document`."""
    # Working on a copy makes the patch all-or-nothing: the caller's document is
    # never touched, so there is nothing to roll back when an operation fails.
    patcher = _Patcher(_copy_tree(document))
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
        # A changed field can hold plain JSON from the patch until `finish`.
        self._changed: dict[int, tuple[BaseModel, set[str]]] = {}
        self._fields: dict[type[BaseModel], _FieldValidator] = {}

    def apply(self, op: JsonPatchOperation) -> None:
        if isinstance(op, JsonPatchAdd):
            self._add(op.path, _copy_tree(op.value))
        elif isinstance(op, JsonPatchRemove):
            self._remove(op.path)
        elif isinstance(op, JsonPatchReplace):
            self._replace(op.path, _copy_tree(op.value))
        elif isinstance(op, JsonPatchMove):
            self._move(op.from_, op.path)
        elif isinstance(op, JsonPatchCopy):
            self._add(op.path, _copy_tree(self._get_input(op.from_), self._copied))
        else:
            self._test(op)

    def finish(self) -> Any:
        """Validate the changed model fields and return the document."""
        self._validate(self._document)
        return self._document

    def _get(self, pointer: JsonPointer) -> Any:
        return resolve(self._document, pointer).get()

    def _get_input(self, pointer: JsonPointer) -> Any:
        """Return the value at `pointer` in a form that can be validated elsewhere."""
        value = self._get(pointer)
        owner = self._owner(pointer)
        if owner is None or isinstance(value, BaseModel):
            return value
        model, field, rest = owner
        if field in self._changed_fields(model):
            return value
        form = self._input_form(model, field)
        try:
            if form is not ...:
                return resolve(form, JsonPointer.from_tokens(*rest)).get()
        except PointerError:
            pass  # the keys differ in that form
        return value

    def _add(self, pointer: JsonPointer, value: Any) -> None:
        if not pointer.tokens:
            self._document = value
            return
        self._mark_changed(pointer)
        resolve(self._document, pointer).add(value)

    def _replace(self, pointer: JsonPointer, value: Any) -> None:
        if not pointer.tokens:
            self._document = value
            return
        self._mark_changed(pointer)
        resolve(self._document, pointer).set(value)

    def _remove(self, pointer: JsonPointer) -> None:
        if not pointer.tokens:
            msg = "cannot remove the whole document"
            raise ValueError(msg)
        self._mark_changed(pointer)
        resolve(self._document, pointer).remove()

    def _move(self, from_: JsonPointer, path: JsonPointer) -> None:
        if from_.tokens == path.tokens:
            # No effect (RFC 6902, section 4.4), but the value must exist.
            self._get(from_)
            return
        value = self._get_input(from_)
        if path.tokens:
            self._remove(from_)
        self._add(path, value)

    def _test(self, op: JsonPatchTest) -> None:
        actual = self._to_json(op.path)
        if not _json_equal(actual, to_jsonable_python(op.value, by_alias=True)):
            msg = "the value differs"
            raise _TestFailed(msg)

    def _to_json(self, pointer: JsonPointer) -> Any:
        """Return the JSON form of the value at `pointer`."""
        value = self._get(pointer)
        owner = self._owner(pointer)
        if owner is not None:
            model, field, rest = owner
            # A changed field can hold plain JSON, which its serializer doesn't accept.
            if field not in self._changed_fields(model):
                # Only the model knows the field's serializer and the config for it.
                dumped = _dump_field(model, field, mode="json", by_alias=True)
                try:
                    if dumped is not ...:
                        return resolve(dumped, JsonPointer.from_tokens(*rest)).get()
                except PointerError:
                    pass  # it is dumped in another shape
        return to_jsonable_python(value, by_alias=True)

    def _owner(self, pointer: JsonPointer) -> _Owner | None:
        owner: _Owner | None = None
        for i, token in enumerate(pointer.tokens):
            value = self._get(JsonPointer.from_tokens(*pointer.tokens[:i]))
            while isinstance(value, RootModel):
                owner = (value, "root", pointer.tokens[i:])
                value = value.root
            if isinstance(value, BaseModel):
                key = resolve(value, JsonPointer.from_tokens(token)).key
                owner = (value, str(key), pointer.tokens[i + 1 :])
        return owner

    def _changed_fields(self, model: BaseModel) -> set[str]:
        return self._changed.setdefault(id(model), (model, set()))[1]

    def _copied(self, model: BaseModel, copied: BaseModel) -> None:
        self._changed_fields(copied).update(self._changed_fields(model))

    def _mark_changed(self, pointer: JsonPointer) -> None:
        """Record the innermost model field that contains the location.

        To be called before the change, which then is validated by `finish`.
        """
        owner = self._owner(pointer)
        if owner is None:
            return
        model, field, rest = owner
        changed = self._changed_fields(model)
        if not rest and model.model_config.get("validate_assignment"):
            # Assigning it validates it, so `finish` must not do that again. It also runs
            # the model validators, which must not see plain JSON in the other fields.
            changed.discard(field)
            for name, value in model.__dict__.items():
                if name != field:
                    self._validate(value)
            self._convert(model, self._in_order(model, changed))
            changed.clear()
            return
        if rest and field not in changed:
            # The rest of the field's value stays, and is validated again by `finish`.
            form = self._input_form(model, field)
            if form is ...:
                name = f"{type(model).__name__}.{field}"
                msg = f"cannot change a part of {name}: validating it changes the rest"
                raise ValueError(msg)
            model.__dict__[field] = form
        changed.add(field)

    def _input_form(self, model: BaseModel, field: str) -> Any:
        """Return a form of the field's value that validates to that value.

        For most types this is the value itself. Types like `Base64Bytes` change a
        value when they validate it again, so for them it is the value dumped with
        `round_trip=True`. Returns `...` when that doesn't give the value either.
        """
        validator = self._field_validator(model)
        value = model.__dict__[field]
        data = {
            name: other
            for name, other in model.__dict__.items()
            if name != field and name not in self._changed_fields(model)
        }

        def validate(form: Any) -> Any:
            try:
                return validator.validate(data, field, _copy_containers(form))
            except ValidationError:
                return _INVALID
            except Exception:
                return ...  # a validator that can't handle its own result

        validated = validate(value)
        if _same(validated, value):
            return value
        try:
            dumped = _dump_field(model, field, mode="python", round_trip=True)
        except Exception:
            dumped = ...
        form = _restore_objects(value, dumped)
        if _same(validate(form), value):
            return form
        if validated is _INVALID:
            return value  # it is up to `finish` to report this
        if validated is not ... and _same(validate(validated), validated):
            return value  # it wasn't validated before, like a default
        return ...

    def _validate(self, value: Any) -> None:
        """Validate changed fields of the models in `value`, innermost first.

        Pydantic doesn't validate assignments by default, so without this a patch
        parsed from JSON would leave plain dicts where the model has nested models.
        Walking the final document skips models that a later operation removed.
        """
        if isinstance(value, BaseModel):
            children = list(value.__dict__.values())
        elif isinstance(value, dict):
            children = list(value.values())
        elif isinstance(value, (list, tuple)):
            children = list(value)
        else:
            return
        for child in children:
            self._validate(child)
        if isinstance(value, BaseModel):
            self._validate_fields(value, self._changed_fields(value))

    def _validate_fields(self, model: BaseModel, changed: set[str]) -> None:
        """Validate the fields of `model` as if they were assigned together.

        Each field is validated once. The model validators run with the last one, so
        no field they see still holds plain JSON.
        """
        fields = self._in_order(model, changed)
        if not fields:
            return
        self._convert(model, fields[:-1], pending=changed)
        last = fields[-1]
        type(model).__pydantic_validator__.validate_assignment(
            model, last, model.__dict__[last]
        )
        changed.clear()

    def _in_order(self, model: BaseModel, names: set[str]) -> list[str]:
        """Return the names in the order in which the model validates its fields."""
        return [name for name in type(model).model_fields if name in names]

    def _convert(
        self, model: BaseModel, fields: list[str], pending: set[str] | None = None
    ) -> None:
        """Validate fields of the model without running its model validators.

        A validator can read the fields that aren't `pending`, and those before it.
        """
        pending = set(fields) if pending is None else pending
        data = {k: v for k, v in model.__dict__.items() if k not in pending}
        for name in fields:
            validator = self._field_validator(model)
            value = validator.validate(data, name, model.__dict__[name])
            data[name] = model.__dict__[name] = value
            model.__pydantic_fields_set__.add(name)

    def _field_validator(self, model: BaseModel) -> _FieldValidator:
        cls = type(model)
        if cls not in self._fields:
            self._fields[cls] = _FieldValidator(cls)
        return self._fields[cls]


_INVALID: Any = object()


class _FieldValidator:
    """Validates single fields of a model class, without its model validators.

    `validate_assignment` of the model also runs the model validators. This is the part
    of its core schema inside them, with the same config.
    """

    def __init__(self, cls: type[BaseModel]) -> None:
        schema: Any = cls.__pydantic_core_schema__
        definitions: list[Any] = []
        config: Any = None
        self._is_root = False
        while schema["type"] != "model-fields" and not self._is_root:
            if schema["type"] == "definitions":
                definitions = schema["definitions"]
                schema = schema["schema"]
            elif schema["type"] == "definition-ref":
                ref = schema["schema_ref"]
                schema = next(d for d in definitions if d["ref"] == ref)
            else:  # the model, or a model validator around or in it
                if schema["type"] == "model":
                    config = schema.get("config")
                    self._is_root = schema.get("root_model", False)
                schema = schema["schema"]
        if not self._is_root:
            # Frozen fields are read too, and extra values aren't validated here.
            fields: Any = {
                name: {**field, "frozen": False}
                for name, field in schema["fields"].items()
            }
            schema = core_schema.model_fields_schema(fields, extra_behavior="ignore")
        if definitions:
            refs = {definition["ref"] for definition in definitions}
            schema = core_schema.definitions_schema(
                _without_refs(schema, refs),
                [{**_without_refs(d, refs), "ref": d["ref"]} for d in definitions],
            )
        self._validator = SchemaValidator(schema, config)

    def validate(self, data: dict[str, Any], field: str, value: Any) -> Any:
        """Return the validated value. `data` are the fields validators can read."""
        if self._is_root:
            return self._validator.validate_python(value)
        result: Any = self._validator.validate_assignment(dict(data), field, value)
        return result[0][field]


def _without_refs(schema: Any, refs: set[str]) -> Any:
    """Return a core schema without its own name for what the definitions contain.

    Before 2.4 pydantic keeps such schemas in discriminated unions, and simplifies them
    only when it builds the validator.
    """
    if isinstance(schema, dict):
        return {
            key: value if key in ("metadata", "default") else _without_refs(value, refs)
            for key, value in schema.items()
            if not (key == "ref" and isinstance(value, str) and value in refs)
        }
    if isinstance(schema, list):
        return [_without_refs(item, refs) for item in schema]
    return schema


def _copy_tree(
    value: Any, copied: Callable[[BaseModel, BaseModel], None] | None = None
) -> Any:
    """Return a deep copy of `value` in which no two locations share an object.

    `copy.deepcopy` keeps shared objects shared, and changing one location would change
    the other ones too. `copied` is called with each model and its copy.
    """

    copies: dict[int, Any] = {}
    models: list[BaseModel] = []

    def visit(value: Any, parents: tuple[int, ...]) -> Any:
        if not isinstance(value, (dict, list, tuple, BaseModel)):
            return copy.deepcopy(value)
        if id(value) in parents:
            msg = "circular reference in the document"
            raise ValueError(msg)
        parents = (*parents, id(value))
        if isinstance(value, tuple):
            items = [visit(item, parents) for item in value]
            make = getattr(type(value), "_make", type(value))  # or a namedtuple
            return make(items)
        # A shallow copy keeps the class, and what else it has (like a defaultdict).
        result: Any = copy.copy(value)
        copies[id(value)] = result
        if isinstance(value, dict):
            for key, item in value.items():
                result[key] = visit(item, parents)
        elif isinstance(value, list):
            result[:] = [visit(item, parents) for item in value]
        else:
            for part in (result.__dict__, result.__pydantic_extra__ or {}):
                for key, item in part.items():
                    part[key] = visit(item, parents)
            models.append(result)
            if copied is not None:
                copied(value, result)
        return result

    result = visit(value, ())
    for model in models:
        # Afterwards, as private attributes can refer to other parts of the document.
        private = model.__pydantic_private__ or {}
        private.update(copy.deepcopy(private, copies))
    return result


def _copy_containers(value: Any) -> Any:
    """Return `value` with the dicts, lists and tuples in it copied."""
    if type(value) is dict:
        return {key: _copy_containers(item) for key, item in value.items()}
    if type(value) is list or type(value) is tuple:
        return type(value)(map(_copy_containers, value))
    return copy.copy(value) if isinstance(value, (dict, list)) else value


def _dump_field(
    model: BaseModel,
    field: str,
    *,
    mode: str,
    by_alias: bool = False,
    round_trip: bool = False,
) -> Any:
    """Return the dumped value of a field, or `...` if the model doesn't dump it."""
    # Not model_dump(), which a class can override.
    dumped: Any = type(model).__pydantic_serializer__.to_python(
        model,
        mode=mode,
        include=None if isinstance(model, RootModel) else {field},
        by_alias=by_alias,
        round_trip=round_trip,
        warnings=False,
    )
    if isinstance(model, RootModel):
        return dumped
    info = type(model).model_fields[field]
    key = (info.serialization_alias or info.alias or field) if by_alias else field
    return dumped.get(key, ...) if isinstance(dumped, dict) else ...


def _restore_objects(value: Any, dumped: Any) -> Any:
    """Return `dumped` with the models and other objects in `value` put back.

    Dumping turns them into dicts. Validating those again would lose what isn't dumped.
    """
    if isinstance(value, dict) and isinstance(dumped, dict):
        if len(value) == len(dumped):
            pairs = zip(value.values(), dumped.items(), strict=True)
            return {key: _restore_objects(old, new) for old, (key, new) in pairs}
    elif isinstance(value, (list, tuple)) and isinstance(dumped, (list, tuple)):
        if len(value) == len(dumped):
            items = map(_restore_objects, value, dumped)
            return list(items) if isinstance(dumped, list) else tuple(items)
    elif isinstance(dumped, (dict, list, tuple)):
        return value
    return dumped


def _same(a: Any, b: Any) -> bool:
    """Whether `a` and `b` are equal. Also true for NaN, and for copies of models."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, BaseModel) and isinstance(b, BaseModel):
        return type(a) is type(b) and _same(a.__dict__, b.__dict__)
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
