# Quickstart

## Build a patch

`JsonPatch()` starts an empty patch. Each builder method appends one operation and returns the patch, so calls chain:

```python
from pydantic_jsonpatcher import JsonPatch

patch = (
    JsonPatch()
    .add("/items/-", {"name": "c"})
    .remove("/items/0")
    .replace("/status", "done")
    .copy("/backup", from_="/items")
    .move("/archive", from_="/backup")
    .test("/status", "done")
)
```

`from` is a Python keyword, so `move`, `copy` and the `JsonPatchMove` / `JsonPatchCopy` models call it `from_`. On the wire it is always `from`.

You can also build the operation models yourself and pass a list:

```python
from pydantic_jsonpatcher import JsonPatch, JsonPatchAdd, JsonPatchRemove

patch = JsonPatch([JsonPatchAdd(path="/a", value=1), JsonPatchRemove(path="/b")])
```

## Serialize

`serialize()` returns the JSON document, with `from` spelled as RFC 6902 wants it:

```python
patch.serialize()
# '[{"op":"add","path":"/a","value":1},{"op":"remove","path":"/b"}]'
```

!!! warning "Use `by_alias=True` with Pydantic's own dump methods"

    `model_dump_json()` and `model_dump()` write the field name `from_` unless you pass
    `by_alias=True`. `serialize()` does that for you.

`JsonPatch.content_type_header` (also importable as the constant `HTTP_CONTENT_TYPE_HEADER`) is the media type for a JSON Patch request body:

```python
import httpx

httpx.patch(
    url,
    content=patch.serialize(),
    headers={"Content-Type": patch.content_type_header},  # application/json-patch+json
)
```

## Parse

`JsonPatch` validates like any Pydantic model. The `op` member picks the model for each operation:

```python
from pydantic_jsonpatcher import JsonPatch, JsonPatchMove

patch = JsonPatch.model_validate_json('[{"op": "move", "path": "/b", "from": "/a"}]')
move = patch.root[0]
assert isinstance(move, JsonPatchMove)
move.path.tokens   # ('b',)
move.from_.tokens  # ('a',)
```

For a single operation, use `JsonPatchOperation`, the discriminated union of the six models:

```python
from pydantic import TypeAdapter
from pydantic_jsonpatcher import JsonPatchOperation

TypeAdapter(JsonPatchOperation).validate_python({"op": "add", "path": "/x", "value": 1})
# JsonPatchAdd(op=<Operation.ADD: 'add'>, path='/x', value=1)
```

`JsonPatch` also works as a field type:

```python
from pydantic import BaseModel
from pydantic_jsonpatcher import JsonPatch


class PatchRequest(BaseModel):
    patch: JsonPatch
```

## Validation

Parsing raises `pydantic.ValidationError` when:

- `path` or `from` isn't a valid JSON Pointer (RFC 6901): it must be empty or start with `/`, and `~` must be followed by `0` or `1`
- `op` isn't one of `add`, `remove`, `replace`, `move`, `copy`, `test`
- a member the operation needs is missing, such as `value` for `add`
- a `move`'s `from` is a proper prefix of its `path`, because a value can't be moved into one of its own children (RFC 6902, section 4.4)

```python
JsonPatch.model_validate_json('[{"op": "move", "path": "/a/b", "from": "/a"}]')
# ValidationError: 'from' (/a) must not be a proper prefix of 'path' (/a/b)
```

## Apply

`apply()` returns a patched copy of a dict, a list or a Pydantic model:

```python
from pydantic_jsonpatcher import JsonPatch

document = {"spec": {"replicas": 1}}
JsonPatch().replace("/spec/replicas", 3).apply(document)
# {'spec': {'replicas': 3}}
```

It is all-or-nothing. The document passed in is never changed, and when an operation fails, including a `test`, the error is raised and there is no result:

```python
from pydantic_jsonpatcher import JsonPatchError, JsonPatchTestFailedError

try:
    JsonPatch().test("/spec/replicas", 2).remove("/spec").apply(document)
except JsonPatchTestFailedError:
    ...  # a `test` found a different value
except JsonPatchError as error:
    error.index, error.operation  # any other operation that can't be applied
```

A model gives an instance of the same class. Its fields are addressed by their serialization alias, like in `model_dump(by_alias=True)`:

```python
from pydantic import BaseModel, Field


class Container(BaseModel):
    name: str


class Pod(BaseModel):
    node_name: str | None = Field(default=None, alias="nodeName")
    containers: list[Container] = []


pod = JsonPatch().add("/containers/-", {"name": "app"}).apply(Pod())
pod.containers  # [Container(name='app')]
```

With models:

- the fields the patch changed are validated after the last operation, also on models with `validate_assignment=True`, and raise `pydantic.ValidationError` when they aren't valid
- only the innermost model that has the changed field is validated, as with an assignment. The validators of the models around it don't run.
- values are validated in Python mode, as with an assignment, so a strict model doesn't accept a string for a `datetime`. JSON objects use the validation aliases, also where the path uses a serialization alias.
- until the final validation a value set by an operation stays plain JSON, so later operations see it as it was set. A member that a JSON object leaves to its default isn't there yet for `replace` (`add` works).
- a part of a field, like an item of a list, can only be changed if the value of the field validates to itself. This isn't the case for types like `Base64Bytes` and `Json`, or when a value isn't valid: replace the whole field instead. It also can't be changed together with a model in it that doesn't validate to itself after its change, like one with `revalidate_instances="always"` and a `Base64Bytes` field.
- `copy` and `move` carry the Python value, not its JSON form. A value that doesn't validate to itself can't be copied or moved to a field, also if it is a model.
- `remove` sets the field to `None`, and fails when the field doesn't accept `None`
- `test` compares the JSON form of the value, as the model dumps it, but what the patch changed as it was set. Items from the first one that moved, when one was inserted or removed, count as changed.
- frozen fields and locations inside frozen models can't be changed, but a frozen model can be replaced as a whole
- fields that aren't declared on the model can't be added, even with `extra="allow"`
