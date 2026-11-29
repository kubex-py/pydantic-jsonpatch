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
