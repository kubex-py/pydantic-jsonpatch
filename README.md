# pydantic-jsonpatch

JSON Patch ([RFC 6902](https://www.rfc-editor.org/rfc/rfc6902)) models for Pydantic 2.x.

Every operation is a Pydantic model whose `path` (and `from`) is a validated
[`JsonPointer`](https://github.com/kubex-py/pydantic-jsonpointer). `JsonPatch` is a list of
operations, discriminated by `op`, with a chaining builder. It builds, validates, parses and
serializes patch documents; applying a patch to a document is not implemented yet.

**Docs:** https://pydantic-jsonpatch.codemageddon.me/

## Install

Not on PyPI yet. Until the first release:

```shell
pip install git+https://github.com/kubex-py/pydantic-jsonpatch
```

Python 3.10–3.14, Pydantic 2.

## Example

```python
from pydantic_jsonpatch import HTTP_CONTENT_TYPE_HEADER, JsonPatch, JsonPatchMove

patch = (
    JsonPatch()
    .replace("/spec/replicas", 3)
    .move("/metadata/labels/app", from_="/metadata/labels/name")
)
patch.serialize()
# '[{"op":"replace","path":"/spec/replicas","value":3},
#   {"op":"move","path":"/metadata/labels/app","from":"/metadata/labels/name"}]'
HTTP_CONTENT_TYPE_HEADER  # 'application/json-patch+json'

parsed = JsonPatch.model_validate_json('[{"op": "move", "path": "/b", "from": "/a"}]')
assert isinstance(parsed.root[0], JsonPatchMove)
```

`from` is a Python keyword, so the models and builder call it `from_`; it is serialized as
`from`. Use `serialize()`, or pass `by_alias=True` to Pydantic's dump methods.

## Part of kubex

pydantic-jsonpatch is part of the [kubex](https://github.com/kubex-py) project, a Kubernetes
client for Python, which is moving its patch requests to it.

## License

MIT
