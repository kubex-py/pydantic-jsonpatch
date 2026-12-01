from __future__ import annotations

import copy
import pickle
from datetime import datetime, timezone
from typing import Any, Optional

import pytest
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_jsonpointer import PointerNotFoundError

from pydantic_jsonpatcher import (
    JsonPatch,
    JsonPatchError,
    JsonPatchTestFailedError,
)


class Container(BaseModel):
    name: str
    image: str = "busybox"


class Spec(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    replicas: int = Field(default=1, ge=0)
    node_name: Optional[str] = Field(default=None, alias="nodeName")
    containers: list[Container] = []
    labels: dict[str, str] = {}
    started: Optional[datetime] = None


class Pod(BaseModel):
    name: str
    spec: Spec = Spec()


class Window(BaseModel):
    start: datetime
    end: datetime
    tags: list[str] = []

    @field_validator("tags", mode="before")
    @classmethod
    def _split(cls, value: Any) -> Any:
        return value.split(",") if isinstance(value, str) else value

    @model_validator(mode="after")
    def _check_order(self) -> Window:
        if self.start > self.end:
            raise ValueError("start is after end")
        return self


class Items(RootModel[list[Container]]):
    pass


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)

    labels: dict[str, str] = {}


def _patch(*operations: dict[str, Any]) -> JsonPatch:
    return JsonPatch.model_validate(list(operations))


def test_apply_does_not_change_the_document() -> None:
    doc = {"a": [1, 2], "b": {"c": 1}}
    before = copy.deepcopy(doc)
    result = JsonPatch().add("/a/-", 3).remove("/b/c").apply(doc)
    assert result == {"a": [1, 2, 3], "b": {}}
    assert doc == before


def test_apply_empty_patch_returns_an_equal_copy() -> None:
    doc = {"a": [1]}
    result = JsonPatch().apply(doc)
    assert result == doc
    assert result is not doc
    assert result["a"] is not doc["a"]


@pytest.mark.parametrize(
    "last",
    (
        {"op": "test", "path": "/a", "value": 2},
        {"op": "remove", "path": "/missing"},
        {"op": "replace", "path": "/missing", "value": 1},
        {"op": "add", "path": "/missing/child", "value": 1},
        {"op": "copy", "path": "/x", "from": "/missing"},
        {"op": "move", "path": "/x", "from": "/missing"},
    ),
    ids=lambda op: str(op["op"]),
)
def test_failing_operation_leaves_the_document_unchanged(last: dict[str, Any]) -> None:
    doc = {"a": 1, "list": [1]}
    before = copy.deepcopy(doc)
    patch = _patch(
        {"op": "add", "path": "/list/-", "value": 2},
        {"op": "remove", "path": "/a"},
        {"op": "add", "path": "/a", "value": 1},
        last,
    )
    with pytest.raises(JsonPatchError):
        patch.apply(doc)
    assert doc == before


def test_result_does_not_share_values_with_the_patch() -> None:
    patch = JsonPatch().add("/a", [1])
    result = patch.apply({})
    result["a"].append(2)
    assert patch.apply({}) == {"a": [1]}


def test_copy_does_not_share_the_value() -> None:
    result = _patch(
        {"op": "copy", "path": "/b", "from": "/a"},
        {"op": "add", "path": "/b/-", "value": 2},
    ).apply({"a": [1]})
    assert result == {"a": [1], "b": [1, 2]}


def test_error_names_the_operation() -> None:
    patch = JsonPatch().add("/a", 1).remove("/b")
    with pytest.raises(JsonPatchError) as exc_info:
        patch.apply({})
    error = exc_info.value
    assert error.index == 1
    assert error.operation is patch.root[1]
    assert isinstance(error.__cause__, PointerNotFoundError)
    assert not isinstance(error, JsonPatchTestFailedError)
    assert str(error).startswith("operation 1 (remove '/b'): ")
    assert str(pickle.loads(pickle.dumps(error))) == str(error)


def test_failed_test_operation_has_its_own_error() -> None:
    with pytest.raises(JsonPatchTestFailedError):
        JsonPatch().test("/a", 2).apply({"a": 1})
    # A location that doesn't exist is an error, but not a differing value.
    with pytest.raises(JsonPatchError) as exc_info:
        JsonPatch().test("/b", 2).apply({"a": 1})
    assert not isinstance(exc_info.value, JsonPatchTestFailedError)


@pytest.mark.parametrize(
    ("actual", "expected"),
    (
        (1, 1.0),
        ([1, {"a": None}], [1.0, {"a": None}]),
        ({"a": 1, "b": 2}, {"b": 2, "a": 1}),
    ),
)
def test_test_operation_accepts_equal_json(actual: Any, expected: Any) -> None:
    JsonPatch().test("/v", expected).apply({"v": actual})


@pytest.mark.parametrize(
    ("actual", "expected"),
    (
        (1, True),
        (0, False),
        (True, 1),
        ([1], [True]),
        ("1", 1),
        (None, False),
        ([], {}),
    ),
)
def test_test_operation_rejects_different_json(actual: Any, expected: Any) -> None:
    with pytest.raises(JsonPatchTestFailedError):
        JsonPatch().test("/v", expected).apply({"v": actual})


def test_remove_whole_document_is_rejected() -> None:
    with pytest.raises(JsonPatchError, match="whole document"):
        JsonPatch().remove("").apply({"a": 1})


def test_operations_on_the_whole_document() -> None:
    assert JsonPatch().replace("", [1]).apply({"a": 1}) == [1]
    assert JsonPatch().move("", from_="/a").apply({"a": 1}) == 1
    assert JsonPatch().copy("/b", from_="").apply({"a": 1}) == {"a": 1, "b": {"a": 1}}


def test_move_to_the_same_location_needs_the_value() -> None:
    patch = JsonPatch().move("/a", from_="/a")
    assert patch.apply({"a": 1}) == {"a": 1}
    with pytest.raises(JsonPatchError):
        patch.apply({})


def test_huge_array_index_is_a_patch_error() -> None:
    with pytest.raises(JsonPatchError):
        JsonPatch().add("/" + "9" * 5000, 1).apply([])


def test_model_result_is_typed() -> None:
    pod = Pod(name="web")
    result = _patch(
        {"op": "replace", "path": "/spec/replicas", "value": 3},
        {"op": "add", "path": "/spec/containers/-", "value": {"name": "app"}},
        {"op": "add", "path": "/spec/started", "value": "2026-01-01T00:00:00Z"},
        {"op": "add", "path": "/spec/labels/tier", "value": "web"},
    ).apply(pod)
    assert type(result) is Pod
    assert result.spec.replicas == 3
    assert result.spec.containers == [Container(name="app")]
    assert result.spec.started == datetime(2026, 1, 1, tzinfo=timezone.utc)
    assert result.spec.labels == {"tier": "web"}
    assert pod == Pod(name="web")


def test_model_field_replaced_by_json_object() -> None:
    result = _patch(
        {"op": "replace", "path": "/spec", "value": {"nodeName": "n1"}},
        {"op": "add", "path": "/spec/replicas", "value": 2},
    ).apply(Pod(name="web"))
    assert result.spec == Spec(nodeName="n1", replicas=2)


def test_model_fields_use_the_alias() -> None:
    spec = Spec(nodeName="n1")
    assert JsonPatch().replace("/nodeName", "n2").apply(spec).node_name == "n2"
    with pytest.raises(JsonPatchError):
        JsonPatch().replace("/node_name", "n2").apply(spec)


def test_model_validation_error_leaves_the_document_unchanged() -> None:
    pod = Pod(name="web")
    with pytest.raises(ValidationError):
        JsonPatch().replace("/spec/replicas", -1).apply(pod)
    with pytest.raises(ValidationError):
        JsonPatch().add("/spec/containers/-", {"image": "x"}).apply(pod)
    assert pod == Pod(name="web")


def test_only_the_final_model_is_validated() -> None:
    result = JsonPatch().replace("/replicas", -1).replace("/replicas", 2).apply(Spec())
    assert result.replicas == 2


def test_fields_changed_together_are_validated_together() -> None:
    window = Window(start=datetime(2026, 1, 1), end=datetime(2026, 1, 2))
    result = _patch(
        {"op": "replace", "path": "/start", "value": "2026-03-01T00:00:00"},
        {"op": "replace", "path": "/end", "value": "2026-03-02T00:00:00"},
        {"op": "replace", "path": "/tags", "value": "a,b"},
    ).apply(window)
    assert result == Window(
        start=datetime(2026, 3, 1), end=datetime(2026, 3, 2), tags=["a", "b"]
    )
    with pytest.raises(ValidationError, match="start is after end"):
        JsonPatch().replace("/start", "2026-03-01T00:00:00").apply(window)


def test_model_removed_by_a_later_operation_is_not_validated() -> None:
    doc = {"spec": Spec(), "other": 1}
    result = JsonPatch().replace("/spec/replicas", -1).remove("/spec").apply(doc)
    assert result == {"other": 1}


def test_model_inside_a_dict_is_validated() -> None:
    result = JsonPatch().add("/s/containers/-", {"name": "app"}).apply({"s": Spec()})
    assert result["s"].containers == [Container(name="app")]


def test_model_remove() -> None:
    assert JsonPatch().remove("/nodeName").apply(Spec(nodeName="n1")).node_name is None
    with pytest.raises(JsonPatchError):
        JsonPatch().remove("/replicas").apply(Spec())


def test_model_test_operation_compares_the_json_form() -> None:
    spec = Spec(nodeName="n1", started=datetime(2026, 1, 1, tzinfo=timezone.utc))
    JsonPatch().test("/started", "2026-01-01T00:00:00Z").apply(spec)
    JsonPatch().test("", spec.model_dump(mode="json", by_alias=True)).apply(spec)


def test_model_replaced_as_a_whole_keeps_its_class() -> None:
    result = JsonPatch().replace("", {"name": "db"}).apply(Pod(name="web"))
    assert result == Pod(name="db")
    with pytest.raises(ValidationError):
        JsonPatch().replace("", {}).apply(Pod(name="web"))


def test_root_model() -> None:
    result = JsonPatch().add("/0", {"name": "a"}).apply(Items([Container(name="b")]))
    assert isinstance(result, Items)
    # Not `result == Items(...)`: on pydantic 2.0 a deep copy of a RootModel is not equal
    # to the original.
    assert result.root == [Container(name="a"), Container(name="b")]


def test_frozen_model_is_rejected() -> None:
    doc = Frozen(labels={"a": "b"})
    with pytest.raises(JsonPatchError):
        JsonPatch().add("/labels/c", "d").apply(doc)
    assert doc == Frozen(labels={"a": "b"})
