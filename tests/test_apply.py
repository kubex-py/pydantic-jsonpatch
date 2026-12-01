from __future__ import annotations

import base64
import copy
import json
import pickle
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Literal, NamedTuple, Optional, Union

import pytest
from pydantic import (
    AfterValidator,
    Base64Bytes,
    Base64Str,
    BaseModel,
    ConfigDict,
    Field,
    Json,
    PrivateAttr,
    RootModel,
    SecretStr,
    ValidationError,
    field_serializer,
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
        if not all(len(tag) < 10 for tag in self.tags):
            raise ValueError("long tag")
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
    patch = JsonPatch().test("/a", 1).test("/a", 2)
    with pytest.raises(JsonPatchTestFailedError) as test_exc_info:
        patch.apply({"a": 1})
    assert test_exc_info.value.index == 1
    assert test_exc_info.value.operation is patch.root[1]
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


def test_model_fields_changed_inside_are_set() -> None:
    patch = JsonPatch().add("/containers/-", {"name": "app"}).add("/labels/a", "b")
    assert patch.apply(Spec()).model_fields_set == {"containers", "labels"}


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
    # An invalid field is reported before a model validator compares it.
    for start, end in (("x", "2026-03-02T00:00:00"), ("2026-03-01T00:00:00", "x")):
        with pytest.raises(ValidationError):
            JsonPatch().replace("/start", start).replace("/end", end).apply(window)


class Strict(BaseModel):
    model_config = ConfigDict(strict=True)

    value: int = 0
    other: int = 0


class Doubled(BaseModel):
    value: Annotated[int, AfterValidator(lambda v: v * 2)] = 0
    other: int = 0


class Encoded(BaseModel):
    value: Base64Str = ""
    other: Base64Str = ""


class Minutes(BaseModel):
    value: int = 0
    other: int = 0

    @field_validator("value", mode="before")
    @classmethod
    def _seconds(cls, value: Any) -> Any:
        return int(value) * 60 if isinstance(value, str) else value


class Cat(BaseModel):
    kind: Literal["cat"] = "cat"


class Dog(BaseModel):
    kind: Literal["dog"] = "dog"
    legs: int = 4


class Tagged(BaseModel):
    value: Union[Cat, Dog] = Field(default=Cat(), discriminator="kind")
    other: int = 0


class Opaque:
    pass


class Arbitrary(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")

    value: Optional[Opaque] = None
    items: list[Opaque] = []
    other: Optional[Opaque] = None


@pytest.mark.parametrize(
    ("model", "value", "expected"),
    (
        (Strict(), "3", ValidationError),
        (Strict(), 3, 3),
        (Doubled(), 5, 10),
        (Encoded(), "YWJj", "abc"),
        (Minutes(), "5", 300),
        (Tagged(), {"legs": 1}, ValidationError),
        (Tagged(), {"kind": "dog"}, Dog()),
        (Arbitrary(), "x", ValidationError),
    ),
)
@pytest.mark.parametrize("with_other", (False, True))
def test_field_is_validated_once_as_by_its_model(
    model: BaseModel, value: Any, expected: Any, with_other: bool
) -> None:
    # The result doesn't depend on whether another field is changed too.
    patch = JsonPatch().replace("/value", value)
    if with_other:
        other = {Encoded: "YWJj", Arbitrary: None}.get(type(model), 1)
        patch.replace("/other", other)
    if expected is ValidationError:
        with pytest.raises(ValidationError):
            patch.apply(model)
    else:
        assert patch.apply(model).value == expected  # type: ignore[attr-defined]


def test_field_validator_reads_fields_before_it() -> None:
    class Range(BaseModel):
        low: int = 0
        high: int = 0

        @field_validator("high")
        @classmethod
        def _check(cls, value: int, info: Any) -> int:
            assert isinstance(info.data["low"], int)
            assert value >= info.data["low"]
            return value

    result = JsonPatch().replace("/high", "9").replace("/low", "8").apply(Range())
    assert result == Range(low=8, high=9)


def test_field_validator_does_not_read_unvalidated_fields() -> None:
    seen: list[dict[str, Any]] = []

    class Range(BaseModel):
        low: int = 0
        high: int = 0
        rest: int = 0

        @field_validator("low")
        @classmethod
        def _check(cls, value: int, info: Any) -> int:
            seen.append(dict(info.data))
            return value

    result = JsonPatch().replace("/high", "9").replace("/low", "8").apply(Range())
    assert seen == [{"rest": 0}]
    assert result.model_fields_set == {"low", "high"}


def test_move_between_fields_of_an_arbitrary_type() -> None:
    doc = Arbitrary(value=Opaque(), items=[Opaque()])
    assert JsonPatch().move("/other", from_="/value").apply(doc).value is None
    assert JsonPatch().copy("/items/-", from_="/value").apply(doc).items[1:]


class Encodings(BaseModel):
    model_config = ConfigDict(extra="allow")

    values: dict[str, Base64Bytes] = {}
    json_: list[Json[Any]] = Field(default=[], alias="json")
    secrets: dict[str, SecretStr] = {}
    raw: bytes = b""
    value: Base64Bytes = b""


@pytest.mark.parametrize("content", (b"admin", b"administrator123"))
def test_untouched_part_of_a_field_is_kept(content: bytes) -> None:
    encoded = base64.b64encode(content)
    doc = Encodings.model_validate(
        {
            "values": {"u": encoded},
            "json": ["[1]"],
            "secrets": {"s": "secret"},
            "x": 1,
        }
    )
    result = _patch(
        {"op": "add", "path": "/values/p", "value": "cHc="},
        {"op": "add", "path": "/json/-", "value": '{"a": 1}'},
        {"op": "add", "path": "/secrets/t", "value": "other"},
    ).apply(doc)
    assert result.values == {"u": content, "p": b"pw"}
    assert result.json_ == [[1], {"a": 1}]
    assert result.secrets == {"s": SecretStr("secret"), "t": SecretStr("other")}


def test_copy_and_move_of_an_encoded_value() -> None:
    doc = Encodings(values={"u": base64.b64encode(b"admin")})
    copied = JsonPatch().copy("/value", from_="/values/u").apply(doc)
    assert (copied.value, copied.values) == (b"admin", {"u": b"admin"})
    moved = JsonPatch().move("/values/v", from_="/values/u").apply(doc)
    assert moved.values == {"v": b"admin"}


def test_part_of_a_field_that_validation_changes_is_rejected() -> None:
    class Values(BaseModel):
        values: list[Annotated[int, AfterValidator(lambda v: v + 1)]] = []

    doc = Values(values=[1])
    with pytest.raises(JsonPatchError, match="Values.values"):
        JsonPatch().add("/values/-", 1).apply(doc)
    assert JsonPatch().replace("/values", [5]).apply(doc) == Values(values=[5])


def test_part_of_a_field_with_a_validator_for_its_input_only() -> None:
    class Values(BaseModel):
        split: list[str] = []
        grown: list[int] = []

        @field_validator("split", mode="before")
        @classmethod
        def _split(cls, value: Any) -> Any:
            return value.split(",")

        @field_validator("grown", mode="before")
        @classmethod
        def _grow(cls, value: Any) -> Any:
            value.append(0)
            return value

    doc = Values.model_validate({"split": "a,b", "grown": [1]})
    for path in ("/split/-", "/grown/-"):
        with pytest.raises(JsonPatchError, match="cannot change a part"):
            JsonPatch().add(path, "1").apply(doc)
    assert JsonPatch().replace("/split", "c").apply(doc).split == ["c"]


def test_part_of_a_field_with_a_default_that_is_not_validated() -> None:
    class Times(BaseModel):
        times: dict[str, timedelta] = {"a": 5}  # type: ignore[dict-item]

    result = JsonPatch().add("/times/b", 6).apply(Times())
    assert result.times == {"a": timedelta(seconds=5), "b": timedelta(seconds=6)}


def test_part_of_a_field_keeps_the_objects_in_it() -> None:
    class Hidden(BaseModel):
        shown: int = 1
        hidden: int = Field(default=2, exclude=True)

    class Array:
        def __eq__(self, other: object) -> bool:
            raise ValueError("ambiguous")

    class Pairs(BaseModel):
        model_config = ConfigDict(arbitrary_types_allowed=True)

        pairs: dict[str, tuple[Hidden, Base64Bytes]] = {}
        arrays: list[Array] = []

    doc = Pairs.model_validate({"pairs": {"a": ({"hidden": 5}, "YWRtaW4=")}})
    result = JsonPatch().add("/pairs/b", [{}, "cHc="]).apply(doc)
    assert result.pairs == {"a": (Hidden(hidden=5), b"admin"), "b": (Hidden(), b"pw")}
    arrays = JsonPatch().remove("/arrays/0").apply(Pairs(arrays=[Array(), Array()]))
    assert len(arrays.arrays) == 1


def test_part_of_a_field_that_was_not_valid_before() -> None:
    doc = Pod.model_construct(name="web", spec=Spec(), other=1)
    doc.spec.labels["a"] = 1  # type: ignore[assignment]
    result = JsonPatch().remove("/spec/labels/a").apply(doc)
    assert result.spec.labels == {}
    with pytest.raises(ValidationError):
        JsonPatch().add("/spec/labels/b", "c").apply(doc)


class Assigned(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    value: Base64Str = ""
    times: list[datetime] = []
    count: int = 0

    @model_validator(mode="after")
    def _check(self) -> Assigned:
        if not all(time.year > 2000 for time in self.times):
            raise ValueError("too old")
        return self


def test_validate_assignment_model() -> None:
    doc = Assigned()
    assert JsonPatch().replace("/value", "YWJjZA==").apply(doc).value == "abcd"
    with pytest.raises(ValidationError):
        # Validated at once, so before the operation that makes it valid.
        JsonPatch().replace("/count", "x").replace("/count", 1).apply(doc)
    with pytest.raises(ValidationError):
        JsonPatch().add("/times/-", "x").replace("/count", 1).apply(doc)
    # Not validated at once, as the list is not assigned.
    assert JsonPatch().add("/times/-", "x").remove("/times/0").apply(doc) == doc
    result = (
        JsonPatch()
        .add("/times/-", "2026-01-01T00:00:00")
        .replace("/count", 1)
        .replace("/value", "YWJj")
        .apply(doc)
    )
    assert result.times == [datetime(2026, 1, 1)]
    assert (result.value, result.count) == ("abc", 1)


def test_validate_assignment_model_sees_valid_nested_models() -> None:
    class Outer(BaseModel):
        model_config = ConfigDict(validate_assignment=True)

        window: Window
        count: int = 0

        @model_validator(mode="after")
        def _check(self) -> Outer:
            assert self.window.start.year > 2000
            return self

    doc = Outer(window=Window(start=datetime(2026, 1, 1), end=datetime(2026, 1, 2)))
    patch = JsonPatch().replace("/window/end", "2026-02-01T00:00:00")
    patch.replace("/window/start", "2026-01-31T00:00:00").replace("/count", "2")
    result = patch.apply(doc)
    assert result.window.start == datetime(2026, 1, 31)
    assert result.count == 2


class Node(BaseModel):
    name: str = ""
    count: int = Field(default=0, ge=0)
    children: list[Node] = []
    by_name: dict[str, Node] = {}


@pytest.mark.parametrize("target", ("/children/1", "/by_name/b"))
def test_copy_of_a_changed_model_is_validated(target: str) -> None:
    doc = Node(children=[Node(name="a")])
    result = (
        JsonPatch()
        .replace("/children/0/count", "5")
        .copy(target, from_="/children/0")
        .apply(doc)
    )
    copied = result.children[1] if target[1] == "c" else result.by_name["b"]
    assert copied == result.children[0] == Node(name="a", count=5)
    with pytest.raises(ValidationError):
        (
            JsonPatch()
            .replace("/children/0/count", -5)
            .copy(target, from_="/children/0")
            .replace("/children/0/count", 2)
            .apply(doc)
        )


def test_copy_of_a_changed_model_to_the_whole_document_is_validated() -> None:
    doc = Node(children=[Node(name="a")])
    patch = JsonPatch().replace("/children/0/count", "x").copy("", from_="/children/0")
    with pytest.raises(ValidationError):
        patch.apply(doc)


def test_copy_of_a_changed_list_is_validated() -> None:
    doc = Node(children=[Node(children=[Node()])])
    result = (
        JsonPatch()
        .add("/children/0/children/-", {"name": "b"})
        .copy("/children/-", from_="/children/0")
        .apply(doc)
    )
    assert result.children[1].children == [Node(), Node(name="b")]


def test_shared_values_in_the_document_are_not_changed_together() -> None:
    shared = [1]
    result = JsonPatch().add("/a/-", 2).apply({"a": shared, "b": shared})
    assert result == {"a": [1, 2], "b": [1]}
    node = Node(name="x")
    tree = Node(children=[node, node])
    changed = JsonPatch().replace("/children/0/name", "y").apply(tree)
    assert [child.name for child in changed.children] == ["y", "x"]
    nodes = JsonPatch().replace("/0/name", "y").apply([node, node])
    assert [child.name for child in nodes] == ["y", "x"]
    value = {"p": shared, "q": shared}
    for patch in (JsonPatch().add("/x", value), JsonPatch().replace("/x", value)):
        result = patch.add("/x/p/-", 2).apply({"x": 0})
        assert result == {"x": {"p": [1, 2], "q": [1]}}


class Point(NamedTuple):
    x: Any
    y: int


class Parent(BaseModel):
    model_config = ConfigDict(extra="allow")

    items: list[Any] = []
    _first: Any = PrivateAttr(default=None)


def test_copy_of_the_document_keeps_classes_and_private_attributes() -> None:
    item = [1]
    parent = Parent(items=[item], extra=item)
    parent._first = parent
    point = Point([1], 2)
    doc = {"p": parent, "d": defaultdict(list, a=[1]), "t": point}
    result = JsonPatch().add("/p/items/0/-", 2).add("/d/a/-", 2).apply(doc)
    assert result["p"].items == [[1, 2]]
    assert result["p"].__pydantic_extra__ == {"extra": [1]}
    assert result["p"].__pydantic_extra__["extra"] is not item
    assert result["p"]._first is result["p"]
    assert result["d"]["new"] == [] and result["d"]["a"] == [1, 2]
    assert result["t"] == point and result["t"].x is not point.x
    assert (item, doc["d"]) == ([1], {"a": [1]})


def test_circular_document_is_rejected() -> None:
    doc: list[Any] = []
    doc.append(doc)
    with pytest.raises(ValueError, match="circular"):
        JsonPatch().apply(doc)


class Dumped(BaseModel):
    model_config = ConfigDict(ser_json_timedelta="float", ser_json_bytes="base64")

    size: int = 5
    sizes: dict[str, int] = {"a": 1}
    time: timedelta = timedelta(seconds=90)
    raw: bytes = b"\xff"
    values: dict[str, Base64Bytes] = {}
    hidden: int = Field(default=3, exclude=True)
    renamed: int = Field(default=4, serialization_alias="reNamed")

    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        return {**super().model_dump(**kwargs), "time": None, "size": None}

    @field_serializer("size")
    def _size(self, value: int) -> str:
        return f"{value}Gi"

    @field_serializer("sizes")
    def _sizes(self, value: dict[str, int]) -> dict[str, str]:
        return {key: f"{item}Gi" for key, item in value.items()}


def test_test_operation_uses_the_serializer_of_the_field() -> None:
    doc = Dumped(values={"u": base64.b64encode(b"admin")})
    dumped = json.loads(doc.model_dump_json(by_alias=True))
    JsonPatch().test("", dumped).apply(doc)
    for name, value in dumped.items():
        JsonPatch().test(f"/{name}", value).apply(doc)
        JsonPatch().test(f"/0/{name}", value).apply([doc])
        JsonPatch().test(f"/{name}", value).apply(RootModel[Dumped](doc))
    JsonPatch().test("/sizes/a", "1Gi").test("/hidden", 3).apply(doc)
    JsonPatch().test("/values/u", dumped["values"]["u"]).apply(doc)
    for path, python_value in (("/size", 5), ("/sizes/a", 1), ("/time", "PT1M30S")):
        with pytest.raises(JsonPatchTestFailedError):
            JsonPatch().test(path, python_value).apply(doc)


def test_test_operation_after_a_change_sees_the_value_of_the_patch() -> None:
    doc = Dumped()
    JsonPatch().replace("/size", "7").test("/size", "7").apply(doc)
    JsonPatch().replace("/size", 7).test("/raw", "_w==").apply(doc)


def test_only_the_innermost_model_is_validated() -> None:
    class Limit(BaseModel):
        spec: Spec = Spec()

        @model_validator(mode="after")
        def _check(self) -> Limit:
            if self.spec.replicas > 3:
                raise ValueError("too many")
            return self

    # As with an assignment, the models around the changed one are not validated.
    result = JsonPatch().replace("/spec/replicas", 9).apply(Limit())
    assert result.spec.replicas == 9
    with pytest.raises(ValidationError, match="too many"):
        JsonPatch().replace("/spec", {"replicas": 9}).apply(Limit())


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
    # As a whole it can be replaced.
    assert JsonPatch().replace("", {"labels": {}}).apply(doc) == Frozen()
    result = JsonPatch().replace("/f", {"labels": {}}).apply({"f": doc})
    assert result == {"f": {"labels": {}}}


def test_value_of_a_frozen_field_can_be_copied() -> None:
    class Partly(BaseModel):
        value: Base64Bytes = Field(default=b"", frozen=True)
        other: Base64Bytes = b""

    doc = Partly(value=base64.b64encode(b"admin"))
    assert JsonPatch().copy("/other", from_="/value").apply(doc).other == b"admin"


def test_json_objects_use_the_validation_alias() -> None:
    class Alias(BaseModel):
        name: Optional[str] = Field(default=None, serialization_alias="nodeName")

    class Outer(BaseModel):
        a: Alias = Alias()

    assert JsonPatch().replace("/a/nodeName", "x").apply(Outer()).a.name == "x"
    assert JsonPatch().replace("/a", {"nodeName": "x"}).apply(Outer()).a.name is None
    assert JsonPatch().replace("/a", {"name": "x"}).apply(Outer()).a.name == "x"
