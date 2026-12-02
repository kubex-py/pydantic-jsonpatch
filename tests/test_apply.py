from __future__ import annotations

import base64
import copy
import dataclasses
import functools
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
    BeforeValidator,
    ConfigDict,
    Field,
    Json,
    PrivateAttr,
    RootModel,
    SecretStr,
    ValidationError,
    computed_field,
    create_model,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)
from pydantic.dataclasses import dataclass
from pydantic_core import core_schema, to_jsonable_python
from pydantic_jsonpointer import PointerNotFoundError, register
from pydantic_jsonpointer.adapters import DictAdapter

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
    moved = JsonPatch().move("/other", from_="/value").apply(doc)
    assert moved.value is None and isinstance(moved.other, Opaque)
    copied = JsonPatch().copy("/items/-", from_="/value").apply(doc)
    assert isinstance(copied.items[1], Opaque)


class Encodings(BaseModel):
    model_config = ConfigDict(extra="allow")

    values: dict[str, Base64Bytes] = {}
    json_: list[Json[Any]] = Field(default=[], alias="json")
    secrets: dict[str, SecretStr] = {}
    raw: bytes = b""
    value: Base64Bytes = b""
    other: Optional[bytes] = None
    optional: Optional[Base64Bytes] = None


@pytest.mark.parametrize("content", (b"admin", b"administrator123"))
def test_part_of_a_field_that_validation_changes_is_rejected(content: bytes) -> None:
    doc = Encodings.model_validate(
        {
            "values": {"u": base64.b64encode(content)},
            "json": ["[1]"],
            "secrets": {"s": "secret"},
            "x": 1,
        }
    )
    before = doc.model_copy(deep=True)
    for patch in (
        JsonPatch().add("/values/p", "cHc="),
        JsonPatch().remove("/values/u"),
        JsonPatch().add("/json/-", "[2]"),
        JsonPatch().add("/json/0/-", 2),
    ):
        with pytest.raises(JsonPatchError, match="only the whole field"):
            patch.apply(doc)
    assert doc == before
    values = {"p": "cHc="}
    result = JsonPatch().replace("/values", values).replace("/json", ["[2]"]).apply(doc)
    assert (result.values, result.json_) == ({"p": b"pw"}, [[2]])
    result = JsonPatch().add("/secrets/t", "other").apply(doc)
    assert result.secrets == {"s": SecretStr("secret"), "t": SecretStr("other")}
    # In a field without values, and after it was replaced, there is nothing to change.
    patch = JsonPatch().add("/values/p", "cHc=")
    assert patch.apply(Encodings()).values == {"p": b"pw"}
    patch = JsonPatch().replace("/values", {"a": "YQ=="}).add("/values/p", "cHc=")
    assert patch.apply(doc).values == {"a": b"a", "p": b"pw"}


def test_copy_of_a_value_that_validation_changes_is_rejected() -> None:
    encoded = base64.b64encode(b"administrator123")
    doc = Encodings.model_validate(
        {"values": {"u": encoded}, "value": encoded, "optional": encoded}
    )
    for patch in (
        JsonPatch().copy("/value", from_="/values/u"),
        JsonPatch().copy("/other", from_="/value"),
        JsonPatch().move("/value", from_="/optional"),
        JsonPatch().copy("", from_="/values"),
    ):
        with pytest.raises(JsonPatchError, match="can't be copied or moved"):
            patch.apply(doc)
    # What isn't in a field isn't validated.
    patch = JsonPatch().copy("/x", from_="/m/values/u")
    assert patch.apply({"m": doc})["x"] == b"administrator123"
    patch = JsonPatch().copy("", from_="/m/values")
    assert patch.apply({"m": doc}) == {"u": b"administrator123"}
    # A value of the patch is.
    patch = JsonPatch().replace("/value", "YQ==").copy("/other", from_="/value")
    assert patch.apply(doc).other == b"YQ=="
    assert JsonPatch().copy("/other", from_="/raw").apply(doc).other == b""


@pytest.mark.parametrize(
    ("validator", "value"),
    (
        (lambda v: v + 1, 1),
        (lambda v: min(v + 1, 10), 8),  # gives itself only at the second time
        (lambda v: 1 / 0, None),
    ),
)
def test_part_of_a_field_with_an_unstable_validator(validator: Any, value: Any) -> None:
    class Values(BaseModel):
        values: list[Annotated[int, AfterValidator(validator)]] = []

    doc = Values.model_construct(values=[3])
    with pytest.raises(JsonPatchError, match="Values.values") as exc_info:
        JsonPatch().add("/values/-", 1).apply(doc)
    if value is None:
        assert exc_info.value.__cause__ is not None
        assert isinstance(exc_info.value.__cause__.__cause__, ZeroDivisionError)
    else:
        result = JsonPatch().replace("/values", [value]).apply(doc)
        assert result.values == [value + 1]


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
        with pytest.raises(JsonPatchError, match="only the whole field"):
            JsonPatch().add(path, "1").apply(doc)
    assert JsonPatch().replace("/split", "c").apply(doc).split == ["c"]
    assert doc.grown == [1, 0]


def test_part_of_a_field_that_was_not_valid_is_rejected() -> None:
    class Times(BaseModel):
        times: dict[str, timedelta] = {"a": 5}  # type: ignore[dict-item]

    with pytest.raises(JsonPatchError, match="Times.times"):
        JsonPatch().add("/times/b", 6).apply(Times())
    doc = Pod(name="web")
    doc.spec.labels["a"] = 1  # type: ignore[assignment]
    with pytest.raises(JsonPatchError, match="Spec.labels"):
        JsonPatch().remove("/spec/labels/a").apply(doc)
    assert JsonPatch().replace("/spec/labels", {}).apply(doc) == Pod(name="web")


def test_part_of_a_field_keeps_the_objects_in_it() -> None:
    class Hidden(BaseModel):
        shown: int = 1
        hidden: int = Field(default=2, exclude=True)
        _private: int = PrivateAttr(default=3)

    class Array:
        def __eq__(self, other: object) -> bool:
            raise ValueError("ambiguous")

    class Holder(BaseModel):
        model_config = ConfigDict(arbitrary_types_allowed=True)

        pairs: dict[str, tuple[Hidden, float]] = {}
        arrays: list[Array] = []
        new: list[Array] = []

        @field_validator("new")
        @classmethod
        def _new(cls, value: Any) -> Any:
            return [Array() for _ in value]

    doc = Holder.model_validate({"pairs": {"a": ({"hidden": 5}, "nan")}})
    doc.pairs["a"][0]._private = 6
    result = JsonPatch().add("/pairs/b", [{}, "1"]).apply(doc)
    assert result.pairs["a"][0] == doc.pairs["a"][0]
    assert result.pairs["a"][0]._private == 6
    assert result.pairs["b"] == (Hidden(), 1.0)
    arrays = JsonPatch().remove("/arrays/0").apply(Holder(arrays=[Array(), Array()]))
    assert len(arrays.arrays) == 1
    with pytest.raises(JsonPatchError, match="Holder.new"):
        JsonPatch().remove("/new/0").apply(Holder(new=[Array()]))


def test_part_of_a_field_with_extra_values_that_change_is_rejected() -> None:
    class Extra(BaseModel):
        model_config = ConfigDict(extra="allow")

        @model_validator(mode="after")
        def _count(self) -> Extra:
            assert self.__pydantic_extra__ is not None
            self.__pydantic_extra__["n"] += 1
            return self

    model = create_model("Extras", items=(list[Extra], []))
    doc = model.model_construct(items=[Extra(n=1)])
    with pytest.raises(JsonPatchError, match="Extras.items"):
        JsonPatch().add("/items/-", {"n": 1}).apply(doc)


def test_part_of_a_field_that_would_lose_private_attributes_is_rejected() -> None:
    class Item(BaseModel):
        model_config = ConfigDict(revalidate_instances="always", extra="allow")

        _private: int = PrivateAttr(default=0)

    class Items_(BaseModel):
        items: list[Item] = []

    doc = Items_(items=[Item()])
    assert len(JsonPatch().add("/items/-", {}).apply(doc).items) == 2
    doc.items[0]._private = 7
    with pytest.raises(JsonPatchError, match="Items_.items"):
        JsonPatch().add("/items/-", {}).apply(doc)


class Counter(BaseModel):
    count: int = 0

    @model_validator(mode="after")
    def _increment(self) -> Counter:
        self.__dict__["count"] += 1
        return self


class Counters(BaseModel):
    model_config = ConfigDict(revalidate_instances="always")

    counters: list[Counter] = []
    others: list[Counter] = []


@dataclass
class Point3:
    x: int = 0

    @model_validator(mode="after")
    def _increment(self) -> Point3:
        self.x += 1
        return self


@pytest.mark.parametrize(
    ("annotation", "item"),
    (
        (Point3, Point3(x=1)),
        (Annotated[set[int], BeforeValidator(lambda v: v.add(len(v)) or v)], {0, 7}),
        (int, True),
        (float, 1),
        (tuple[int, ...], [1]),
        (dict[str, int], defaultdict(int, a=1)),
    ),
)
def test_part_of_a_field_with_an_item_that_changes_is_rejected(
    annotation: Any, item: Any
) -> None:
    model = create_model("Values", values=(list[annotation], []))
    doc = model.model_construct(values=[item, item])
    before = copy.deepcopy(item)
    with pytest.raises(JsonPatchError, match="Values.values"):
        JsonPatch().remove("/values/0").apply(doc)
    assert item == before


def test_part_of_a_field_with_items_that_compare_by_identity() -> None:
    class Item(BaseModel):
        _private: Any = PrivateAttr(default_factory=Opaque)

        @functools.cached_property
        def cached(self) -> Any:
            return Opaque()

    @dataclasses.dataclass
    class Data:
        opaque: Any

    class Holder(BaseModel):
        items: list[Item] = []
        data: list[Data] = []
        roots: list[Items] = []

    doc = Holder(items=[Item()], roots=[Items([Container(name="a")])])
    doc.data.append(Data(Opaque()))
    assert doc.items[0].cached
    result = (
        JsonPatch()
        .add("/items/-", {})
        .add("/data/-", {"opaque": 1})
        .add("/roots/-", [])
        .apply(doc)
    )
    assert (len(result.items), len(result.data), len(result.roots)) == (2, 2, 2)


def test_validators_that_change_models_do_not_change_the_document() -> None:
    doc = Counters(counters=[Counter()])
    count = doc.counters[0].count
    patch = JsonPatch().copy("/x", from_="/m/counters")
    result = patch.apply({"m": doc})
    assert result["m"].counters[0].count == result["x"][0].count == count
    assert doc.counters[0].count == count
    # A model in the patch is validated as with an assignment.
    result = JsonPatch().replace("/m/others", [Counter()]).apply({"m": doc})
    assert result["m"].others[0].count == Counter().count + 1


def test_validators_that_change_their_input_do_not_change_the_document() -> None:
    class Mutable:
        count = 0

    class Values(BaseModel):
        model_config = ConfigDict(arbitrary_types_allowed=True)

        log: list[int] = []
        values: list[Mutable] = []
        more: list[int] = []

        @field_validator("values", mode="before")
        @classmethod
        def _count(cls, value: Any, info: Any) -> Any:
            info.data["log"].append(1)
            for item in value:
                item.count += 1
            return value

        @model_validator(mode="wrap")
        @classmethod
        def _wrap(cls, value: Any, handler: Any) -> Any:
            if isinstance(value, Values):
                value.more.append(1)
            return handler(value)

    doc = Values.model_construct(log=[], values=[Mutable()], more=[])
    patch = JsonPatch().remove("/values/0").replace("/more", [2])
    assert patch.apply(doc).more == [2]
    assert (doc.log, doc.values[0].count, doc.more) == ([], 0, [])


def test_edit_of_an_item_and_then_of_the_list() -> None:
    class Windows(BaseModel):
        windows: list[Window] = []
        kind: str = "a"

        @field_validator("windows")
        @classmethod
        def _check(cls, value: Any, info: Any) -> Any:
            # A validator that reads another field, which can be changed too.
            assert "kind" not in info.data or info.data["kind"]
            return value

    window = {"start": "2026-01-01T00:00:00", "end": "2026-01-02T00:00:00"}
    doc = Windows.model_validate({"windows": [window]})
    edit = {"op": "replace", "path": "/windows/0/start", "value": "2026-01-01T05:00:00"}
    append = {"op": "add", "path": "/windows/-", "value": window}
    kind = {"op": "replace", "path": "/kind", "value": "b"}
    for operations in ((edit, append, kind), (kind, append, edit)):
        result = _patch(*operations).apply(doc)
        assert [w.start.hour for w in result.windows] == [5, 0]
        assert result.kind == "b"


class Assigned(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    value: Base64Str = ""
    times: list[datetime] = []
    window: Optional[Window] = None
    count: int = 0

    @model_validator(mode="after")
    def _check(self) -> Assigned:
        assert all(time.year > 2000 for time in self.times)
        assert self.window is None or self.window.start.year > 2000
        assert self.count != 5 or self.times
        return self


def test_validate_assignment_model_is_validated_after_the_last_operation() -> None:
    doc = Assigned()
    assert JsonPatch().replace("/value", "YWJjZA==").apply(doc).value == "abcd"
    result = JsonPatch().replace("/count", "x").replace("/count", "1").apply(doc)
    assert (result.count, result.model_fields_set) == (1, {"count"})
    with pytest.raises(ValidationError):
        JsonPatch().replace("/count", "x").apply(doc)
    result = (
        JsonPatch()
        .replace("/count", 5)
        .add("/times/-", "2026-01-01T00:00:00")
        .replace("/value", "YWJj")
        .apply(doc)
    )
    assert result == Assigned(value="YWJj", times=[datetime(2026, 1, 1)], count=5)
    with pytest.raises(JsonPatchError, match="non-Optional"):
        JsonPatch().remove("/count").apply(doc)
    assert JsonPatch().remove("/window").apply(doc).window is None

    class Needed(BaseModel):
        model_config = ConfigDict(validate_assignment=True)

        a: Optional[int]
        b: int = 0

        @model_validator(mode="after")
        def _check(self) -> Needed:
            assert self.a is not None
            return self

    removed = JsonPatch().remove("/a")
    with pytest.raises(ValidationError):
        removed.apply(Needed(a=1))
    assert removed.add("/a", "2").apply(Needed(a=1)) == Needed(a=2)

    seen: list[Any] = []

    class Seen(BaseModel):
        model_config = ConfigDict(validate_assignment=True)

        a: Optional[int]

        @field_validator("a")
        @classmethod
        def _check(cls, value: Any) -> Any:
            seen.append(value)
            return value

    assert JsonPatch().remove("/a").apply(Seen(a=1)).a is None
    assert seen == [1, None]
    patch = JsonPatch().add("/a", 1).remove("/a")
    assert patch.apply(Seen.model_construct(**{})) == Seen(a=None)
    with pytest.raises(JsonPatchError, match="not set"):
        JsonPatch().replace("/a", 1).apply(Needed.model_construct(**{}))


def test_validate_assignment_model_with_a_changed_model() -> None:
    window = Window(start=datetime(2026, 1, 1), end=datetime(2026, 1, 2))
    doc = Assigned(window=window)
    # The window is only valid after the last change.
    patch = JsonPatch().replace("/window/start", "2026-03-01T00:00:00")
    patch.replace("/count", 1).replace("/window/end", "2026-04-01T00:00:00")
    assert patch.apply(doc).window == Window(
        start=datetime(2026, 3, 1), end=datetime(2026, 4, 1)
    )

    class Two(BaseModel):
        model_config = ConfigDict(validate_assignment=True)

        a: Window
        b: Optional[Window] = None

        @model_validator(mode="after")
        def _check(self) -> Two:
            assert self.b is None or self.b.start.year > 2000
            return self

    patch = JsonPatch().replace("/a/start", "2026-01-01T05:00:00")
    result = patch.copy("/b", from_="/a").apply(Two(a=window))
    assert result.b == result.a
    assert result.a.start == datetime(2026, 1, 1, 5)


def test_wrap_validator_sees_the_old_value() -> None:
    class Wrapped(BaseModel):
        a: datetime
        b: datetime

        @model_validator(mode="wrap")
        @classmethod
        def _wrap(cls, value: Any, handler: Any) -> Any:
            if isinstance(value, Wrapped):
                assert isinstance(value.a, datetime) and isinstance(value.b, datetime)
            return handler(value)

    doc = Wrapped(a=datetime(2026, 1, 1), b=datetime(2026, 1, 2))
    result = (
        JsonPatch()
        .replace("/a", "2026-02-01T00:00:00")
        .replace("/b", "2026-02-02T00:00:00")
        .apply(doc)
    )
    assert result == Wrapped(a=datetime(2026, 2, 1), b=datetime(2026, 2, 2))


def test_wrap_validator_does_not_see_a_field_that_was_not_set() -> None:
    seen: list[dict[str, Any]] = []

    class Wrapped(BaseModel):
        value: int

        @model_validator(mode="wrap")
        @classmethod
        def _wrap(cls, value: Any, handler: Any) -> Any:
            if isinstance(value, Wrapped):
                seen.append({**value.__dict__, "set": value.model_fields_set.copy()})
            return handler(value)

    result = JsonPatch().add("/value", "1").apply(Wrapped.model_construct(**{}))
    assert (result.value, result.model_fields_set) == (1, {"value"})
    assert seen == [{"set": set()}]


class Revalidated(BaseModel):
    model_config = ConfigDict(revalidate_instances="always")

    value: Annotated[int, AfterValidator(lambda v: v * 2)] = 0
    data: Base64Str = ""
    plain: int = 0


class Revalidating(BaseModel):
    item: Revalidated = Revalidated()
    other: Optional[Revalidated] = None
    items: list[Revalidated] = [Revalidated()]


@pytest.mark.parametrize("field", ("value", "data"))
def test_changed_model_is_not_validated_again(field: str) -> None:
    value: Any = 5 if field == "value" else "YWJjZA=="
    expected: Any = 10 if field == "value" else "abcd"
    doc = Revalidating()
    change = JsonPatch().replace(f"/items/0/{field}", value)
    assert getattr(change.apply(doc).items[0], field) == expected
    # Validating the list validates the item, and not only what the patch set in it.
    with pytest.raises(JsonPatchError, match="around a changed model") as exc_info:
        change.add("/items/-", {}).test("/item/plain", 0).apply(doc)
    assert exc_info.value.index == 1
    with pytest.raises(JsonPatchError, match="around a changed model"):
        JsonPatch().replace(f"/item/{field}", value).copy(
            "/other", from_="/item"
        ).apply(doc)
    # The operation is the one that changed the model of the error, not of its copy.
    patch = JsonPatch().replace(f"/0/items/0/{field}", value).add("/0/items/-", {})
    patch.copy("/-", from_="/0").add("/1/items/-", {})
    with pytest.raises(JsonPatchError) as exc_info:
        patch.apply([doc])
    assert exc_info.value.index == 1
    result = JsonPatch().replace("/items/0/plain", "3").add("/items/-", {}).apply(doc)
    assert [item.plain for item in result.items] == [3, 0]


class Wide(BaseModel):
    item: Revalidated = Revalidated()
    extra: dict[str, Any] = {}


@pytest.mark.parametrize(
    "operations",
    (
        (
            {"op": "replace", "path": "/extra/item/value", "value": 5},
            {"op": "move", "path": "", "from": "/extra"},
        ),
        (
            {"op": "copy", "path": "", "from": "/extra"},
            {"op": "replace", "path": "/item/value", "value": 5},
        ),
        (
            {"op": "replace", "path": "", "value": {"item": Revalidated()}},
            {"op": "replace", "path": "/item/value", "value": 5},
        ),
    ),
)
def test_changed_model_in_a_replaced_document_is_not_validated_again(
    operations: Any,
) -> None:
    doc = Wide(extra={"item": Revalidated()})
    with pytest.raises(JsonPatchError, match="around a changed model") as exc_info:
        _patch(*operations).apply(doc)
    assert exc_info.value.operation.path in ("/extra/item/value", "/item/value")
    plain = [{**op, "path": op["path"].replace("value", "plain")} for op in operations]
    assert _patch(*plain).apply(doc).item == Revalidated(plain=5)
    # Without a model there is nothing that was validated before.
    doc = Wide(extra={"item": {}})
    replaced = _patch({"op": "replace", "path": "", "value": {"item": {"value": 5}}})
    assert replaced.apply(doc).item.value == 10
    # A model in the patch is validated as with an assignment.
    item = Revalidated(value=1)
    assert JsonPatch().replace("", {"item": item}).apply(doc).item.value == 4


def test_copy_of_a_model_in_a_field_of_any_type() -> None:
    class Holder(BaseModel):
        item: Optional[Revalidated] = None
        any_: Any = None
        extra: dict[str, Any] = {}

    doc = Holder(any_=Revalidated(value=1), extra={"a": [Revalidated(value=1)]})
    for from_ in ("/any_", "/extra/a/0"):
        with pytest.raises(JsonPatchError, match="can't be copied or moved"):
            JsonPatch().copy("/item", from_=from_).apply(doc)
    doc = Holder(any_=Revalidated(plain=1))
    assert JsonPatch().copy("/item", from_="/any_").apply(doc).item == doc.any_
    for path in ("/extra/z", "/extra/a/1"):
        # Also when something else in the field changed.
        doc = Holder(extra={"a": [Revalidated(value=1)]})
        patch = JsonPatch().add(path, 1)
        for moved in (
            patch.model_copy(deep=True).copy("/item", from_="/extra/a/0"),
            patch.model_copy(deep=True).move("/item", from_="/extra/a/0"),
            patch.model_copy(deep=True).copy("", from_="/extra"),
        ):
            with pytest.raises(JsonPatchError, match="can't be copied or moved"):
                moved.apply(doc)
    # A model in the patch is validated as with an assignment.
    given = Revalidated(value=1)
    patch = JsonPatch().replace("/any_", given).copy("/item", from_="/any_")
    patch.copy("/any_", from_="/item").add("/extra/b", given)
    result = patch.copy("/item", from_="/extra/b").apply(Holder())
    assert result.item is not None and result.item.value == 4
    # What counts is what it is after its change.
    doc = Holder(any_=Revalidated(value=1))
    patch = JsonPatch().replace("/any_/value", 0).copy("/item", from_="/any_")
    assert patch.apply(doc).item == Revalidated()


def test_models_of_a_subclass_can_be_copied_and_changed() -> None:
    class Base(BaseModel):
        model_config = ConfigDict(extra="forbid", revalidate_instances="always")

        name: str = "a"

    class Sub(Base):
        count: int = 0

    class Holder(BaseModel):
        one: Sub = Sub()
        two: Base = Base()
        items: list[Sub] = [Sub(), Sub(count=1)]

    patch = (
        JsonPatch().move("/items/0", from_="/items/1").copy("/items/-", from_="/one")
    )
    patch.replace("/items/0/count", "5").add("/items/-", {"count": 2})
    result = patch.apply(Holder())
    assert [item.count for item in result.items] == [5, 0, 0, 2]


def test_copy_of_a_model_that_validation_changes_is_rejected() -> None:
    class Copied(BaseModel):
        a: Annotated[Node, AfterValidator(lambda m: m.model_copy(update={"count": 1}))]
        b: Optional[Node] = None
        c: Optional[Counter] = None
        d: Optional[Counter] = None
        e: Optional[Revalidated] = None
        f: Optional[Revalidated] = None

    doc = Copied(a=Node(), c=Counter(), e=Revalidated(value=1))
    assert JsonPatch().copy("/b", from_="/a").apply(doc).b == Node(count=1)
    for from_, path in (("/c", "/d"), ("/e", "/f")):
        for patch in (
            JsonPatch().copy(path, from_=from_),
            JsonPatch().move(path, from_=from_),
        ):
            with pytest.raises(JsonPatchError, match="can't be copied or moved"):
                patch.apply(doc)


def test_copy_of_a_value_with_a_failing_validator_has_its_error() -> None:
    class Failing(BaseModel):
        a: list[int] = []
        b: list[int] = []

        @field_validator("a")
        @classmethod
        def _check(cls, value: Any) -> Any:
            raise NameError("x")

    for patch in (JsonPatch().copy("/b", from_="/a"), JsonPatch().add("/a/-", 1)):
        with pytest.raises(JsonPatchError) as exc_info:
            patch.apply(Failing())
        assert exc_info.value.__cause__ is not None
        assert isinstance(exc_info.value.__cause__.__cause__, NameError)


def test_model_behind_another_adapter() -> None:
    @dataclasses.dataclass
    class Wrapper:
        model: Any

    class WrapperAdapter(DictAdapter):
        def get(self, parent: Any, key: Any) -> Any:
            return getattr(parent, key)

    register(Wrapper, WrapperAdapter())
    for patch in (
        JsonPatch().replace("/w/model/name", "x"),
        JsonPatch().test("/w/model/name", ""),
    ):
        with pytest.raises(JsonPatchError, match="Node is not in"):
            patch.apply({"w": Wrapper(Node())})


def test_model_with_an_unusual_core_schema() -> None:
    class Unusual(BaseModel):
        value: int = 0
        values: list[int] = []

        @classmethod
        def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> Any:
            schema = handler(source)
            return core_schema.json_or_python_schema(schema, schema)

    doc = {"m": Unusual(values=[1])}
    assert JsonPatch().copy("/x", from_="/m/value").apply(doc)["x"] == 0
    assert JsonPatch().test("/m/value", 0).apply(doc) == doc
    for path in ("/m/value", "/m/values/0"):
        with pytest.raises(JsonPatchError, match="Unusual"):
            JsonPatch().replace(path, 2).apply(doc)


class Shape(BaseModel):
    """A recursive union with fields that have the names of core schema members."""

    kind: Literal["shape"] = "shape"
    metadata: Optional[Any] = None
    default: Union[Shape, Circle, None] = Field(default=None, discriminator="kind")
    ref: str = ""
    type: list[int] = []


class Circle(BaseModel):
    kind: Literal["circle"] = "circle"
    shapes: list[Shape] = []


Shape.model_rebuild()


def test_model_with_fields_named_like_core_schema_members() -> None:
    patch = JsonPatch().replace("/ref", "a").replace("/default", {"kind": "circle"})
    patch.add("/type/-", "1")
    result = patch.apply(Shape())
    assert result == Shape(ref="a", default=Circle(), type=[1])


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


class Child(BaseModel):
    name: str = ""
    parent: Any = Field(default=None, exclude=True)
    children: list[Child] = []

    @functools.cached_property
    def cached(self) -> Any:
        return {"child": self}


def test_copy_of_the_document_keeps_references_to_parents() -> None:
    child = Child(name="c")
    doc = Child(name="p", children=[child])
    child.parent = doc
    assert doc.cached["child"] is doc
    result = JsonPatch().replace("/children/0/name", "d").apply(doc)
    assert result.children[0].name == "d" and child.name == "c"
    assert result.children[0].parent is result
    assert result.cached["child"] is result
    result = JsonPatch().add("/children/-", {"name": "n"}).apply(doc)
    assert [item.name for item in result.children] == ["c", "n"]

    class Private(BaseModel):
        items: list[Private] = []
        values: list[Any] = []
        _parent: Any = PrivateAttr(default=None)

    parent = Private(items=[Private()])
    parent.items[0]._parent = parent
    parent.values.append(parent.values)
    patch = JsonPatch().add("/items/-", {}).add("/values/-", 1)
    changed = patch.apply(parent)
    assert changed.items[0]._parent is changed and len(changed.values) == 2
    for path in ("", "/values"):
        with pytest.raises(JsonPatchError, match="(?i)circular"):
            JsonPatch().add("/values/-", 1).test(path, 1).apply(parent)
    items: list[Any] = [1]
    items.append(items)
    copied = JsonPatch().add("/-", 2).apply(items)
    assert copied[1] is copied and copied[2] == 2 and len(items) == 2


def test_copy_of_the_document_keeps_attributes_of_subclasses() -> None:
    class Labels(dict[str, Any]):
        note: list[int]

    class Names(list[Any]):
        note: list[int]

    labels, names = Labels(a=[1]), Names([[1]])
    labels.note = names.note = [0]
    documents: list[Any] = [labels, names]
    for doc in documents:
        result = JsonPatch().apply(doc)
        assert type(result) is type(doc) and result == doc
        result.note.append(1)
        assert doc.note == [0]
        key = 0 if isinstance(doc, list) else "a"
        assert result[key] is not doc[key]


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


class Doc(BaseModel):
    # Before 2.6 pydantic uses this config for the models in it too.
    model_config = Dumped.model_config

    dumped: Dumped = Dumped()
    items: list[Dumped] = []
    more: dict[str, Any] = {}


def test_test_operation_after_a_change_sees_the_value_of_the_patch() -> None:
    doc = Doc(items=[Dumped()])
    dumped = json.loads(doc.model_dump_json(by_alias=True))
    for path in ("/dumped", "/items/0"):
        patch = JsonPatch().replace(f"{path}/size", "7")
        patch.test(f"{path}/size", "7").test(f"{path}/raw", "_w==")
        expected = copy.deepcopy(dumped)
        target = expected["dumped"] if path == "/dumped" else expected["items"][0]
        target["size"] = "7"
        patch.test(path, target).test("", expected)
        patch.test("/items", expected["items"]).apply(doc)
        # What is not serialized isn't in the JSON form of the model.
        patch = JsonPatch().replace(f"{path}/hidden", 9).test("", dumped)
        patch.test(f"{path}/hidden", 9).apply(doc)
    # A JSON object stays as it was set, without the defaults.
    patch = JsonPatch().add("/items/-", {"size": "5"})
    patch.test("/items/1", {"size": "5"}).test(
        "/items", [*dumped["items"], {"size": "5"}]
    )
    patch.test("/items/0/size", "5Gi").apply(doc)
    patch = JsonPatch().copy("/items/-", from_="/dumped")
    patch.test("/items/1", dumped["dumped"]).apply(doc)
    # Changes of a copy aren't changes of what was copied.
    patch = JsonPatch().add("/dumped/sizes/b", 2).copy("/items/-", from_="/dumped")
    patch.replace("/items/1/sizes/a", 9).test("/items/1/sizes", {"a": 9, "b": 2})
    patch.test("/dumped/sizes", {"a": "1Gi", "b": 2}).apply(doc)


def test_test_operation_on_parts_that_were_not_changed() -> None:
    class Parts(BaseModel):
        model_config = ConfigDict(ser_json_timedelta="float")

        sizes: dict[str, Any] = {"a": 1, "b": {"c": [1, 2]}}
        times: list[timedelta] = [timedelta(seconds=90), timedelta(seconds=60)]

        @field_serializer("sizes")
        def _sizes(self, value: dict[str, Any]) -> Any:
            return {**value, "a": "1Gi"}

    doc = Parts()
    JsonPatch().add("/sizes/x", 2).test("/sizes/a", "1Gi").test("/sizes/x", 2).test(
        "/sizes", {"a": "1Gi", "b": {"c": [1, 2]}, "x": 2}
    ).apply(doc)
    JsonPatch().add("/sizes/a", 1).test("/sizes/a", 1).apply(doc)
    JsonPatch().add("/sizes/b/c/-", 3).test("/sizes/b", {"c": [1, 2, 3]}).test(
        "/sizes/a", "1Gi"
    ).apply(doc)
    JsonPatch().add("/times/-", 5).test("/times/0", 90.0).test(
        "/times", [90.0, 60.0, 5]
    ).apply(doc)
    JsonPatch().add("/times/2", 5).test("/times", [90.0, 60.0, 5]).apply(doc)
    JsonPatch().replace("/times/0", 5).test("/times", [5, 60.0]).apply(doc)
    plain = [to_jsonable_python(time) for time in doc.times]
    JsonPatch().remove("/times/1").test("/times/0", 90.0).test("/times", [90.0]).apply(
        doc
    )
    JsonPatch().add("/times/1", 5).test("/times", [90.0, 5, plain[1]]).apply(doc)
    # The items after it move, and are not known by their position anymore.
    JsonPatch().remove("/times/0").test("/times/0", plain[1]).apply(doc)
    JsonPatch().add("/times/0", 5).test("/times", [5, *plain]).apply(doc)


class Priced(BaseModel):
    price: int = 2
    quantity: int = 3
    label: bytes = b"a"

    @model_serializer(mode="wrap")
    def _total(self, handler: Any) -> dict[str, Any]:
        dumped: dict[str, Any] = handler(self)
        return {**dumped, "total": dumped["price"] * dumped["quantity"]}


class Text(BaseModel):
    text: str = "a"
    more: list[int] = []

    @model_serializer
    def _text(self) -> str:
        return f"<{self.text}>"


def test_test_operation_uses_the_serializer_of_the_model() -> None:
    JsonPatch().test("/price", 2).apply(Priced())
    JsonPatch().test("", {"price": 2, "quantity": 3, "label": "a", "total": 6}).apply(
        Priced()
    )
    JsonPatch().test("", "<a>").test("/text", "a").apply(Text())
    doc = {"t": Text(), "p": Priced()}
    patch = JsonPatch().test("/t", "<a>").copy("/u", from_="/t").test("/u", "<a>")
    patch.apply(doc)
    # There is no JSON form of it with the change, so it is the one of its fields.
    patch = JsonPatch().replace("/t/text", "b").test("/t", {"text": "b", "more": []})
    patch.add("/t/more/-", 1).test("/t/more", [1]).apply(doc)
    patch = JsonPatch().replace("/p/price", 5).test("/p/price", 5)
    patch.test("/p", {"price": 5, "quantity": 3, "label": "a", "total": 6}).apply(doc)


class Shown(BaseModel):
    label: str = "a"
    count: int = 0


class ShownMore(Shown):
    more: int = 1


class Shows(BaseModel):
    child: Shown = Shown()
    plain: Shown = Shown()
    children: list[Shown] = [Shown()]

    @field_serializer("child")
    def _child(self, value: Shown) -> dict[str, Any]:
        return {"label": value.label.upper(), "count": value.count}

    @field_serializer("children")
    def _children(self, value: list[Shown]) -> list[Any]:
        return [{"label": item.label.upper(), "count": item.count} for item in value]


def test_test_operation_keeps_what_the_model_around_a_change_dumps() -> None:
    doc = Shows(plain=ShownMore())
    shown = {"label": "A", "count": 2}
    for path in ("/child", "/children/0"):
        patch = JsonPatch().replace(f"{path}/count", 2).test(path, shown)
        patch.test(
            "/children", [shown] if path != "/child" else [{**shown, "count": 0}]
        )
        patch.test(
            "",
            {
                "child": {**shown, "count": 2 if path == "/child" else 0},
                "plain": {"label": "a", "count": 0},
                "children": [{**shown, "count": 2 if path != "/child" else 0}],
            },
        ).apply(doc)
    patch = JsonPatch().replace("/plain/count", 2)
    patch.test("/plain", {"label": "a", "count": 2}).apply(doc)
    patch = JsonPatch().replace("/child/label", "b")
    patch.test("/child", {"label": "b", "count": 0}).apply(doc)

    # Not what it dumps for what was in this place before.
    patch = JsonPatch().replace("/children/1/count", 2).remove("/children/0")
    patch.test("/children", [{"label": "y", "count": 2}])
    patch.apply(Shows(children=[Shown(label="x"), Shown(label="y")]))

    class Tagged_(BaseModel):
        tags: list[str] = ["a", "b"]
        more: dict[str, str] = {"a": "b"}

    class Tags(BaseModel):
        child: Tagged_ = Tagged_()

        @field_serializer("child")
        def _child(self, value: Tagged_) -> Any:
            more = {key: item.upper() for key, item in value.more.items()}
            return {"tags": [tag.upper() for tag in value.tags], "more": more}

    patch = JsonPatch().add("/child/tags/-", "c").add("/child/more/c", "d")
    patch.test("/child/tags/0", "a")  # as its own model dumps it
    expected = {"tags": ["A", "B", "c"], "more": {"a": "B", "c": "d"}}
    patch.test("/child", expected).test("", {"child": expected}).apply(Tags())


def test_test_operation_on_a_root_model() -> None:
    class Times(RootModel[list[timedelta]]):
        model_config = ConfigDict(ser_json_timedelta="float")

    times = Times([timedelta(seconds=90), timedelta(seconds=60)])
    JsonPatch().test("/0", 90.0).test("", [90.0, 60.0]).apply(times)
    JsonPatch().remove("/1").test("/0", 90.0).test("", [90.0]).apply(times)


def test_test_operation_on_a_circular_document() -> None:
    doc: dict[str, Any] = {"n": Node()}
    doc["d"] = doc
    patch = JsonPatch().replace("/n/name", "a")
    assert patch.apply(doc)["d"]["n"].name == "a"
    with pytest.raises(JsonPatchError, match="circular"):
        patch.test("", {}).apply(doc)


class AnyParts(BaseModel):
    spec: dict[str, Any] = {}
    x: Any = None
    data: Union[list[int], dict[str, int]] = []


@pytest.mark.parametrize(
    "patch",
    (
        JsonPatch().add("/spec/x/-", 2).replace("/spec/x", {"a": 1}),
        JsonPatch().remove("/spec/x/0").remove("/spec/x").add("/spec/x", {"a": 1}),
        JsonPatch().add("/spec/x/0", 2).replace("/spec", {"x": {"a": 1}}),
    ),
)
def test_test_operation_after_a_list_became_an_object(patch: JsonPatch) -> None:
    doc = AnyParts(spec={"x": [1]})
    patch.test("/spec/x/a", 1).test("/spec/x", {"a": 1}).test("/spec", {"x": {"a": 1}})
    result = patch.test("", {"spec": {"x": {"a": 1}}, "x": None, "data": []}).apply(doc)
    assert result.spec == {"x": {"a": 1}}


def test_test_operation_after_an_object_moved_to_the_place_of_a_list() -> None:
    doc = AnyParts(x=[[1], {"a": 1}], data=[1])
    patch = JsonPatch().add("/x/0/-", 2).remove("/x/0").test("/x/0/a", 1)
    patch.test("/x", [{"a": 1}]).apply(doc)
    patch = JsonPatch().add("/data/-", 2).replace("/data", {"key": 3, "0": 4})
    patch.test("/data/key", 3).test("/data/0", 4).apply(doc)


def test_test_operation_with_parts_that_have_no_json_form() -> None:
    class Chunks(BaseModel):
        chunks: list[bytes] = [b"a", b"\xff"]
        name: str = "n"

    class Outer(BaseModel):
        inner: Chunks = Chunks()
        others: list[Chunks] = [Chunks()]

    doc = Chunks()
    JsonPatch().test("/chunks/0", "a").test("/name", "n").apply(doc)
    for path in ("", "/chunks", "/chunks/1"):
        with pytest.raises(JsonPatchError) as exc_info:
            JsonPatch().test(path, None).apply(doc)
        assert not isinstance(exc_info.value, JsonPatchTestFailedError)
    for patch in (
        JsonPatch().remove("/chunks/1"),
        JsonPatch().replace("/chunks", ["a"]),
    ):
        patch.test("/chunks", ["a"]).test("", {"chunks": ["a"], "name": "n"}).apply(doc)
    patch = JsonPatch().remove("/inner/chunks/1").test("/inner/chunks", ["a"])
    patch.test("/inner", {"chunks": ["a"], "name": "n"}).apply(Outer())
    patch = JsonPatch().remove("/others/0/chunks/1").test("/others/0/name", "n")
    patch.test("/others/0", {"chunks": ["a"], "name": "n"})
    patch.test("/others", [{"chunks": ["a"], "name": "n"}]).apply(Outer())


def test_test_operation_with_a_serializer_that_fails() -> None:
    class Failing(BaseModel):
        value: int = 5

        @field_serializer("value")
        def _value(self, value: int) -> str:
            raise ValueError("no")

    with pytest.raises(JsonPatchError) as exc_info:
        JsonPatch().test("/value", 5).apply(Failing())
    assert not isinstance(exc_info.value, JsonPatchTestFailedError)


def test_test_operation_with_a_computed_field_that_fails() -> None:
    class Computed(BaseModel):
        value: int = 0

        @computed_field  # type: ignore[prop-decorator, unused-ignore]
        @property
        def inverse(self) -> float:
            return 1 / self.value

    class Outer(BaseModel):
        computed: Computed = Computed()

    JsonPatch().test("/value", 0).apply(Computed())
    for doc, path in (
        (Computed(), ""),
        ({"x": Computed()}, "/x"),
        ([Computed()], ""),
        (Outer(), "/computed"),
    ):
        with pytest.raises(JsonPatchError, match="ZeroDivisionError"):
            JsonPatch().test(path, None).apply(doc)
    with pytest.raises(JsonPatchError, match="ZeroDivisionError"):
        JsonPatch().test("/x", Computed()).apply({"x": 1})
    # There is no original to take the computed value from.
    patch = JsonPatch().replace("/computed/value", 2)
    patch.test("/computed", {"value": 2}).apply(Outer())


@dataclass
class SortingData:
    tags: list[str]

    @model_serializer(mode="wrap")
    def _sort(self, handler: Any) -> Any:
        self.tags.sort()
        return handler(self)


def test_test_operation_does_not_change_dataclasses() -> None:
    data, value = SortingData(["b", "a"]), SortingData(["b", "a"])
    patch = JsonPatch().test("/p", value).test("/p", {"tags": ["a", "b"]})
    result = patch.apply({"p": data})
    assert result["p"].tags == data.tags == value.tags == ["b", "a"]
    patch = JsonPatch().replace("/x", value).test("/x", {"tags": ["a", "b"]})
    assert patch.apply(AnyParts()).x.tags == ["b", "a"]


def test_test_operation_does_not_change_models() -> None:
    class Sorting(BaseModel):
        tags: list[str] = []
        name: str = ""

        @model_serializer(mode="wrap")
        def _sort(self, handler: Any) -> Any:
            self.tags.sort()
            return handler(self)

    doc = Sorting(tags=["b", "a"])
    JsonPatch().test("/name", "").test("", {"tags": ["a", "b"], "name": ""}).apply(doc)
    JsonPatch().test("/0/name", "").test("/0", {"tags": ["a", "b"], "name": ""}).apply(
        [doc]
    )
    value = Sorting(tags=["b", "a"])
    with pytest.raises(JsonPatchTestFailedError):
        JsonPatch().test("", value).apply(Sorting())
    patch = JsonPatch().test("", {"tags": ["a", "b"], "name": ""})
    assert patch.apply(doc).tags == doc.tags == value.tags == ["b", "a"]


def test_test_operation_with_a_field_that_has_no_json_form() -> None:
    doc = Dumped()
    doc.__dict__["raw"] = object()
    JsonPatch().test("/size", "5Gi").apply(doc)
    for value in ("x", None):
        with pytest.raises(JsonPatchError) as exc_info:
            JsonPatch().test("/raw", value).apply(doc)
        assert not isinstance(exc_info.value, JsonPatchTestFailedError)

    class Root(RootModel[Any]):
        pass

    class Holder(BaseModel):
        root: Root = Field(default=Root(object()), exclude=True)

    with pytest.raises(JsonPatchError):
        JsonPatch().test("/root", None).apply(Holder())


def test_test_operation_with_keys_that_are_not_strings() -> None:
    class Keys(BaseModel):
        keys: dict[int, Container] = {}

    doc = Keys(keys={1: Container(name="a")})
    expected = {"1": {"name": "a", "image": "busybox"}}
    JsonPatch().test("/keys", expected).apply(doc)
    JsonPatch().test("", {"keys": expected}).apply(doc)
    JsonPatch().test("", {"1": expected["1"]}).apply({1: Container(name="a")})
    patch = JsonPatch().replace("/x/name", "b")
    patch.test("", {**expected, "x": {"name": "b", "image": "busybox"}})
    patch.apply({1: Container(name="a"), "x": Container(name="a")})
    # The value of the patch is the one that stays.
    numbers: Any = create_model("Numbers", numbers=(dict[int, str], {}))
    patch = JsonPatch().add("/numbers/1", "b").test("/numbers", {"1": "b"})
    result: Any = patch.apply(numbers(numbers={1: "a"}))
    assert result.numbers == {1: "b"}
    document = {1: 0, "1": 2, "x": Container(name="a")}
    patch = JsonPatch().replace("/x/name", "b")
    patch.test("", {"1": 2, "x": {"name": "b", "image": "busybox"}}).apply(document)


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

    class FrozenValues(BaseModel):
        model_config = ConfigDict(frozen=True, validate_assignment=True)

        values: dict[str, Base64Bytes] = {}

    for path in ("/values/v", "/values"):
        # Not because of the values.
        with pytest.raises(JsonPatchError, match="frozen"):
            JsonPatch().add(path, {}).apply(FrozenValues(values={"u": "YWRtaW4="}))
    # As a whole it can be replaced.
    assert JsonPatch().replace("", {"labels": {}}).apply(doc) == Frozen()
    result = JsonPatch().replace("/f", {"labels": {}}).apply({"f": doc})
    assert result == {"f": {"labels": {}}}


def test_value_of_a_frozen_field_can_be_copied() -> None:
    class Partly(BaseModel):
        value: bytes = Field(default=b"", frozen=True)
        other: bytes = b""

    assert JsonPatch().copy("/other", from_="/value").apply(
        Partly(value=b"admin")
    ) == Partly(value=b"admin", other=b"admin")


def test_json_objects_use_the_validation_alias() -> None:
    class Alias(BaseModel):
        name: Optional[str] = Field(default=None, serialization_alias="nodeName")

    class Outer(BaseModel):
        a: Alias = Alias()

    assert JsonPatch().replace("/a/nodeName", "x").apply(Outer()).a.name == "x"
    assert JsonPatch().replace("/a", {"nodeName": "x"}).apply(Outer()).a.name is None
    assert JsonPatch().replace("/a", {"name": "x"}).apply(Outer()).a.name == "x"
