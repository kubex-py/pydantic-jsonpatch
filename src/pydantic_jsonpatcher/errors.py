"""Errors raised by `JsonPatch.apply`."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .models import JsonPatchOperation


class JsonPatchError(Exception):
    """An operation of the patch could not be applied.

    Attributes:
        index: The position of the operation in the patch.
        operation: The operation that failed.
    """

    def __init__(self, message: str, index: int, operation: JsonPatchOperation) -> None:
        super().__init__(message, index, operation)
        self.message = message
        self.index = index
        self.operation = operation

    def __str__(self) -> str:
        op = self.operation
        return (
            f"operation {self.index} ({op.op.value} {str(op.path)!r}): {self.message}"
        )


class JsonPatchTestFailedError(JsonPatchError):
    """A `test` operation found a different value."""
