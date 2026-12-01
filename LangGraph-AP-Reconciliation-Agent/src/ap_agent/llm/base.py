"""The provider interface every model implementation satisfies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import BaseModel


class LLMError(RuntimeError):
    """The model call failed or returned output that does not fit the schema."""


@dataclass(frozen=True)
class LLMRequest:
    """One structured-output call.

    `system` and `user` are what a real model sees. `payload` carries the same facts as
    structured data, so a deterministic fake can answer without parsing prose.
    """

    task: str
    system: str
    user: str
    payload: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Generation[T: BaseModel]:
    output: T
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class LLMProvider(Protocol):
    @property
    def model(self) -> str: ...

    def generate[T: BaseModel](self, request: LLMRequest, schema: type[T]) -> Generation[T]:
        """Return output validated against `schema`, or raise `LLMError`."""
        ...
