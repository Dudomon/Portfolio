"""Provider for OpenAI-compatible `/chat/completions` endpoints with JSON-schema output.

It speaks the HTTP API directly through httpx instead of a vendor SDK, which keeps the
dependency surface small and works with OpenAI and other servers exposing the same API.
It is exercised in tests against a mocked transport only, not against a live endpoint.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from ap_agent.llm.base import Generation, LLMError, LLMRequest


class OpenAICompatibleLLM:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._model = model
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_seconds,
            transport=transport,
        )

    @property
    def model(self) -> str:
        return self._model

    def close(self) -> None:
        self._client.close()

    def generate[T: BaseModel](self, request: LLMRequest, schema: type[T]) -> Generation[T]:
        body: dict[str, Any] = {
            "model": self._model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
            },
        }
        try:
            response = self._client.post("/chat/completions", json=body)
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            output = schema.model_validate(json.loads(content))
        except (httpx.HTTPError, KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise LLMError(f"{request.task}: provider call failed: {exc}") from exc
        except ValidationError as exc:
            raise LLMError(f"{request.task}: output does not match schema: {exc}") from exc
        usage = data.get("usage") or {}
        return Generation(
            output=output,
            model=str(data.get("model", self._model)),
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
        )
