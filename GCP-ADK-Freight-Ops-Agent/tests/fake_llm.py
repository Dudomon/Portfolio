"""A scripted stand-in for Gemini, so the real ADK runner can be tested offline.

Each request is answered by a handler chosen from the system instruction: the
extractor gets a fixed LoadTender JSON, the coordinator follows a list of steps.
A step is either a function call (name, args) or a final text.
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Callable
from typing import Any

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types


def call(name: str, **args: Any) -> types.Content:
    return types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(name=name, args=args))])


def text(value: str) -> types.Content:
    return types.Content(role="model", parts=[types.Part(text=value)])


class ScriptedLlm(BaseLlm):
    """Coordinator steps are consumed in order; the extractor always returns `extraction`."""

    model: str = "scripted"
    steps: list[Any] = []
    extraction: dict = {}
    seen_requests: list[LlmRequest] = []

    @classmethod
    def supported_models(cls) -> list[str]:
        return ["scripted"]

    def _system_text(self, req: LlmRequest) -> str:
        si = req.config.system_instruction if req.config else None
        if isinstance(si, str):
            return si
        if isinstance(si, types.Content):
            return " ".join(p.text or "" for p in si.parts or [])
        return str(si or "")

    async def generate_content_async(self, llm_request: LlmRequest, stream: bool = False) -> AsyncGenerator[LlmResponse, None]:
        self.seen_requests.append(llm_request)
        if "return the LoadTender record" in self._system_text(llm_request):
            yield LlmResponse(content=text(json.dumps(self.extraction)))
            return
        if not self.steps:
            yield LlmResponse(content=text("(script exhausted)"))
            return
        step = self.steps.pop(0)
        content = step(llm_request) if isinstance(step, Callable) else step
        yield LlmResponse(content=content)
