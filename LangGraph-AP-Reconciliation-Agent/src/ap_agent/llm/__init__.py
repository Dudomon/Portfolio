"""Model access behind a small provider interface."""

from __future__ import annotations

from ap_agent.llm.base import Generation, LLMError, LLMProvider, LLMRequest
from ap_agent.llm.fake import FakeLLM
from ap_agent.llm.openai_compat import OpenAICompatibleLLM
from ap_agent.settings import Settings

__all__ = [
    "FakeLLM",
    "Generation",
    "LLMError",
    "LLMProvider",
    "LLMRequest",
    "OpenAICompatibleLLM",
    "build_llm",
]


def build_llm(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "fake":
        return FakeLLM()
    if settings.llm_api_key is None:
        raise ValueError("LLM_PROVIDER=openai requires LLM_API_KEY")
    return OpenAICompatibleLLM(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key.get_secret_value(),
        model=settings.llm_model,
        timeout_seconds=settings.llm_timeout_seconds,
    )
