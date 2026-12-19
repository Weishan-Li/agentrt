"""Model adapter: any OpenAI-compatible endpoint (DeepSeek, Qwen, vLLM, ...).

M0 only builds a single chat model from environment variables. Fallback models,
retries and circuit breaking arrive in M3.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel


@dataclass(frozen=True)
class ModelConfig:
    model: str
    base_url: str | None
    api_key: str
    temperature: float = 0.0
    timeout: float = 120.0

    @classmethod
    def from_env(cls) -> "ModelConfig":
        api_key = os.environ.get("AGENTRT_API_KEY", "")
        if not api_key:
            raise RuntimeError(
                "AGENTRT_API_KEY is not set. Copy .env.example to .env and fill it in, "
                "or set the variable in your shell."
            )
        return cls(
            model=os.environ.get("AGENTRT_MODEL", "deepseek-flash"),
            base_url=os.environ.get("AGENTRT_BASE_URL") or None,
            api_key=api_key,
            temperature=float(os.environ.get("AGENTRT_TEMPERATURE", "0")),
        )


def build_chat_model(config: ModelConfig) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=config.model,
        base_url=config.base_url,
        api_key=config.api_key,
        temperature=config.temperature,
        timeout=config.timeout,
        max_retries=0,  # retries are the runtime's job (M3), not the client's
    )
