"""Model adapter: any OpenAI-compatible endpoint (DeepSeek, Qwen, vLLM, ...).

M0 only builds a single chat model from environment variables. Fallback models,
retries and circuit breaking arrive in M3.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage

THINKING_MODES = ("enabled", "disabled")


@dataclass(frozen=True)
class ModelConfig:
    model: str
    base_url: str | None
    api_key: str
    temperature: float = 0.0  # DeepSeek ignores it while thinking is on
    thinking: str | None = None  # "enabled", "disabled" or None for the provider's default
    timeout: float = 120.0

    @classmethod
    def from_env(cls) -> "ModelConfig":
        api_key = os.environ.get("AGENTRT_API_KEY", "")
        if not api_key:
            raise RuntimeError(
                "AGENTRT_API_KEY is not set. Copy .env.example to .env and fill it in, "
                "or set the variable in your shell."
            )
        thinking = os.environ.get("AGENTRT_THINKING") or None
        if thinking not in (None, *THINKING_MODES):
            raise RuntimeError(f"AGENTRT_THINKING must be one of {', '.join(THINKING_MODES)}, not {thinking!r}")
        return cls(
            model=os.environ.get("AGENTRT_MODEL", "deepseek-flash"),
            base_url=os.environ.get("AGENTRT_BASE_URL") or None,
            api_key=api_key,
            temperature=float(os.environ.get("AGENTRT_TEMPERATURE", "0")),
            thinking=thinking,
        )


def build_chat_model(config: ModelConfig) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    class CompatibleChatModel(ChatOpenAI):
        """ChatOpenAI that keeps `reasoning_content` and sends it back.

        DeepSeek requires the reasoning of earlier turns when tools are used.
        ChatOpenAI drops it, which only works while DeepSeek's servers still
        remember the tool call ids; after that the API answers with a 400.
        """

        def _create_chat_result(self, response, generation_info=None):
            result = super()._create_chat_result(response, generation_info)
            data = response if isinstance(response, dict) else response.model_dump(warnings=False)
            for generation, choice in zip(result.generations, data["choices"]):
                reasoning = choice["message"].get("reasoning_content")
                if reasoning is not None:
                    generation.message.additional_kwargs["reasoning_content"] = reasoning
            return result

        def _get_request_payload(self, input_, *, stop=None, **kwargs):
            payload = super()._get_request_payload(input_, stop=stop, **kwargs)
            messages = self._convert_input(input_).to_messages()
            for message, sent in zip(messages, payload["messages"], strict=True):
                if isinstance(message, AIMessage) and "reasoning_content" in message.additional_kwargs:
                    sent["reasoning_content"] = message.additional_kwargs["reasoning_content"]
            return payload

    return CompatibleChatModel(
        model=config.model,
        base_url=config.base_url,
        api_key=config.api_key,
        temperature=config.temperature,
        timeout=config.timeout,
        max_retries=0,  # retries are the runtime's job (M3), not the client's
        use_responses_api=False,
        # Only sent when set: other providers may reject the unknown field.
        extra_body={"thinking": {"type": config.thinking}} if config.thinking else None,
    )
