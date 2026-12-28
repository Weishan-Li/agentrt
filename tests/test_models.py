from __future__ import annotations

import json

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agentrt.models import ModelConfig, build_chat_model

TOOL_CALL = {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}


async def ask(messages, reply: dict, **settings) -> tuple[AIMessage, dict]:
    """Call the model against a fake server; returns the reply and the request body that was sent."""
    sent: list[dict] = []

    def server(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        choice = {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "", **reply}}
        return httpx.Response(200, json={"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": [choice]})

    model = build_chat_model(ModelConfig(model="m", base_url="http://fake/v1", api_key="k", **settings))
    async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as client:
        model.root_async_client._client = client
        answer = await model.ainvoke(messages)
    return answer, sent[0]


async def test_reasoning_is_kept_and_sent_back():
    question = HumanMessage("read it")
    answer, _ = await ask([question], {"reasoning_content": "I should read it.", "tool_calls": [TOOL_CALL]})
    assert answer.additional_kwargs["reasoning_content"] == "I should read it."

    _, body = await ask([question, answer, ToolMessage("text", tool_call_id="c1")], {"content": "done"})
    assert [m.get("reasoning_content") for m in body["messages"]] == [None, "I should read it.", None]


async def test_no_reasoning_field_when_the_provider_sends_none():
    answer, _ = await ask([HumanMessage("hi")], {"content": "hello"})
    _, body = await ask([HumanMessage("hi"), answer], {"content": "ok"})
    assert all("reasoning_content" not in m for m in body["messages"])


@pytest.mark.parametrize("mode", ["enabled", "disabled"])
async def test_thinking_setting_is_sent(mode):
    _, body = await ask([HumanMessage("hi")], {"content": "ok"}, thinking=mode)
    assert body["thinking"] == {"type": mode}


async def test_thinking_is_left_out_by_default():
    _, body = await ask([HumanMessage("hi")], {"content": "ok"})
    assert "thinking" not in body


def test_thinking_from_env(monkeypatch):
    monkeypatch.setenv("AGENTRT_API_KEY", "k")
    monkeypatch.setenv("AGENTRT_THINKING", "")
    assert ModelConfig.from_env().thinking is None
    monkeypatch.setenv("AGENTRT_THINKING", "disabled")
    assert ModelConfig.from_env().thinking == "disabled"
    monkeypatch.setenv("AGENTRT_THINKING", "off")
    with pytest.raises(RuntimeError, match="AGENTRT_THINKING"):
        ModelConfig.from_env()
