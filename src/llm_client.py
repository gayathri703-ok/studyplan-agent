"""Adapter for OpenAI-compatible chat APIs (OpenAI, Groq, OpenRouter, DeepSeek, Together, Mistral, Ollama...)."""
from __future__ import annotations

import json
import os

from .agent import LLMResponse, ToolCall


def _extra_content(tool_call) -> dict | None:
    """Gemini 3 puts a thought signature in tool_call.extra_content. It must be sent back unchanged."""
    extra = getattr(tool_call, "extra_content", None)
    if extra is None and getattr(tool_call, "model_extra", None):
        extra = tool_call.model_extra.get("extra_content")
    if extra is not None and hasattr(extra, "model_dump"):
        extra = extra.model_dump()
    return extra if isinstance(extra, dict) and extra else None


class OpenAICompatibleClient:
    def __init__(self, client, model: str, temperature: float = 0.0):
        self.client = client
        self.model = model
        self.temperature = temperature

    @classmethod
    def from_env(cls) -> "OpenAICompatibleClient":
        from dotenv import load_dotenv
        from openai import OpenAI

        load_dotenv()
        key, model = os.getenv("LLM_API_KEY"), os.getenv("LLM_MODEL")
        if not key or not model:
            raise RuntimeError("Set LLM_API_KEY and LLM_MODEL in your .env file (see .env.example).")
        return cls(OpenAI(api_key=key, base_url=os.getenv("LLM_BASE_URL") or None), model)

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=[{"type": "function", "function": t} for t in tools],
                tool_choice="auto",
                temperature=self.temperature,
            )
        except Exception as e:
            # Some providers return an error body the SDK does not print. Show it.
            body = getattr(getattr(e, "response", None), "text", None)
            if body:
                raise RuntimeError(f"{type(e).__name__}: {body[:1000]}") from e
            raise
        msg = resp.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            raw = tc.function.arguments
            try:
                args = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                args = raw  # the agent reports this to the model as invalid input
            calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args, extra=_extra_content(tc)))
        return LLMResponse(text=msg.content, tool_calls=calls)