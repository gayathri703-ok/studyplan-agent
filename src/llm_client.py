"""Adapter for OpenAI-compatible chat APIs (OpenAI, Groq, OpenRouter, DeepSeek, Together, Mistral, Ollama...)."""
from __future__ import annotations

import json
import os

from .agent import LLMResponse, ToolCall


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
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=[{"type": "function", "function": t} for t in tools],
            tool_choice="auto",
            temperature=self.temperature,
        )
        msg = resp.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            raw = tc.function.arguments
            try:
                args = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                args = raw  # the agent reports this to the model as invalid input
            calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))
        return LLMResponse(text=msg.content, tool_calls=calls)