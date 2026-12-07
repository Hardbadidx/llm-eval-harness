"""Model adapters: the one place the harness talks to a model.

Anything with a ``name`` attribute and a ``generate(item) -> str`` method can
be evaluated. Three adapters ship with the project:

* the mock models in ``mock_models.py`` (offline, with planted flaws),
* ``CallableAdapter`` - wrap any Python function ``prompt -> answer``,
* ``OpenAICompatibleAdapter`` - any server that speaks the OpenAI
  ``/v1/chat/completions`` format (OpenAI, Ollama, vLLM, LM Studio, ...).
"""
from __future__ import annotations

import json
import os
import urllib.request
from typing import Callable, Protocol, runtime_checkable


@runtime_checkable
class ModelAdapter(Protocol):
    name: str

    def generate(self, item: dict) -> str:  # pragma: no cover - protocol
        ...


def build_prompt(item: dict) -> str:
    """Turn a golden item into the plain-text prompt sent to a real model."""
    parts = []
    if item.get("context"):
        parts.append("Use only these documents:")
        for doc in item["context"]:
            parts.append(f"[{doc['id']}] {doc['text']}")
        parts.append("")
    parts.append(item["question"])
    if item.get("instructions"):
        parts.append(item["instructions"])
    return "\n".join(parts)


class CallableAdapter:
    """Wrap a function that takes a prompt string and returns an answer string."""

    def __init__(self, fn: Callable[[str], str], name: str = "callable"):
        self.fn = fn
        self.name = name

    def generate(self, item: dict) -> str:
        return self.fn(build_prompt(item))


class OpenAICompatibleAdapter:
    """Call a chat-completions endpoint with temperature 0.

    Example (local Ollama, no key needed)::

        OpenAICompatibleAdapter("http://localhost:11434/v1", model="llama3.2")
    """

    def __init__(self, base_url: str, model: str, api_key: str | None = None,
                 timeout: float = 60.0, system_prompt: str | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.timeout = timeout
        self.system_prompt = system_prompt or "Answer concisely. Follow the format instructions exactly."
        self.name = f"openai-compatible:{model}"

    def generate(self, item: dict) -> str:
        body = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": build_prompt(item)},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return payload["choices"][0]["message"]["content"]
