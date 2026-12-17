"""Minimal client for any OpenAI-compatible chat completions endpoint (stdlib only)."""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass


@dataclass
class LLMClient:
    base_url: str
    model: str
    api_key: str = ""
    timeout: float = 120.0

    @classmethod
    def from_env(cls) -> LLMClient:
        base_url = os.environ.get("RETRACE_LLM_BASE_URL", "").rstrip("/")
        model = os.environ.get("RETRACE_LLM_MODEL", "")
        if not base_url or not model:
            raise RuntimeError(
                "Optional LLM is not configured: set RETRACE_LLM_BASE_URL and RETRACE_LLM_MODEL."
            )
        return cls(base_url, model, os.environ.get("RETRACE_LLM_API_KEY", ""))

    def chat(self, system: str, user: str, max_tokens: int = 300) -> str:
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", json.dumps(body).encode(), headers, method="POST"
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read())
        return (data["choices"][0]["message"]["content"] or "").strip()


def llm_available() -> bool:
    return bool(os.environ.get("RETRACE_LLM_BASE_URL") and os.environ.get("RETRACE_LLM_MODEL"))


def embeddings_available() -> bool:
    return bool(os.environ.get("RETRACE_EMBED_BASE_URL") and os.environ.get("RETRACE_EMBED_MODEL"))
