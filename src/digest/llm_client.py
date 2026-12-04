from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any
from urllib.request import Request, urlopen


def _strip_trailing_slash(value: str) -> str:
    return value[:-1] if value.endswith("/") else value


def _looks_like_ollama_base_url(value: str) -> bool:
    lowered = value.casefold()
    return "11434" in lowered or lowered.endswith("/api") or lowered.endswith("/v1")


@dataclass(slots=True)
class LocalOpenAICompatibleRecommendationClient:
    """
    Deterministic local HTTP client for recommendation selection and narration.

    Defaults target a local Ollama OpenAI-compatible endpoint running on
    http://127.0.0.1:11434/v1 with qwen3:8b.
    """

    model: str = "qwen3:8b"
    base_url: str = field(
        default_factory=lambda: _strip_trailing_slash(
            os.getenv("DIGEST_LLM_BASE_URL")
            or os.getenv("OLLAMA_BASE_URL")
            or "http://127.0.0.1:11434/v1"
        )
    )
    api_key: str | None = field(
        default_factory=lambda: (
            os.getenv("DIGEST_LLM_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("OLLAMA_API_KEY")
            or None
        )
    )
    max_tokens: int = 300
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 0
    timeout_seconds: float = 10.0
    system_prompt: str = (
        "You are a clinical nutrition recommendation assistant. "
        "Summarize dietary risk clearly, conservatively, and without inventing facts."
    )
    _availability_cache: bool | None = field(default=None, init=False, repr=False)

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _models_url(self) -> str:
        if self._use_ollama_native_api():
            root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
            return f"{root}/api/tags"
        return f"{self.base_url}/models"

    def _chat_completions_url(self) -> str:
        if self._use_ollama_native_api():
            root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
            return f"{root}/api/chat"
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def _use_ollama_native_api(self) -> bool:
        return _looks_like_ollama_base_url(self.base_url)

    def _request_json(self, url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = Request(
            url,
            data=data,
            headers=self._headers(),
            method="POST" if payload is not None else "GET",
        )
        with urlopen(request, timeout=self.timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))

    def available(self) -> bool:
        if self._availability_cache is not None:
            return self._availability_cache
        try:
            payload = self._request_json(self._models_url())
            if self._use_ollama_native_api():
                self._availability_cache = isinstance(payload.get("models"), list)
            else:
                self._availability_cache = True
        except Exception:
            self._availability_cache = False
        return self._availability_cache

    def generate(self, user_prompt: str) -> str:
        if not self.available():
            raise RuntimeError(
                f"Local LLM endpoint is unavailable at {self.base_url}. "
                "Start Ollama or set DIGEST_LLM_BASE_URL to a reachable OpenAI-compatible endpoint."
            )
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if self._use_ollama_native_api():
            payload = {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "think": False,
                "options": {
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "seed": self.seed,
                    "num_predict": self.max_tokens,
                },
            }
        else:
            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "max_tokens": self.max_tokens,
                "seed": self.seed,
            }
        completion = self._request_json(self._chat_completions_url(), payload)
        if self._use_ollama_native_api():
            message = completion.get("message") or {}
            return str(message.get("content") or "")
        choices = completion.get("choices") or []
        if not choices:
            return ""
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                str(item.get("text") or "")
                for item in content
                if isinstance(item, dict)
            )
        return ""

    def choose_food(self, user_prompt: str, candidate_ids: list[str]) -> tuple[str | None, str]:
        raw = self.generate(user_prompt).strip()
        if not raw:
            return None, ""
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return None, raw
        chosen_food_id = str(payload.get("chosen_food_id") or "").strip()
        rationale = str(payload.get("rationale") or "").strip()
        if chosen_food_id not in candidate_ids:
            return None, raw
        return chosen_food_id, rationale or raw


FrozenHuggingFaceRecommendationClient = LocalOpenAICompatibleRecommendationClient
