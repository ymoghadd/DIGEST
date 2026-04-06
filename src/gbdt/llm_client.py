from __future__ import annotations

import os
from dataclasses import dataclass, field

from huggingface_hub import InferenceClient


@dataclass(slots=True)
class FrozenHuggingFaceRecommendationClient:
    """
    Deterministic hosted Hugging Face client for recommendation narration.

    Default model choice is a strong instruction-tuned open model that is broadly
    reliable for structured recommendation explanation and available through
    Hugging Face hosted inference.
    """

    model: str = "Qwen/Qwen3-8B"
    max_tokens: int = 300
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 0
    system_prompt: str = (
        "You are a clinical nutrition recommendation assistant. "
        "Summarize dietary risk clearly, conservatively, and without inventing facts."
    )
    _client: InferenceClient | None = field(default=None, init=False, repr=False)

    def available(self) -> bool:
        return bool(os.getenv("HF_TOKEN"))

    def _get_client(self) -> InferenceClient:
        if self._client is None:
            self._client = InferenceClient(api_key=os.getenv("HF_TOKEN"))
        return self._client

    def generate(self, user_prompt: str) -> str:
        if not self.available():
            raise RuntimeError("HF_TOKEN is not set")
        completion = self._get_client().chat_completion(
            model=self.model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            seed=self.seed,
        )
        if not completion.choices:
            return ""
        return completion.choices[0].message.content or ""
