"""Optional frozen Hugging Face chat clients for synthetic recommendation tests."""
from __future__ import annotations

import json
from pathlib import Path


class FrozenLocalHFRecommendationClient:
    """Load a local Qwen/Mistral checkpoint once and generate deterministic JSON.

    Transformers and torch are optional dependencies. We never call ``train`` or
    enable gradients; failures are reported as unavailable by the benchmark.
    """

    def __init__(self, model_path: str, *, max_new_tokens: int = 128, gptq_backend: str = "triton"):
        self.gptq_backend = gptq_backend
        self.model_path = str(Path(model_path).expanduser())
        self.max_new_tokens = max_new_tokens
        self._tokenizer = None
        self._model = None
        self._error: str | None = None

    def available(self) -> bool:
        if self._model is not None:
            return True
        if self._error is not None:
            return False
        try:
            config_path = Path(self.model_path) / "config.json"
            config = json.loads(config_path.read_text()) if config_path.exists() else {}
            if config.get("quantization_config", {}).get("quant_method") == "gptq":
                try:
                    import gptqmodel  # Required backend; Optimum alone is insufficient.
                except ImportError as exc:
                    raise RuntimeError("GPTQ backend unavailable. Install the project llm-gptq extra. "
                                       f"Backend import failed: {exc}") from exc
            from transformers import AutoModelForCausalLM, AutoTokenizer, GPTQConfig
            import torch
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_path, local_files_only=True, fix_mistral_regex=True,
            )
            load_options = {}
            quantization = config.get("quantization_config", {})
            if quantization.get("quant_method") == "gptq":
                # Triton runs on CUDA without a system nvcc/CUDA_HOME install.
                load_options["quantization_config"] = GPTQConfig(
                    bits=quantization["bits"], group_size=quantization.get("group_size", 128),
                    desc_act=quantization.get("desc_act", False),
                    sym=quantization.get("sym", True), backend=self.gptq_backend)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_path, local_files_only=True, device_map="auto",
                torch_dtype="auto", low_cpu_mem_usage=True, **load_options,
            )
            self._model.eval()
            for parameter in self._model.parameters():
                parameter.requires_grad_(False)
            return True
        except Exception as exc:  # optional runtime dependency or insufficient memory
            self._model = None
            self._error = f"{type(exc).__name__}: {exc}"
            return False

    @property
    def error(self) -> str | None:
        return self._error

    def generate(self, user_prompt: str) -> str:
        if not self.available():
            raise RuntimeError(self._error or "local model unavailable")
        import torch
        messages = [
            {"role": "system", "content": "Choose only one candidate food using the supplied predicted patient state. GI means gastrointestinal symptoms. MH means mental-health/neurobehavioral symptoms, including fatigue. Risks are predicted symptom severity on a 0-1 scale. Refer to the supplied GI and MH risks in a short rationale; use only supplied facts. Return JSON with chosen_food_id and rationale."},
            {"role": "user", "content": user_prompt},
        ]
        if hasattr(self._tokenizer, "apply_chat_template"):
            text = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            text = json.dumps(messages)
        inputs = self._tokenizer(text, return_tensors="pt")
        device = next(self._model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            output = self._model.generate(**inputs, do_sample=False, max_new_tokens=self.max_new_tokens,
                                          pad_token_id=self._tokenizer.eos_token_id)
        generated = output[0, inputs["input_ids"].shape[-1]:]
        return self._tokenizer.decode(generated, skip_special_tokens=True).strip()

    def choose_food(self, user_prompt: str, candidate_ids: list[str]) -> tuple[str | None, str]:
        for attempt in range(2):
            raw = self.generate(user_prompt if attempt == 0 else user_prompt +
                                "\nReturn one JSON object only, no markdown; choose a listed food ID.")
            try:
                # Accept JSON inside markdown fences, but never invent a choice.
                start = raw.index("{")
                payload, _ = json.JSONDecoder().raw_decode(raw[start:])
                choice = str(payload.get("chosen_food_id") or "").strip()
                if choice in candidate_ids:
                    return choice, str(payload.get("rationale") or raw)
            except (ValueError, AttributeError):
                pass
        raise ValueError(f"LLM did not return a valid candidate food after two attempts: {raw[:300]}")
