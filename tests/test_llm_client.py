import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from digest.llm_client import LocalOpenAICompatibleRecommendationClient


class _FakeResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class LLMClientTest(unittest.TestCase):
    def test_available_probes_local_models_endpoint(self) -> None:
        client = LocalOpenAICompatibleRecommendationClient(base_url="http://127.0.0.1:11434/v1")

        with patch("digest.llm_client.urlopen", return_value=_FakeResponse({"models": []})) as mocked:
            self.assertTrue(client.available())

        requested = mocked.call_args.args[0]
        self.assertEqual(requested.full_url, "http://127.0.0.1:11434/api/tags")

    def test_generate_reads_openai_compatible_completion(self) -> None:
        client = LocalOpenAICompatibleRecommendationClient(base_url="http://127.0.0.1:11434/v1")

        with patch(
            "digest.llm_client.urlopen",
            side_effect=[
                _FakeResponse({"models": [{"name": "qwen3:8b"}]}),
                _FakeResponse({"message": {"content": "hello"}}),
            ],
        ):
            self.assertEqual(client.generate("test prompt"), "hello")

    def test_choose_food_parses_json_selection(self) -> None:
        client = LocalOpenAICompatibleRecommendationClient(base_url="http://127.0.0.1:11434/v1")

        with patch(
            "digest.llm_client.urlopen",
            side_effect=[
                _FakeResponse({"models": [{"name": "qwen3:8b"}]}),
                _FakeResponse(
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "chosen_food_id": "food-2",
                                    "rationale": "lower predicted joint risk",
                                }
                            )
                        }
                    }
                ),
            ],
        ):
            choice, rationale = client.choose_food("prompt", ["food-1", "food-2"])

        self.assertEqual(choice, "food-2")
        self.assertEqual(rationale, "lower predicted joint risk")


if __name__ == "__main__":
    unittest.main()
