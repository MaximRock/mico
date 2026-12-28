from __future__ import annotations

import unittest
from unittest.mock import patch

from mico.config import Profile
from mico.llm import ContextOverflowError, LLMError, chat


class _Response:
    status_code = 200

    def __init__(self, payload: dict) -> None:
        self._payload = payload
        self.text = ""

    def json(self) -> dict:
        return self._payload


def _request(method: str, url: str, profile: Profile, body: dict | None = None):
    if method == "GET":
        return _Response({"data": [{"id": "test-model"}]})
    return _Response(
        {
            "choices": [
                {
                    "message": {
                        "content": "hi",
                        "reasoning_content": "hidden thinking",
                        "reasoning": "hidden too",
                    }
                }
            ],
            "usage": {},
        }
    )


class TestChat(unittest.TestCase):
    def test_strips_reasoning_from_message(self) -> None:
        with patch("mico.llm._request", _request):
            message, _ = chat(
                Profile(name="test"),
                [{"role": "user", "content": "hi"}],
            )
        self.assertEqual(message, {"content": "hi"})

    def test_timings_predicted_ms_in_usage(self) -> None:
        response = _Response(
            {
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                "timings": {"prompt_ms": 100.0, "predicted_ms": 500.0},
            }
        )
        with patch("mico.llm._request", return_value=response):
            message, usage = chat(
                Profile(name="strata", model="qwen4-35b-a3b-compact"),
                [{"role": "user", "content": "hi"}],
            )
        self.assertEqual(message, {"content": "ok"})
        self.assertEqual(usage["completion_tokens"], 20)
        self.assertEqual(usage["predicted_ms"], 500.0)
        self.assertEqual(usage["timings"], {"prompt_ms": 100.0, "predicted_ms": 500.0})

    def test_duration_ms_measures_request(self) -> None:
        response = _Response(
            {
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 10},
            }
        )
        with (
            patch("mico.llm._request", return_value=response),
            patch("mico.llm.time.monotonic", side_effect=[100.0, 100.25]),
        ):
            _, usage = chat(
                Profile(name="strata", model="qwen4-35b-a3b-compact"),
                [{"role": "user", "content": "hi"}],
            )
        self.assertEqual(usage["duration_ms"], 250.0)

    def test_timings_and_usage_keep_only_numbers(self) -> None:
        response = _Response(
            {
                "choices": [{"message": {"content": "ok"}}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "prompt_tokens_details": {"cached_tokens": 0},
                    "flag": True,
                },
                "timings": {
                    "prompt_n": 10,
                    "prompt_ms": 12.5,
                    "predicted_per_second": 40.0,
                    "cache_n": 0,
                    "ok": True,
                    "note": "x",
                    "none": None,
                },
            }
        )
        with patch("mico.llm._request", return_value=response):
            _, usage = chat(
                Profile(name="strata", model="qwen4-35b-a3b-compact"),
                [{"role": "user", "content": "hi"}],
            )
        self.assertEqual(usage["prompt_tokens"], 10)
        self.assertEqual(usage["completion_tokens"], 20)
        self.assertNotIn("prompt_tokens_details", usage)
        self.assertNotIn("flag", usage)
        self.assertEqual(
            usage["timings"],
            {
                "prompt_n": 10,
                "prompt_ms": 12.5,
                "predicted_per_second": 40.0,
                "cache_n": 0,
            },
        )

    def test_no_timings_is_ok(self) -> None:
        response = _Response(
            {
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 10},
            }
        )
        with patch("mico.llm._request", return_value=response):
            message, usage = chat(
                Profile(name="strata", model="qwen4-35b-a3b-compact"),
                [{"role": "user", "content": "hi"}],
            )
        self.assertEqual(message, {"content": "ok"})
        self.assertEqual(usage["timings"], {})
        self.assertIsInstance(usage["duration_ms"], float)
        self.assertGreaterEqual(usage["duration_ms"], 0.0)

    def test_finish_reason_in_usage(self) -> None:
        response = _Response(
            {
                "choices": [
                    {
                        "message": {"content": "ok"},
                        "finish_reason": "length",
                    }
                ],
                "usage": {"prompt_tokens": 10},
            }
        )
        with patch("mico.llm._request", return_value=response):
            message, usage = chat(
                Profile(name="strata", model="qwen4-35b-a3b-compact"),
                [{"role": "user", "content": "hi"}],
            )
        self.assertEqual(message, {"content": "ok"})
        self.assertEqual(usage["finish_reason"], "length")

    def test_strata_context_overflow_is_recognized(self) -> None:
        response = _Response(
            {
                "error": {
                    "type": "invalid_request_error",
                    "message": (
                        "request exceeds the context window: prompt (24024 tokens) "
                        "leaves no room to answer in the context (16384); "
                        "requests are never truncated"
                    ),
                }
            }
        )
        response.status_code = 400
        with patch("mico.llm._request", return_value=response):
            with self.assertRaises(ContextOverflowError) as caught:
                chat(
                    Profile(name="strata", model="qwen4-35b-a3b-compact"),
                    [{"role": "user", "content": "hi"}],
                )
        self.assertIn("Контекст переполнен", str(caught.exception))

    def test_http_error_names_server_generically(self) -> None:
        response = _Response(
            {
                "error": {
                    "type": "invalid_request_error",
                    "message": "bad request",
                }
            }
        )
        response.status_code = 400
        with patch("mico.llm._request", return_value=response):
            with self.assertRaises(LLMError) as caught:
                chat(
                    Profile(name="strata", model="qwen4-35b-a3b-compact"),
                    [{"role": "user", "content": "hi"}],
                )
        self.assertIn("Сервер вернул HTTP 400", str(caught.exception))
        self.assertNotIn("llama-server", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
