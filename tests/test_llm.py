from __future__ import annotations

import unittest
from unittest.mock import patch

from mico.config import Profile
from mico.llm import chat


class _Response:
    status_code = 200

    def __init__(self, payload: dict) -> None:
        self._payload = payload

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


if __name__ == "__main__":
    unittest.main()
