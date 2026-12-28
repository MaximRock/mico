from __future__ import annotations

import math
import time
from typing import Any

import requests

from .config import Profile

_MODEL_CACHE: dict[tuple[str, str], str] = {}


class LLMError(Exception):
    pass


class ContextOverflowError(LLMError):
    pass


def _urls(profile: Profile) -> tuple[str, str]:
    base = profile.base_url.rstrip("/")
    if base.endswith("/v1"):
        return base, base[:-3]
    return f"{base}/v1", base


def _timeout(profile: Profile) -> tuple[float, float]:
    return (profile.timeout_connect, profile.timeout_read)


def _request(
    method: str,
    url: str,
    profile: Profile,
    body: dict | None = None,
) -> requests.Response:
    try:
        return requests.request(
            method,
            url,
            json=body,
            timeout=_timeout(profile),
        )
    except requests.exceptions.ConnectionError as error:
        raise LLMError(
            f"Сервер не отвечает: {profile.base_url}\n"
            "Запусти llama-server или Strata и повтори."
        ) from error
    except requests.exceptions.Timeout as error:
        raise LLMError(
            f"Модель не ответила за {profile.timeout_read:.0f} секунд."
        ) from error
    except requests.exceptions.RequestException as error:
        raise LLMError(f"Ошибка запроса к серверу: {error}") from error


def _is_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


def _numeric_fields(data: Any) -> dict[str, int | float]:
    if not isinstance(data, dict):
        return {}
    return {
        str(key): value
        for key, value in data.items()
        if _is_number(value)
    }


def _decode(response: requests.Response) -> Any:
    try:
        return response.json()
    except ValueError as error:
        text = response.text.strip()[:300]
        raise LLMError(
            f"Сервер вернул не JSON (HTTP {response.status_code}): {text}"
        ) from error


def _raise_http_error(response: requests.Response) -> None:
    data: Any = None
    try:
        data = response.json()
    except ValueError:
        pass
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict):
            kind = str(error.get("type") or "")
            message = str(error.get("message") or error)
            if (
                kind == "exceed_context_size_error"
                or "exceed_context_size" in kind
                or "exceeds the available context size" in message
                or "exceeds the context window" in message
                or "leaves no room to answer in the context" in message
            ):
                n_prompt = error.get("n_prompt_tokens")
                n_ctx = error.get("n_ctx")
                detail = ""
                if n_prompt is not None and n_ctx is not None:
                    detail = f" Запрос: {n_prompt}, доступно: {n_ctx}."
                raise ContextOverflowError(f"Контекст переполнен.{detail}")
            raise LLMError(
                f"Сервер вернул HTTP {response.status_code}: {message}"
            )
        if isinstance(error, str):
            raise LLMError(
                f"Сервер вернул HTTP {response.status_code}: {error}"
            )
    text = response.text.strip()[:500] or "(пустой ответ)"
    raise LLMError(f"Сервер вернул HTTP {response.status_code}: {text}")


def models(profile: Profile) -> list[str]:
    api, _ = _urls(profile)
    response = _request("GET", f"{api}/models", profile)
    if response.status_code != 200:
        _raise_http_error(response)
    data = _decode(response)
    items = data.get("data") if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise LLMError("Сервер вернул неожиданный список моделей.")
    result = [
        str(item["id"])
        for item in items
        if isinstance(item, dict) and item.get("id")
    ]
    if not result:
        raise LLMError("Сервер не вернул ни одной модели.")
    return result


def props(profile: Profile) -> dict:
    _, root = _urls(profile)
    response = _request("GET", f"{root}/props", profile)
    if response.status_code != 200:
        _raise_http_error(response)
    data = _decode(response)
    if not isinstance(data, dict):
        raise LLMError("Сервер вернул неожиданные свойства.")
    return data


def resolve_model(profile: Profile) -> str:
    if profile.model and profile.model != "auto":
        return profile.model
    key = (profile.base_url, profile.model)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    model = models(profile)[0]
    _MODEL_CACHE[key] = model
    return model


def chat(
    profile: Profile,
    messages: list[dict],
    tools: list[dict] | None = None,
    *,
    tool_choice: str = "auto",
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> tuple[dict, dict]:
    api, _ = _urls(profile)
    body: dict = {
        "model": resolve_model(profile),
        "messages": messages,
        "temperature": profile.temperature if temperature is None else temperature,
        "max_tokens": profile.max_tokens if max_tokens is None else max_tokens,
        "stream": False,
        "chat_template_kwargs": profile.template_kwargs,
    }
    if tools:
        body["tools"] = tools
        body["parallel_tool_calls"] = False
        body["tool_choice"] = tool_choice or "auto"
    started = time.monotonic()
    response = _request("POST", f"{api}/chat/completions", profile, body)
    duration_ms = round((time.monotonic() - started) * 1000, 1)
    if response.status_code != 200:
        _raise_http_error(response)
    data = _decode(response)
    if not isinstance(data, dict):
        raise LLMError("Сервер вернул неожиданный ответ чата.")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMError("Сервер вернул ответ без choices.")
    first = choices[0]
    finish_reason = first.get("finish_reason") if isinstance(first, dict) else None
    message = first.get("message") if isinstance(first, dict) else None
    if not isinstance(message, dict):
        raise LLMError("Сервер вернул ответ без message.")
    # Thinking в mico всегда выключен на уровне запроса, а обратно от сервера
    # reasoning всё равно может прийти (Inkling). Не тащим его в историю и сессии.
    message = {
        key: value
        for key, value in message.items()
        if key not in ("reasoning_content", "reasoning")
    }
    usage = _numeric_fields(data.get("usage"))
    timings = _numeric_fields(data.get("timings"))
    predicted_ms = timings.get("predicted_ms")
    if isinstance(predicted_ms, (int, float)) and predicted_ms > 0:
        usage["predicted_ms"] = float(predicted_ms)
    if isinstance(finish_reason, str) and finish_reason:
        usage["finish_reason"] = finish_reason
    usage["duration_ms"] = duration_ms
    usage["timings"] = timings
    return message, usage
