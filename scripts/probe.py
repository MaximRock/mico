import argparse
import json
import time
from pathlib import Path

import requests


PROBE_READ = {
    "type": "function",
    "function": {
        "name": "probe_read",
        "description": "Read a small text file and return its contents.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file.",
                }
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
}

PROBE_LIST = {
    "type": "function",
    "function": {
        "name": "probe_list",
        "description": "List entries in a directory.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the directory.",
                }
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
}


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def save_response(out: Path, name: str, status: int, data, elapsed: float):
    record = {
        "status": status,
        "elapsed_seconds": round(elapsed, 2),
        "response": data,
    }
    write_json(out / f"{name}.json", record)


def get_json(url: str, timeout: tuple[int, int]):
    started = time.monotonic()
    try:
        response = requests.get(url, timeout=timeout)
    except requests.exceptions.RequestException as error:
        return None, None, time.monotonic() - started, str(error)

    elapsed = time.monotonic() - started
    try:
        data = response.json()
    except ValueError:
        data = {"raw": response.text}
    return response.status_code, data, elapsed, None


def post_json(url: str, body: dict, timeout: tuple[int, int]):
    started = time.monotonic()
    try:
        response = requests.post(url, json=body, timeout=timeout)
    except requests.exceptions.RequestException as error:
        return None, None, time.monotonic() - started, str(error)

    elapsed = time.monotonic() - started
    try:
        data = response.json()
    except ValueError:
        data = {"raw": response.text}
    return response.status_code, data, elapsed, None


def message_of(data):
    if not isinstance(data, dict):
        return None
    choices = data.get("choices")
    if not choices:
        return None
    return choices[0].get("message")


def tool_call_count(data):
    message = message_of(data)
    if not message:
        return 0
    return len(message.get("tool_calls") or [])


def finish_reason(data):
    if not isinstance(data, dict):
        return None
    choices = data.get("choices")
    if not choices:
        return None
    return choices[0].get("finish_reason")


def reasoning_present(data):
    message = message_of(data)
    if not message:
        return False
    return bool(message.get("reasoning_content") or message.get("reasoning"))


def tool_call_text_present(data):
    message = message_of(data)
    if not message:
        return False
    content = message.get("content")
    return isinstance(content, str) and "<tool_call>" in content


def load_response(out: Path, name: str):
    return json.loads((out / f"{name}.json").read_text())["response"]


def context_size(props):
    settings = props.get("default_generation_settings") or {}
    params = settings.get("params") or {}
    return (
        settings.get("n_ctx")
        or params.get("n_ctx")
        or props.get("n_ctx")
        or props.get("context_size")
    )


def chat_body(model: str, messages: list[dict], tools=None, tool_choice=None,
              parallel=None, max_tokens=128, extra=None):
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if tools is not None:
        body["tools"] = tools
        body["parallel_tool_calls"] = False if parallel is None else parallel
    if tool_choice is not None:
        body["tool_choice"] = tool_choice
    if extra:
        body.update(extra)
    return body


def run_chat(out: Path, name: str, api: str, body: dict, timeout: tuple[int, int]):
    status, data, elapsed, error = post_json(
        f"{api}/chat/completions", body, timeout
    )
    if error:
        print(f"{name:<28} ERROR {error}")
        return {"name": name, "status": None, "error": error}
    save_response(out, name, status, data, elapsed)
    note = f"tools={tool_call_count(data)} finish={finish_reason(data)}"
    if reasoning_present(data):
        note += " reasoning=yes"
    if tool_call_text_present(data):
        note += " tool_text=yes"
    print(f"{name:<28} HTTP {status} {elapsed:6.1f}s {note}")
    return {
        "name": name,
        "status": status,
        "elapsed_seconds": round(elapsed, 2),
        "tool_calls": tool_call_count(data),
        "finish_reason": finish_reason(data),
        "reasoning": reasoning_present(data),
        "tool_text": tool_call_text_present(data),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--out", default="tests/fixtures/llama")
    parser.add_argument("--model", default=None)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--skip-overflow", action="store_true")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    timeout = (10, args.timeout)
    api = args.url.rstrip("/")
    root = api[:-3] if api.endswith("/v1") else api
    if not api.endswith("/v1"):
        api = f"{api}/v1"

    print(f"server root: {root}")
    print(f"api:         {api}")
    print(f"output:      {out}")
    print()

    checks = []
    status, health, elapsed, error = get_json(f"{root}/health", timeout)
    if error:
        print(f"Сервер не отвечает: {error}")
        print("Запусти llama-server и повтори probe.py.")
        return 1
    save_response(out, "health", status, health, elapsed)
    print(f"{'health':<28} HTTP {status} {elapsed:6.1f}s")
    checks.append({"name": "health", "status": status, "error": None})

    status, models, elapsed, error = get_json(f"{api}/models", timeout)
    if error:
        print(f"Не удалось получить /v1/models: {error}")
        return 1
    save_response(out, "models", status, models, elapsed)
    model_ids = [item.get("id") for item in (models.get("data") or [])]
    print(f"{'models':<28} HTTP {status} {elapsed:6.1f}s {model_ids}")
    checks.append({"name": "models", "status": status, "error": None})

    status, props, elapsed, error = get_json(f"{root}/props", timeout)
    if error:
        print(f"/props недоступен: {error}")
        props = {}
        checks.append({"name": "props", "status": None, "error": error})
    else:
        save_response(out, "props", status, props, elapsed)
        print(
            f"{'props':<28} HTTP {status} {elapsed:6.1f}s "
            f"n_ctx={context_size(props)}"
        )
        checks.append({"name": "props", "status": status, "error": None})

    model = args.model or (model_ids[0] if model_ids else "local")

    checks.append(
        run_chat(
            out,
            "chat_plain",
            api,
            chat_body(
                model,
                [{"role": "user", "content": "Reply with exactly: OK"}],
                max_tokens=16,
            ),
            timeout,
        )
    )

    forced_body = chat_body(
        model,
        [{"role": "user", "content": "Read /etc/hostname using the tool."}],
        tools=[PROBE_READ],
        tool_choice={"type": "function", "function": {"name": "probe_read"}},
        parallel=False,
        max_tokens=128,
    )
    checks.append(run_chat(out, "chat_tool_forced", api, forced_body, timeout))

    natural_body = chat_body(
        model,
        [{
            "role": "user",
            "content": (
                "Use probe_read for /etc/hostname and probe_list for /etc. "
                "Call both tools in one response."
            ),
        }],
        tools=[PROBE_READ, PROBE_LIST],
        tool_choice="auto",
        parallel=False,
        max_tokens=256,
    )
    checks.append(run_chat(out, "chat_tool_natural", api, natural_body, timeout))

    parallel_body = chat_body(
        model,
        [{
            "role": "user",
            "content": (
                "Use probe_read for /etc/hostname and probe_list for /etc. "
                "Call both tools in one response."
            ),
        }],
        tools=[PROBE_READ, PROBE_LIST],
        tool_choice="auto",
        parallel=True,
        max_tokens=256,
    )
    checks.append(run_chat(out, "chat_tool_parallel", api, parallel_body, timeout))

    no_tools_body = chat_body(
        model,
        [{"role": "user", "content": "Reply with exactly: OK"}],
        tools=None,
        max_tokens=16,
    )
    checks.append(run_chat(out, "chat_no_tools", api, no_tools_body, timeout))

    none_body = chat_body(
        model,
        [{"role": "user", "content": "Read /etc/hostname using the tool."}],
        tools=[PROBE_READ],
        tool_choice="none",
        parallel=False,
        max_tokens=128,
    )
    checks.append(run_chat(out, "chat_tool_choice_none", api, none_body, timeout))

    direct_body = chat_body(
        model,
        [{
            "role": "user",
            "content": "What is 17 * 23? Answer with only the number.",
        }],
        max_tokens=64,
    )
    checks.append(run_chat(out, "chat_direct", api, direct_body, timeout))

    thinking_on_body = chat_body(
        model,
        [{
            "role": "user",
            "content": "What is 17 * 23? Answer with only the number.",
        }],
        max_tokens=1024,
        extra={"chat_template_kwargs": {"enable_thinking": True}},
    )
    checks.append(
        run_chat(out, "chat_thinking_on", api, thinking_on_body, timeout)
    )

    thinking_off_body = chat_body(
        model,
        [{
            "role": "user",
            "content": "What is 17 * 23? Answer with only the number.",
        }],
        max_tokens=1024,
        extra={"chat_template_kwargs": {"enable_thinking": False}},
    )
    checks.append(
        run_chat(out, "chat_thinking_off", api, thinking_off_body, timeout)
    )

    thinking_alt_body = chat_body(
        model,
        [{
            "role": "user",
            "content": "What is 17 * 23? Answer with only the number.",
        }],
        max_tokens=1024,
        extra={"chat_template_kwargs": {"thinking": False}},
    )
    checks.append(
        run_chat(out, "chat_thinking_off_alt", api, thinking_alt_body, timeout)
    )

    effort_off_body = chat_body(
        model,
        [{
            "role": "user",
            "content": "What is 17 * 23? Answer with only the number.",
        }],
        max_tokens=1024,
        extra={"chat_template_kwargs": {"reasoning_effort": 0.0}},
    )
    checks.append(run_chat(out, "chat_effort_off", api, effort_off_body, timeout))

    effort_none_body = chat_body(
        model,
        [{
            "role": "user",
            "content": "What is 17 * 23? Answer with only the number.",
        }],
        max_tokens=1024,
        extra={"chat_template_kwargs": {"reasoning_effort": "none"}},
    )
    checks.append(
        run_chat(out, "chat_effort_none", api, effort_none_body, timeout)
    )

    forced = load_response(out, "chat_tool_forced")
    forced_message = message_of(forced) or {}
    forced_calls = forced_message.get("tool_calls") or []
    if forced_calls:
        final_messages = [
            {
                "role": "system",
                "content": "You are a coding agent. Use tools to inspect files.",
            },
            {"role": "user", "content": "Read /etc/hostname using the tool."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": forced_calls,
            },
            {
                "role": "tool",
                "tool_call_id": forced_calls[0].get("id", "probe_call"),
                "name": (forced_calls[0].get("function") or {}).get(
                    "name", "probe_read"
                ),
                "content": "mico-probe-host\n",
            },
            {
                "role": "user",
                "content": (
                    "Stop using tools. In one sentence, "
                    "what did the file contain?"
                ),
            },
        ]
        final_body = chat_body(
            model,
            final_messages,
            tools=None,
            max_tokens=256,
        )
        checks.append(
            run_chat(out, "chat_final_no_tools", api, final_body, timeout)
        )

    if not args.skip_overflow:
        long_text = "word " * 12000
        overflow_body = chat_body(
            model,
            [{"role": "user", "content": long_text}],
            max_tokens=8,
        )
        checks.append(
            run_chat(out, "chat_overflow", api, overflow_body, timeout)
        )

    summary = {
        "server_root": root,
        "api": api,
        "model": model,
        "context_size": context_size(props),
        "timeout_seconds": args.timeout,
        "checks": checks,
    }
    write_json(out / "summary.json", summary)

    print()
    print(f"Готово. Примеры: {out}")
    print(f"Сводка:         {out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
