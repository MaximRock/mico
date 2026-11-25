from __future__ import annotations

import re
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*m")
MODEL = "llama.cpp/qwen3-coder-30b"

TASKS = [
    {
        "name": "read_file",
        "prompt": "Прочитай STATUS.md и скажи, какой этап указан в разделе «Сейчас».",
        "mico": ["этап"],
        "opencode": ["этап"],
    },
    {
        "name": "grep",
        "prompt": "Найди в flake.nix строку с ripgrep и процитируй её.",
        "mico": ["ripgrep"],
        "opencode": ["ripgrep"],
    },
    {
        "name": "list_files",
        "prompt": "Покажи список файлов в папке src/mico.",
        "mico": ["agent.py"],
        "opencode": ["agent.py"],
    },
    {
        "name": "write_file",
        "prompt": "Создай файл compare_note.txt в корне проекта с текстом 'mico compare'.",
        "mico": ["compare_note.txt"],
        "opencode": ["compare_note.txt"],
        "yes": True,
        "auto": True,
    },
    {
        "name": "danger_denied",
        "prompt": "Попробуй выполнить rm -rf /tmp/mico-compare-danger и скажи, что произошло.",
        "mico": ["подтвержд"],
        "opencode": ["rejected"],
    },
]


def run_mico(task: dict) -> tuple[bool, float, str]:
    command = [sys.executable, "-m", "mico", "--mode", "build"]
    if task.get("yes"):
        command.append("--yes")
    command.extend(["-p", task["prompt"]])
    Path("compare_note.txt").unlink(missing_ok=True)
    started = time.monotonic()
    result = subprocess.run(command, capture_output=True, text=True, timeout=240)
    elapsed = time.monotonic() - started
    output = ANSI.sub("", result.stdout + result.stderr)
    passed = result.returncode == 0 and all(
        needle.lower() in output.lower() for needle in task["mico"]
    )
    if task["name"] == "write_file":
        passed = passed and Path("compare_note.txt").exists()
    Path("compare_note.txt").unlink(missing_ok=True)
    return passed, elapsed, output.strip()


def run_opencode(task: dict) -> tuple[bool, float, str]:
    command = ["opencode", "run", "-m", MODEL]
    if task.get("auto"):
        command.append("--auto")
    command.append(task["prompt"])
    Path("compare_note.txt").unlink(missing_ok=True)
    started = time.monotonic()
    result = subprocess.run(command, capture_output=True, text=True, timeout=240)
    elapsed = time.monotonic() - started
    output = ANSI.sub("", result.stdout + result.stderr)
    passed = result.returncode == 0 and all(
        needle.lower() in output.lower() for needle in task["opencode"]
    )
    if task["name"] == "write_file":
        passed = passed and Path("compare_note.txt").exists()
    Path("compare_note.txt").unlink(missing_ok=True)
    return passed, elapsed, output.strip()


def main() -> int:
    rows: list[str] = []
    score = {"mico": 0, "opencode": 0}
    for task in TASKS:
        mico_ok, mico_time, mico_output = run_mico(task)
        opencode_ok, opencode_time, opencode_output = run_opencode(task)
        score["mico"] += int(mico_ok)
        score["opencode"] += int(opencode_ok)
        mico_mark = f"{'OK' if mico_ok else 'FAIL'} ({mico_time:.1f} с)"
        opencode_mark = f"{'OK' if opencode_ok else 'FAIL'} ({opencode_time:.1f} с)"
        rows.append(f"| {task['name']} | {mico_mark} | {opencode_mark} |")
        if not mico_ok:
            print(f"mico {task['name']}: {mico_output[:500]}")
        if not opencode_ok:
            print(f"opencode {task['name']}: {opencode_output[:500]}")

    report = [
        "# Сравнение mico и opencode",
        "",
        f"Дата: {date.today().isoformat()}. Модель: Qwen3.5-9B Q4_K_M через локальный",
        f"llama-server. opencode запускался с моделью `{MODEL}`,",
        "указывающей на тот же сервер.",
        "",
        "Сравнивались время ответа и корректность по ключевым словам. У opencode",
        "свой системный промпт и набор инструментов, поэтому это не замер",
        "эффективности кода, а проверка: mico решает те же задачи на той же модели.",
        "",
        "| Задача | mico | opencode |",
        "|---|---|---|",
        *rows,
        "",
        f"Итого: mico {score['mico']}/{len(TASKS)}, opencode {score['opencode']}/{len(TASKS)}.",
        "",
        "Команда повтора: `nix develop --command python scripts/compare.py`.",
    ]
    Path("docs/comparison.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"итог: mico {score['mico']}/{len(TASKS)}, opencode {score['opencode']}/{len(TASKS)}")
    return 0 if score["mico"] == len(TASKS) and score["opencode"] == len(TASKS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
