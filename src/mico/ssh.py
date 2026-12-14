from __future__ import annotations

import difflib
import fnmatch
import math
import re
import posixpath
import secrets
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .commands import CommandError, parse_readonly
from .config import SSHHost, SSHSettings
from .context import truncate_output

SSH_OUTPUT_LIMIT = 12000
SSH_MAX_COMMAND = 4000
SCRIPT_LIMIT = 20 * 1024
TIMEOUT_MIN = 1
TIMEOUT_MAX = 900
SCRIPT_TIMEOUT_GRACE = 15


def script_remote_command(wait: float) -> str:
    """Команда на сервере. Таймаут ставится и здесь: если локальный ssh
    убьют по таймауту, trap EXIT может не успеть, и временный файл останется
    (проверено живьём). Серверный timeout завершает bash сам, trap успевает,
    а локальному сроку даём запас SCRIPT_TIMEOUT_GRACE секунд."""
    return (
        "umask 077; tmp=$(mktemp /tmp/.mico-XXXXXX); "
        "trap 'rm -f \"$tmp\"' EXIT; "
        f"cat > \"$tmp\" && timeout --kill-after=5 {wait:g} bash \"$tmp\" < /dev/null"
    )
RISK_WORDS = (
    "curl",
    "wget",
    "bash",
    "sudo",
    "apt",
    "systemctl",
    "rm",
    "dd",
    "mkfs",
    "docker",
    "ufw",
    "iptables",
    "useradd",
)
# Файлы, которые mico никогда не читает и не пишет через read/write/run в plan.
# Проверка — fnmatch по нормализованному абсолютному пути. Это защита от
# случайного чтения, а не песочница: в build команда с подтверждением
# пользователя всё равно может их прочитать.
SECRET_PATTERNS = (
    "/etc/shadow",
    "/etc/gshadow",
    "/etc/sudoers",
    "/etc/sudoers.d/*",
    "/etc/ssh/ssh_host_*_key",
    "/root/.ssh/*",
    "/home/*/.ssh/id_*",
    "/root/.gnupg/*",
    "/etc/x-ui/install-result.env",
    "/etc/x-ui/*.db",
    "/etc/x-ui/*.db-*",
    "/etc/letsencrypt/live/*/privkey.pem",
    "/etc/letsencrypt/archive/*",
    "/etc/ssl/private/*",
    "/root/.acme.sh/*",
    "/proc/*/environ",
)
INFO_SCRIPT = (
    "printf '=== hostname ===\\n'; hostname; "
    "printf '\\n=== uname ===\\n'; uname -a; "
    "printf '\\n=== os-release ===\\n'; cat /etc/os-release 2>&1; "
    "printf '\\n=== uptime ===\\n'; uptime; "
    "printf '\\n=== memory ===\\n'; free -h 2>&1; "
    "printf '\\n=== disks ===\\n'; df -h 2>&1; "
    "printf '\\n=== failed units ===\\n'; systemctl --failed --no-pager 2>&1; "
    "printf '\\n=== nixos-version ===\\n'; nixos-version 2>&1 || true; "
    "printf '\\n=== generations ===\\n'; "
    "nix-env -p /nix/var/nix/profiles/system --list-generations 2>&1 || true; "
    "printf '\\n=== ports ===\\n'; ss -tulpn 2>&1 || true"
)

# Секции info — фиксированные скрипты. Пользовательский ввод сюда не попадает.
INFO_SECTIONS = {
    "base": INFO_SCRIPT,
    "system": (
        "printf '=== hostnamectl ===\\n'; hostnamectl 2>&1 || true; "
        "printf '\\n=== cpu ===\\n'; lscpu 2>&1 | head -n 25 || true; "
        "printf '\\n=== virtualization ===\\n'; systemd-detect-virt 2>&1 || true; "
        "printf '\\n=== memory ===\\n'; free -h 2>&1 || true; "
        "printf '\\n=== swap ===\\n'; swapon --show 2>&1 || true; "
        "printf '\\n=== disks ===\\n'; "
        "lsblk -o NAME,SIZE,FSTYPE,MOUNTPOINTS 2>&1 | head -n 40 || true; "
        "printf '\\n=== mounts ===\\n'; "
        "findmnt -t ext4,xfs,btrfs,vfat 2>&1 | head -n 40 || true; "
        "printf '\\n=== time ===\\n'; timedatectl 2>&1 || true; "
        "printf '\\n=== dns ===\\n'; cat /etc/resolv.conf 2>&1 || true"
    ),
    "packages": (
        "printf '=== os ===\\n'; "
        "grep -E '^(PRETTY_NAME|VERSION_ID)=' /etc/os-release 2>&1 || true; "
        "printf '\\n=== manager ===\\n'; "
        "if command -v dpkg-query >/dev/null 2>&1; then echo dpkg; "
        "dpkg-query -W -f='${Package}\\t${Version}\\n' 2>/dev/null | wc -l; "
        "apt-get -s upgrade 2>&1 | tail -n 30; "
        "elif command -v rpm >/dev/null 2>&1; then echo rpm; "
        "rpm -qa 2>/dev/null | wc -l; "
        "dnf -q check-update 2>&1 | tail -n 30 || true; "
        "else echo 'пакетный менеджер не найден'; fi; "
        "printf '\\n=== key packages ===\\n'; "
        "for p in nginx apache2 caddy docker.io docker-ce podman ufw fail2ban x-ui; do "
        "dpkg-query -W -f='${Package} ${Version}\\n' \"$p\" 2>/dev/null "
        "|| rpm -q \"$p\" 2>/dev/null || true; done"
    ),
    "services": (
        "printf '=== running ===\\n'; "
        "systemctl list-units --type=service --state=running "
        "--no-pager --no-legend 2>&1 | head -n 60; "
        "printf '\\n=== failed ===\\n'; systemctl --failed --no-pager 2>&1; "
        "printf '\\n=== enabled ===\\n'; "
        "systemctl list-unit-files --type=service --state=enabled "
        "--no-pager --no-legend 2>&1 | head -n 60; "
        "printf '\\n=== timers ===\\n'; "
        "systemctl list-timers --no-pager 2>&1 | head -n 40"
    ),
    "network": (
        "printf '=== addresses ===\\n'; ip -br address 2>&1 || true; "
        "printf '\\n=== routes ===\\n'; ip route 2>&1 || true; "
        "printf '\\n=== dns ===\\n'; cat /etc/resolv.conf 2>&1 || true; "
        "printf '\\n=== listening ===\\n'; ss -tulpn 2>&1 || true; "
        "printf '\\n=== ufw ===\\n'; ufw status verbose 2>&1 || true; "
        "printf '\\n=== nftables ===\\n'; "
        "nft list ruleset 2>&1 | head -n 120 || true; "
        "printf '\\n=== iptables ===\\n'; "
        "iptables -S 2>&1 | head -n 80 || true"
    ),
    "security": (
        "printf '=== sshd effective ===\\n'; "
        "sshd -T 2>&1 | grep -E "
        "'^(port|permitrootlogin|passwordauthentication|pubkeyauthentication|"
        "kbdinteractiveauthentication|challengeresponseauthentication|"
        "x11forwarding|allowtcpforwarding|maxauthtries|logingracetime) ' "
        "|| true; "
        "printf '\\n=== users ===\\n'; "
        "getent passwd 2>&1 | awk -F: "
        "'$3 >= 1000 && $3 < 65534 {print $1 \" home=\" $6 \" shell=\" $7}' "
        "|| true; "
        "printf '\\n=== sudo ===\\n'; getent group sudo 2>&1 || true; "
        "printf '\\n=== fail2ban ===\\n'; "
        "systemctl is-active fail2ban 2>&1 || true; "
        "fail2ban-client status 2>&1 || true; "
        "printf '\\n=== apparmor ===\\n'; aa-status --enabled 2>&1 || true; "
        "printf '\\n=== last logins ===\\n'; last -n 10 2>&1 || true; "
        "printf '\\n=== failed logins ===\\n'; lastb -n 10 2>&1 || true"
    ),
    "web": (
        "printf '=== servers ===\\n'; "
        "for c in nginx apache2 caddy; do "
        "command -v \"$c\" 2>/dev/null && systemctl is-active \"$c\" 2>&1 "
        "|| true; done; "
        "printf '\\n=== nginx sites ===\\n'; "
        "ls -la /etc/nginx/sites-enabled 2>&1 || true; "
        "printf '\\n=== nginx config ===\\n'; "
        "nginx -T 2>&1 | grep -E 'server_name|listen|ssl_certificate ' "
        "| head -n 80 || true; "
        "printf '\\n=== apache sites ===\\n'; "
        "ls -la /etc/apache2/sites-enabled 2>&1 || true; "
        "printf '\\n=== certificates ===\\n'; certbot certificates 2>&1 || true"
    ),
    "containers": (
        "printf '=== docker ===\\n'; systemctl is-active docker 2>&1 || true; "
        "docker ps -a --format "
        "'table {{.Names}}\\t{{.Image}}\\t{{.Status}}\\t{{.Ports}}' "
        "2>&1 || true; "
        "printf '\\n=== images ===\\n'; docker images --format "
        "'table {{.Repository}}\\t{{.Tag}}\\t{{.Size}}' 2>&1 || true; "
        "printf '\\n=== podman ===\\n'; "
        "systemctl is-active podman 2>&1 || true; podman ps -a 2>&1 || true"
    ),
    "app": (
        "printf '=== x-ui service ===\\n'; "
        "systemctl status x-ui --no-pager 2>&1 | head -n 30 || true; "
        "printf '\\n=== x-ui unit ===\\n'; "
        "systemctl cat x-ui 2>&1 | head -n 60 || true; "
        "printf '\\n=== x-ui binary ===\\n'; "
        "command -v x-ui 2>&1 || true; "
        "ls -la /usr/local/x-ui 2>&1 | head -n 40 || true; "
        "printf '\\n=== x-ui version ===\\n'; "
        "timeout 5 x-ui -v 2>&1 "
        "|| timeout 5 /usr/local/x-ui/x-ui -v 2>&1 || true; "
        "printf '\\n=== x-ui files ===\\n'; ls -la /etc/x-ui 2>&1 || true; "
        "printf '\\n=== x-ui process ===\\n'; "
        "ps -ef 2>&1 | grep -i '[x]-ui' || true; "
        "printf '\\n=== x-ui ports ===\\n'; "
        "ss -tulpn 2>&1 | grep -i x-ui || true"
    ),
    "logs": (
        "printf '=== journal errors ===\\n'; "
        "journalctl -p err -n 30 --no-pager 2>&1 || true; "
        "printf '\\n=== ssh ===\\n'; "
        "journalctl -u ssh -n 20 --no-pager 2>&1 || true; "
        "printf '\\n=== x-ui ===\\n'; "
        "journalctl -u x-ui -n 20 --no-pager 2>&1 || true; "
        "printf '\\n=== kernel ===\\n'; dmesg 2>&1 | tail -n 20 || true"
    ),
}


class SSHError(Exception):
    pass


@dataclass(frozen=True)
class SSHResult:
    returncode: int
    stdout: str
    stderr: str


def get_host(settings: SSHSettings, name: object) -> tuple[str, SSHHost]:
    if not isinstance(name, str) or not name.strip():
        raise SSHError("host должен быть непустой строкой")
    clean = name.strip()
    host = settings.hosts.get(clean)
    if host is None:
        available = ", ".join(sorted(settings.hosts)) or "нет"
        raise SSHError(
            f"неизвестный хост «{clean}». Доступны: {available}. "
            "Укажи имя из ssh.hosts, а не user@host."
        )
    if host.target.startswith("-") or any(char.isspace() for char in host.target):
        raise SSHError(f"недопустимый target хоста «{clean}»")
    return clean, host


def _connect_seconds(value: float) -> int:
    try:
        seconds = int(math.ceil(float(value)))
    except (TypeError, ValueError) as error:
        raise SSHError("connect_timeout должен быть числом") from error
    return max(1, seconds)


def build_argv(
    settings: SSHSettings,
    host_name: object,
    remote_command: str,
) -> list[str]:
    clean, host = get_host(settings, host_name)
    if not isinstance(remote_command, str) or not remote_command.strip():
        raise SSHError("удалённая команда пустая")
    argv = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        f"ConnectTimeout={_connect_seconds(settings.connect_timeout)}",
        "-p",
        str(host.port),
    ]
    if host.identity:
        argv.extend(
            [
                "-i",
                str(Path(host.identity).expanduser()),
                "-o",
                "IdentitiesOnly=yes",
            ]
        )
    argv.extend([host.target, remote_command])
    return argv


def effective_timeout(
    settings: SSHSettings,
    timeout: float | None = None,
) -> float:
    """Итоговый таймаут. Явный timeout для run/script — только 1–900 секунд."""
    if timeout is None:
        wait = settings.command_timeout
        if wait <= 0:
            raise SSHError("command_timeout должен быть больше нуля")
        return wait
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise SSHError("timeout должен быть от 1 до 900 секунд")
    if not TIMEOUT_MIN <= timeout <= TIMEOUT_MAX:
        raise SSHError("timeout должен быть от 1 до 900 секунд")
    return timeout


def script_risk_labels(script: str) -> list[str]:
    labels = []
    for word in RISK_WORDS:
        if re.search(rf"\b{re.escape(word)}\b", script):
            labels.append(word)
    return labels


def run_ssh(
    settings: SSHSettings,
    host_name: object,
    remote_command: str,
    timeout: float | None = None,
    input_text: str | None = None,
) -> SSHResult:
    argv = build_argv(settings, host_name, remote_command)
    wait = settings.command_timeout if timeout is None else timeout
    if wait <= 0:
        raise SSHError("command_timeout должен быть больше нуля")
    kwargs: dict = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": wait,
    }
    if input_text is None:
        kwargs["stdin"] = subprocess.DEVNULL
    else:
        kwargs["input"] = input_text
    try:
        completed = subprocess.run(argv, **kwargs)
    except subprocess.TimeoutExpired as error:
        raise SSHError(
            f"таймаут {wait:g} секунд; можно поднять timeout "
            f"(1–900 с) или command_timeout в конфиге"
        ) from error
    except OSError as error:
        raise SSHError(f"Не могу запустить ssh: {error}") from error
    return SSHResult(
        completed.returncode,
        completed.stdout or "",
        completed.stderr or "",
    )


def _normalize_remote_path(path: object) -> str:
    if not isinstance(path, str) or not path.strip():
        raise SSHError("path должен быть непустой строкой")
    clean = path.strip()
    if not clean.startswith("/"):
        raise SSHError(f"путь должен быть абсолютным: {clean}")
    if any(char in clean for char in "\x00\r\n"):
        raise SSHError("путь содержит недопустимые символы")
    normalized = posixpath.normpath(clean)
    if normalized.startswith("//"):
        normalized = "/" + normalized.lstrip("/")
    if not normalized.startswith("/"):
        raise SSHError(f"недопустимый путь: {clean}")
    return normalized


def check_not_secret(normalized: str) -> str:
    for pattern in SECRET_PATTERNS:
        if fnmatch.fnmatchcase(normalized, pattern):
            raise SSHError(
                f"файл секретный ({normalized}); "
                "прочитай конфиг без секретов вместо этого файла"
            )
    return normalized


def validate_path(
    path: object,
    roots: tuple[str, ...],
    label: str,
    roots_name: str = "roots",
) -> str:
    clean = path.strip() if isinstance(path, str) else path
    normalized = _normalize_remote_path(path)
    if not roots:
        raise SSHError(f"для хоста «{label}» не заданы {roots_name}")
    for root in roots:
        normalized_root = posixpath.normpath(root)
        if not normalized_root.startswith("/"):
            continue
        if normalized_root == "/":
            return normalized
        if normalized == normalized_root or normalized.startswith(
            normalized_root.rstrip("/") + "/"
        ):
            return normalized
    raise SSHError(f"путь вне {roots_name} хоста «{label}»: {clean}")


def parse_remote_readonly(
    command: str,
    host: SSHHost,
    label: str,
) -> list[str]:
    def check(token: str, _program: str) -> None:
        normalized = validate_path(
            token, host.effective_read_roots, label, roots_name="read_roots"
        )
        check_not_secret(normalized)

    try:
        return parse_readonly(command, Path("/"), path_check=check)
    except CommandError as error:
        raise SSHError(str(error)) from error


def _read_command(path: str, missing_ok: bool = False) -> str:
    if not missing_ok:
        return f"cat -- {shlex.quote(path)}"
    script = 'if [ -e "$1" ]; then cat -- "$1"; else exit 44; fi'
    return shlex.join(["sh", "-c", script, "sh", path])


def _read_remote_checked(
    settings: SSHSettings,
    clean: str,
    target: str,
    timeout: float | None = None,
    missing_ok: bool = False,
) -> str:
    """Прочитать уже проверенный путь. Проверки (roots/секрет) — у вызывающего."""
    result = run_ssh(
        settings,
        clean,
        _read_command(target, missing_ok),
        timeout=timeout,
    )
    if result.returncode == 0:
        return result.stdout
    if missing_ok and result.returncode == 44:
        return ""
    detail = result.stderr.strip() or f"код {result.returncode}"
    raise SSHError(f"не могу прочитать {target}: {detail}")


def read_remote(
    settings: SSHSettings,
    host_name: object,
    path: str,
    timeout: float | None = None,
    missing_ok: bool = False,
) -> str:
    clean, host = get_host(settings, host_name)
    target = validate_path(
        path, host.effective_read_roots, clean, roots_name="read_roots"
    )
    check_not_secret(target)
    return _read_remote_checked(settings, clean, target, timeout, missing_ok)


def collect_info(
    settings: SSHSettings,
    host_name: object,
    section: str = "base",
    timeout: float | None = None,
) -> SSHResult:
    if section is None or (isinstance(section, str) and not section.strip()):
        section = "base"
    if not isinstance(section, str):
        raise SSHError("section должен быть строкой")
    clean = section.strip()
    script = INFO_SECTIONS.get(clean)
    if script is None:
        available = ", ".join(INFO_SECTIONS)
        raise SSHError(
            f"неизвестная секция «{clean}». Доступны: {available}"
        )
    command = f"printf '=== {clean} ===\\n'; {script}"
    return run_ssh(settings, host_name, command, timeout=timeout)


def run_remote(
    settings: SSHSettings,
    host_name: object,
    command: str,
    mode: str,
    timeout: float | None = None,
) -> SSHResult:
    if not isinstance(command, str) or not command.strip():
        raise SSHError("command должен быть непустой строкой")
    if "\x00" in command:
        raise SSHError("команда содержит недопустимый символ")
    if len(command) > SSH_MAX_COMMAND:
        raise SSHError(f"команда слишком длинная (лимит {SSH_MAX_COMMAND})")
    effective_timeout(settings, timeout)
    clean, host = get_host(settings, host_name)
    if mode == "plan":
        try:
            argv = parse_remote_readonly(command, host, clean)
        except SSHError as error:
            raise SSHError(
                f"{error}. Это plan: доступны только read-only команды. "
                "Для изменений переключите /mode build."
            ) from error
        remote_command = shlex.join(argv)
    else:
        remote_command = command.strip()
    return run_ssh(settings, clean, remote_command, timeout=timeout)


def run_script(
    settings: SSHSettings,
    host_name: object,
    script: str,
    confirm,
    timeout: float | None = None,
) -> SSHResult:
    """Выполнить целый скрипт после показа его целиком и подтверждения y/N.

    Скрипт пишется во временный файл на сервере и запускается bash-ом
    без stdin под серверным timeout. Временный файл удаляет trap EXIT —
    в том числе при ошибке и при серверном таймауте скрипта. Код возврата
    скрипта возвращается как есть, без исключения.
    """
    if not isinstance(script, str) or not script.strip():
        raise SSHError("script должен быть непустой строкой")
    if "\x00" in script:
        raise SSHError("script содержит недопустимый символ")
    size = len(script.encode("utf-8"))
    if size > SCRIPT_LIMIT:
        raise SSHError(
            f"скрипт слишком длинный: {size} байт (лимит {SCRIPT_LIMIT})"
        )
    wait = effective_timeout(settings, timeout)
    clean, _host = get_host(settings, host_name)
    labels = script_risk_labels(script)
    risks = ", ".join(labels) if labels else "не замечены"
    prompt = (
        f"Выполнить скрипт на {clean}? (timeout: {wait:g} с)\n"
        f"Риски: {risks}\n"
        f"Скрипт:\n{script}\n"
    )
    if not callable(confirm) or not confirm(prompt):
        raise SSHError("отказ пользователя: выполнение скрипта отменено")
    return run_ssh(
        settings,
        clean,
        script_remote_command(wait),
        timeout=wait + SCRIPT_TIMEOUT_GRACE,
        input_text=script,
    )


def make_diff(path: str, old: str, new: str) -> str:
    diff = "".join(
        difflib.unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            fromfile=path,
            tofile=path,
        )
    )
    return diff or "(без изменений)"


def write_remote(
    settings: SSHSettings,
    host_name: object,
    path: str,
    content: str,
    confirm,
    timeout: float | None = None,
) -> str:
    clean, host = get_host(settings, host_name)
    if not isinstance(content, str):
        raise SSHError("content должен быть строкой")
    target = validate_path(
        path, host.effective_write_roots, clean, roots_name="write_roots"
    )
    check_not_secret(target)
    parent = posixpath.dirname(target) or "/"
    validate_path(parent, host.effective_write_roots, clean, roots_name="write_roots")
    # Старое содержимое нужно только для diff. Путь уже проверен по write_roots
    # и секретам, поэтому читаем напрямую, без повторной проверки read_roots:
    # write_roots может лежать вне read_roots, и это нормально.
    old = _read_remote_checked(settings, clean, target, timeout, missing_ok=True)
    if old == content:
        return f"Без изменений: {clean}:{target}"
    diff = make_diff(target, old, content)
    prompt = f"Записать на {clean}:{target}?\n{diff}\n"
    if not callable(confirm) or not confirm(prompt):
        raise SSHError("отказ пользователя: запись отменена")
    temporary = posixpath.join(
        parent,
        f".mico-{secrets.token_hex(6)}.tmp",
    )
    script = 'umask 077; cat > "$1" && mv "$1" "$2"'
    remote_command = shlex.join(["sh", "-c", script, "sh", temporary, target])
    result = run_ssh(
        settings,
        clean,
        remote_command,
        timeout=timeout,
        input_text=content,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or f"код {result.returncode}"
        raise SSHError(f"не могу записать {target}: {detail}")
    lines = len(content.splitlines())
    size = len(content.encode("utf-8"))
    return f"Записано на {clean}:{target} ({lines} строк, {size} байт)\n{diff}"


def format_result(result: SSHResult, limit: int = SSH_OUTPUT_LIMIT) -> str:
    output = (result.stdout or "") + (result.stderr or "")
    body = truncate_output(output, limit) or "(пусто)"
    return f"код: {result.returncode}\n{body}"
