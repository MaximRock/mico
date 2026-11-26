from __future__ import annotations

import base64
import html as html_module
import ipaddress
import math
import re
import socket
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit

import requests

from .context import truncate_output

WEB_TIMEOUT = 15.0
WEB_MAX_BYTES = 2 * 1024 * 1024
WEB_MAX_REDIRECTS = 5
SEARCH_LIMIT = 5
MAX_SEARCH_RESULTS = 8
SNIPPET_LIMIT = 300
SEARCH_OUTPUT_LIMIT = 4000
PAGE_TEXT_LIMIT = 6000
MARGINALIA_URL = "https://old-search.marginalia.nu/search"
GOOGLE_NEWS_URL = "https://news.google.com/rss/search"
NEWS_WORDS = {
    "breaking",
    "forecast",
    "headlines",
    "news",
    "weather",
    "заголовки",
    "новости",
    "новость",
    "погода",
    "прогноз",
    "срочно",
}
STOPWORDS = {
    "about",
    "again",
    "all",
    "also",
    "am",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "because",
    "been",
    "being",
    "but",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "doing",
    "ever",
    "for",
    "from",
    "had",
    "has",
    "have",
    "having",
    "he",
    "her",
    "here",
    "him",
    "his",
    "how",
    "if",
    "in",
    "into",
    "is",
    "just",
    "may",
    "me",
    "might",
    "more",
    "most",
    "must",
    "my",
    "nor",
    "not",
    "now",
    "of",
    "on",
    "or",
    "our",
    "shall",
    "she",
    "should",
    "some",
    "such",
    "than",
    "that",
    "the",
    "their",
    "them",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "to",
    "too",
    "us",
    "use",
    "using",
    "very",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "why",
    "will",
    "with",
    "would",
    "you",
    "your",
    "без",
    "бы",
    "был",
    "была",
    "были",
    "было",
    "будет",
    "будут",
    "все",
    "всё",
    "вот",
    "где",
    "да",
    "даже",
    "для",
    "до",
    "его",
    "ее",
    "её",
    "если",
    "есть",
    "еще",
    "ещё",
    "же",
    "за",
    "здесь",
    "из",
    "или",
    "им",
    "их",
    "как",
    "какая",
    "какие",
    "какой",
    "когда",
    "которое",
    "которые",
    "который",
    "которая",
    "кто",
    "куда",
    "ли",
    "меня",
    "мне",
    "может",
    "можно",
    "мой",
    "моя",
    "мое",
    "мои",
    "мы",
    "на",
    "над",
    "надо",
    "нам",
    "нас",
    "наш",
    "не",
    "него",
    "нее",
    "неё",
    "нет",
    "ни",
    "но",
    "нужно",
    "оно",
    "она",
    "они",
    "от",
    "откуда",
    "очень",
    "перед",
    "по",
    "под",
    "потом",
    "почему",
    "при",
    "про",
    "просто",
    "свой",
    "свои",
    "себя",
    "со",
    "так",
    "также",
    "там",
    "тебе",
    "тебя",
    "тем",
    "то",
    "тогда",
    "того",
    "тоже",
    "только",
    "том",
    "тот",
    "тут",
    "ты",
    "уже",
    "чего",
    "чей",
    "чем",
    "через",
    "что",
    "чтобы",
    "эта",
    "эти",
    "это",
    "этого",
    "этой",
    "этом",
    "этот",
    "зачем",
}
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
REDIRECT_CODES = {301, 302, 303, 307, 308}
BLOCKED_TAGS = {
    "script",
    "style",
    "noscript",
    "svg",
    "template",
    "nav",
    "footer",
    "header",
    "aside",
    "form",
    "button",
    "iframe",
    "canvas",
    "object",
}
BLOCK_TAGS = {
    "address",
    "article",
    "blockquote",
    "br",
    "dd",
    "div",
    "dl",
    "dt",
    "fieldset",
    "figcaption",
    "figure",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "hr",
    "li",
    "main",
    "ol",
    "p",
    "pre",
    "section",
    "table",
    "tbody",
    "td",
    "tfoot",
    "th",
    "thead",
    "tr",
    "ul",
}


class WebError(Exception):
    pass


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str


@dataclass(frozen=True)
class WebResponse:
    url: str
    status: int
    content_type: str
    text: str
    truncated: bool


def _addresses(host: str, port: int) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    try:
        return [ipaddress.ip_address(host)]
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, OSError) as error:
        raise WebError(f"Не удалось разрешить хост {host}: {error}") from error
    addresses = []
    for info in infos:
        raw = info[4][0]
        try:
            address = ipaddress.ip_address(raw)
        except ValueError:
            continue
        if address not in addresses:
            addresses.append(address)
    if not addresses:
        raise WebError(f"Не удалось разрешить хост {host}")
    return addresses


def _check_host(host: str, port: int) -> None:
    lowered = host.lower().rstrip(".")
    if lowered == "localhost" or lowered.endswith(".localhost"):
        raise WebError("Запрещён локальный адрес: localhost")
    for address in _addresses(host, port):
        if not address.is_global:
            raise WebError(
                f"Запрещён внутренний или служебный адрес: {host} ({address})"
            )


def validate_url(url: str) -> str:
    if not isinstance(url, str) or not url.strip():
        raise WebError("URL должен быть непустой строкой")
    cleaned = url.strip()
    if any(ord(character) < 32 or ord(character) == 127 for character in cleaned):
        raise WebError("URL содержит управляющие символы")
    parts = urlsplit(cleaned)
    if parts.scheme not in ("http", "https"):
        raise WebError("Разрешены только http и https")
    if not parts.hostname:
        raise WebError(f"В URL нет хоста: {cleaned}")
    if parts.username is not None or parts.password is not None:
        raise WebError("URL с логином и паролем запрещён")
    try:
        port = parts.port
    except ValueError as error:
        raise WebError(f"Неверный порт в URL: {cleaned}") from error
    if port is None:
        port = 443 if parts.scheme == "https" else 80
    _check_host(parts.hostname, port)
    return cleaned


def _detect_encoding(body: bytes, content_type: str) -> str:
    match = re.search(r"charset\s*=\s*[\"']?([\w.-]+)", content_type, re.I)
    if match:
        return match.group(1)
    head = body[:4096].decode("ascii", errors="ignore")
    match = re.search(
        r"<meta[^>]+charset\s*=\s*[\"']?([\w.-]+)", head, re.I
    )
    if match:
        return match.group(1)
    return "utf-8"


def _decode(body: bytes, content_type: str) -> str:
    encoding = _detect_encoding(body, content_type)
    try:
        return body.decode(encoding, errors="replace")
    except LookupError:
        return body.decode("utf-8", errors="replace")


def _read_body(response: requests.Response, max_bytes: int) -> tuple[bytes, bool]:
    chunks: list[bytes] = []
    used = 0
    truncated = False
    for chunk in response.iter_content(chunk_size=65536):
        if not chunk:
            continue
        if used + len(chunk) > max_bytes:
            chunks.append(chunk[: max_bytes - used])
            used = max_bytes
            truncated = True
            break
        chunks.append(chunk)
        used += len(chunk)
    return b"".join(chunks), truncated


def _request(
    url: str,
    *,
    timeout: float = WEB_TIMEOUT,
    max_bytes: int = WEB_MAX_BYTES,
) -> WebResponse:
    if timeout <= 0:
        raise WebError("timeout должен быть больше нуля")
    if max_bytes <= 0:
        raise WebError("max_bytes должен быть больше нуля")
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": (
            "text/html,application/xhtml+xml,application/xml;q=0.9,"
            "text/plain;q=0.8,*/*;q=0.5"
        ),
        "Accept-Language": "ru,en;q=0.8",
    }
    current = url
    for _ in range(WEB_MAX_REDIRECTS + 1):
        current = validate_url(current)
        try:
            response = requests.get(
                current,
                headers=headers,
                timeout=timeout,
                allow_redirects=False,
                stream=True,
            )
        except requests.exceptions.RequestException as error:
            raise WebError(f"Сеть недоступна: {error}") from error
        try:
            if response.status_code in REDIRECT_CODES:
                location = response.headers.get("Location")
                if not location:
                    raise WebError(f"Редирект без Location: {current}")
                current = urljoin(current, location)
                continue
            try:
                body, truncated = _read_body(response, max_bytes)
            except requests.exceptions.RequestException as error:
                raise WebError(f"Не могу прочитать ответ: {error}") from error
            content_type = response.headers.get("Content-Type", "")
            return WebResponse(
                url=response.url or current,
                status=response.status_code,
                content_type=content_type,
                text=_decode(body, content_type),
                truncated=truncated,
            )
        finally:
            response.close()
    raise WebError(f"Слишком много редиректов (больше {WEB_MAX_REDIRECTS})")


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in BLOCKED_TAGS:
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        if tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_startendtag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        tag = tag.lower()
        if tag in BLOCKED_TAGS:
            return
        if not self.skip_depth and tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in BLOCKED_TAGS:
            if self.skip_depth:
                self.skip_depth -= 1
            return
        if self.skip_depth:
            return
        if tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip_depth:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    try:
        parser.feed(html)
        parser.close()
    except Exception as error:
        raise WebError(f"Не могу разобрать HTML: {error}") from error
    text = "".join(parser.parts)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _short(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def _unwrap_bing(link: str) -> str:
    parts = urlsplit(link)
    if not parts.hostname or not parts.hostname.endswith("bing.com"):
        return link
    if not parts.path.startswith("/ck/"):
        return link
    raw = parse_qs(parts.query).get("u", [""])[0]
    if not raw.startswith("a1"):
        return link
    data = raw[2:]
    data += "=" * (-len(data) % 4)
    try:
        target = base64.urlsafe_b64decode(data).decode("utf-8", "replace")
    except ValueError:
        return link
    if target.startswith(("http://", "https://")):
        return target
    return link


def _unwrap_ddg(link: str) -> str:
    if link.startswith("//"):
        link = "https:" + link
    parts = urlsplit(link)
    host = (parts.hostname or "").lower()
    if (host == "duckduckgo.com" or host.endswith(".duckduckgo.com")) and parts.path.startswith(
        "/l/"
    ):
        target = parse_qs(parts.query).get("uddg", [""])[0]
        if target.startswith(("http://", "https://")):
            return target
    return link


def _parse_bing_rss(xml: str, limit: int = SEARCH_LIMIT) -> list[SearchResult]:
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as error:
        raise WebError(f"Bing: невалидный RSS: {error}") from error
    results: list[SearchResult] = []
    for item in root.iter("item"):
        title = _one_line(item.findtext("title") or "")
        link = _unwrap_bing((item.findtext("link") or "").strip())
        snippet = _one_line(html_to_text(item.findtext("description") or ""))
        if not title or not link:
            continue
        results.append(
            SearchResult(title, link, _short(snippet, SNIPPET_LIMIT))
        )
        if len(results) >= limit:
            break
    return results


def _parse_google_news_rss(
    xml: str, limit: int = SEARCH_LIMIT
) -> list[SearchResult]:
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as error:
        raise WebError(f"Google News: невалидный RSS: {error}") from error
    results: list[SearchResult] = []
    for item in root.iter("item"):
        title = _one_line(item.findtext("title") or "")
        link = (item.findtext("link") or "").strip()
        snippet = _one_line(html_to_text(item.findtext("description") or ""))
        if not title or not link.startswith(("http://", "https://")):
            continue
        results.append(
            SearchResult(title, link, _short(snippet, SNIPPET_LIMIT))
        )
        if len(results) >= limit:
            break
    return results


VOID_TAGS = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}


class _SearchParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self.capture: str | None = None
        self.depth = 0
        self.parts: list[str] = []
        self.url = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = {key: value or "" for key, value in attrs}
        classes = set(attributes.get("class", "").split())
        if self.capture is not None:
            if tag not in VOID_TAGS:
                self.depth += 1
            return
        if tag == "a" and ({"result__a", "result-link"} & classes):
            self.capture = "title"
            self.depth = 1
            self.parts = []
            self.url = attributes.get("href", "")
        elif {"result__snippet", "result-snippet"} & classes:
            self.capture = "snippet"
            self.depth = 1
            self.parts = []

    def handle_endtag(self, tag: str) -> None:
        if self.capture is None:
            return
        self.depth -= 1
        if self.depth > 0:
            return
        text = _one_line("".join(self.parts))
        if self.capture == "title":
            self.results.append(
                {"title": text, "url": _unwrap_ddg(self.url), "snippet": ""}
            )
        elif self.results:
            self.results[-1]["snippet"] = text
        self.capture = None
        self.parts = []
        self.url = ""

    def handle_data(self, data: str) -> None:
        if self.capture is not None:
            self.parts.append(data)


def _parse_ddg_html(html: str, limit: int = SEARCH_LIMIT) -> list[SearchResult]:
    parser = _SearchParser()
    try:
        parser.feed(html)
        parser.close()
    except Exception as error:
        raise WebError(f"DuckDuckGo: не могу разобрать HTML: {error}") from error
    results: list[SearchResult] = []
    for item in parser.results:
        if not item["title"] or not item["url"]:
            continue
        results.append(
            SearchResult(
                item["title"],
                item["url"],
                _short(item["snippet"], SNIPPET_LIMIT),
            )
        )
        if len(results) >= limit:
            break
    return results


def _parse_marginalia_html(html: str, limit: int = SEARCH_LIMIT) -> list[SearchResult]:
    results: list[SearchResult] = []
    blocks = re.findall(
        r'<section[^>]*class="[^"]*search-result[^"]*"[^>]*>(.*?)</section>',
        html,
        re.S | re.I,
    )
    for block in blocks:
        title_match = re.search(
            r"<h2[^>]*>\s*<a[^>]*>(.*?)</a>", block, re.S | re.I
        )
        url_match = re.search(
            r'<div class="url">\s*<a[^>]*href="([^"]+)"', block, re.I
        )
        description_match = re.search(
            r'<p class="description">(.*?)</p>', block, re.S | re.I
        )
        if not title_match or not url_match:
            continue
        title = _one_line(
            html_module.unescape(re.sub(r"<[^>]+>", " ", title_match.group(1)))
        )
        snippet = ""
        if description_match:
            snippet = _one_line(
                html_module.unescape(
                    re.sub(r"<[^>]+>", " ", description_match.group(1))
                )
            )
        url = html_module.unescape(url_match.group(1)).strip()
        if not title or not url.startswith(("http://", "https://")):
            continue
        results.append(SearchResult(title, url, _short(snippet, SNIPPET_LIMIT)))
        if len(results) >= limit:
            break
    return results


def _search_bing(query: str, limit: int) -> list[SearchResult]:
    parameters = urlencode({"q": query, "format": "rss", "count": str(limit)})
    response = _request(f"https://www.bing.com/search?{parameters}")
    if response.status >= 400:
        raise WebError(f"HTTP {response.status}")
    content_type = response.content_type.lower()
    if "xml" not in content_type and "rss" not in content_type:
        raise WebError(f"неожиданный тип ответа: {content_type or 'без типа'}")
    return _parse_bing_rss(response.text, limit)


def _search_ddg(query: str, limit: int) -> list[SearchResult]:
    parameters = urlencode({"q": query})
    response = _request(f"https://html.duckduckgo.com/html/?{parameters}")
    if response.status >= 400:
        raise WebError(f"HTTP {response.status}")
    results = _parse_ddg_html(response.text, limit)
    if results:
        return results
    lowered = response.text.lower()
    if "anomaly" in lowered or "captcha" in lowered or "challenge" in lowered:
        raise WebError("требуется проверка (антибот)")
    return []


def _search_google_news(query: str, limit: int) -> list[SearchResult]:
    if _has_cyrillic(query):
        parameters = {"q": query, "hl": "ru", "gl": "RU", "ceid": "RU:ru"}
    else:
        parameters = {"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"}
    response = _request(f"{GOOGLE_NEWS_URL}?{urlencode(parameters)}")
    if response.status >= 400:
        raise WebError(f"HTTP {response.status}")
    return _parse_google_news_rss(response.text, limit)


def _search_marginalia(query: str, limit: int) -> list[SearchResult]:
    parameters = urlencode({"query": query})
    url = f"{MARGINALIA_URL}?{parameters}"
    for _ in range(3):
        response = _request(url)
        if response.status >= 400:
            raise WebError(f"HTTP {response.status}")
        lowered = response.text.lower()
        if "wait for a moment" not in lowered and "barraged by queries" not in lowered:
            return _parse_marginalia_html(response.text, limit)
        match = re.search(r'href="([^"]*sst=[^"]+)"', response.text)
        if not match:
            raise WebError("страница ожидания без ссылки для продолжения")
        url = urljoin(response.url, html_module.unescape(match.group(1)))
    raise WebError("страница ожидания не пустила к результатам")


def _has_cyrillic(text: str) -> bool:
    return re.search(r"[а-яё]", text.lower()) is not None


def _news_like(query: str) -> bool:
    words = set(re.findall(r"[0-9a-zа-яё_]+", query.lower()))
    return bool(words & NEWS_WORDS)


def _query_terms(query: str) -> list[str]:
    words = re.findall(r"[0-9a-zа-яё_]+", query.lower())
    terms: list[str] = []
    for word in words:
        if len(word) < 2 or word in STOPWORDS or word in terms:
            continue
        terms.append(word)
    return terms


def _relevant(query: str, results: list[SearchResult]) -> bool:
    terms = _query_terms(query)
    if not terms:
        return True
    if len(terms) <= 3:
        needed = len(terms)
    else:
        needed = math.ceil(0.75 * len(terms))
    for result in results:
        haystack = f"{result.title} {result.url} {result.snippet}".lower()
        hits = sum(1 for term in terms if term in haystack)
        if hits >= needed:
            return True
    return False


def _relevant_anywhere(query: str, results: list[SearchResult]) -> bool:
    terms = _query_terms(query)
    if not terms:
        return True
    text = " ".join(
        f"{result.title} {result.url} {result.snippet}" for result in results
    ).lower()
    return all(term in text for term in terms)


def search_web(query: str, limit: int = SEARCH_LIMIT) -> list[SearchResult]:
    if not isinstance(query, str) or not query.strip():
        raise WebError("query должен быть непустой строкой")
    try:
        limit = int(limit)
    except (TypeError, ValueError) as error:
        raise WebError("limit должен быть целым числом") from error
    if limit < 1:
        raise WebError("limit должен быть >= 1")
    limit = min(limit, MAX_SEARCH_RESULTS)
    cleaned = query.strip()
    errors: list[str] = []
    engines = [
        ("Bing", _search_bing, _relevant),
        ("DuckDuckGo", _search_ddg, _relevant),
    ]
    if _news_like(cleaned):
        engines.append(("Google News", _search_google_news, _relevant_anywhere))
    engines.append(("Marginalia", _search_marginalia, _relevant))
    if _has_cyrillic(cleaned) and not _news_like(cleaned):
        engines.append(("Google News", _search_google_news, _relevant_anywhere))
    for name, engine, check in engines:
        try:
            results = engine(cleaned, limit)
        except WebError as error:
            errors.append(f"{name}: {error}")
            continue
        if not results:
            errors.append(f"{name}: нет результатов")
            continue
        if not check(cleaned, results):
            errors.append(f"{name}: результаты не по запросу")
            continue
        return results[:limit]
    raise WebError("Поиск не удался. " + "; ".join(errors))


def format_results(query: str, results: list[SearchResult]) -> str:
    if not results:
        return f"Поиск «{query}»: нет результатов."
    lines = [f"Результаты поиска «{query}»:"]
    for number, result in enumerate(results, 1):
        lines.append(f"{number}. {result.title}")
        lines.append(f"   {result.url}")
        snippet = _short(_one_line(result.snippet), SNIPPET_LIMIT)
        if snippet:
            lines.append(f"   {snippet}")
    return truncate_output("\n".join(lines), SEARCH_OUTPUT_LIMIT)


def _is_html(content_type: str) -> bool:
    kind = content_type.split(";")[0].strip().lower()
    return kind in {"text/html", "application/xhtml+xml"}


def _is_text(content_type: str) -> bool:
    kind = content_type.split(";")[0].strip().lower()
    if not kind:
        return True
    if kind.startswith("text/"):
        return True
    return "json" in kind or "xml" in kind


def fetch_page(url: str, limit: int = PAGE_TEXT_LIMIT) -> str:
    if limit <= 0:
        raise WebError("limit должен быть больше нуля")
    response = _request(url)
    if response.status >= 400:
        raise WebError(f"Страница вернула HTTP {response.status}")
    content_type = response.content_type
    if _is_html(content_type):
        text = html_to_text(response.text)
    elif _is_text(content_type):
        text = response.text
        if "\x00" in text[:2000]:
            raise WebError(
                f"Двоичный ответ вместо текста: {content_type or 'без типа'}"
            )
    else:
        media = content_type.split(";")[0].strip() or "неизвестный тип"
        raise WebError(f"Не текстовый формат: {media}")
    text = text.strip()
    if not text:
        text = "(пусто)"
    header = f"URL: {response.url}\nТип: {content_type or 'неизвестен'}\n\n"
    note = ""
    if response.truncated:
        note = "\n\n[...загрузка обрезана по лимиту 2 МБ...]"
    body = truncate_output(text, max(200, limit - len(header) - len(note)))
    return f"{header}{body}{note}"
