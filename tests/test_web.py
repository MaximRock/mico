from __future__ import annotations

import socket
import unittest
from pathlib import Path
from unittest.mock import patch

import requests

from mico.web import (
    SEARCH_OUTPUT_LIMIT,
    SearchResult,
    WebError,
    WebResponse,
    _has_cyrillic,
    _news_like,
    _parse_bing_rss,
    _parse_ddg_html,
    _parse_google_news_rss,
    _parse_marginalia_html,
    _query_terms,
    _relevant,
    _relevant_anywhere,
    _request,
    _search_google_news,
    _search_marginalia,
    fetch_page,
    format_results,
    html_to_text,
    search_web,
    validate_url,
)

FIXTURES = Path(__file__).parent / "fixtures" / "web"
BING_XML = (FIXTURES / "bing.xml").read_text(encoding="utf-8")
DDG_HTML = (FIXTURES / "ddg.html").read_text(encoding="utf-8")
MARGINALIA_HTML = (FIXTURES / "marginalia.html").read_text(encoding="utf-8")
MARGINALIA_WAIT = (FIXTURES / "marginalia_wait.html").read_text(encoding="utf-8")
GOOGLE_NEWS_XML = (FIXTURES / "google_news.xml").read_text(encoding="utf-8")


def _addrs(*ips: str) -> list[tuple]:
    result = []
    for ip in ips:
        if ":" in ip:
            result.append(
                (socket.AF_INET6, socket.SOCK_STREAM, 6, "", (ip, 443, 0, 0))
            )
        else:
            result.append((socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 443)))
    return result


class FakeResponse:
    def __init__(
        self,
        status_code: int = 200,
        headers: dict | None = None,
        chunks: tuple[bytes, ...] = (),
        url: str = "https://example.com/",
    ) -> None:
        self.status_code = status_code
        self.headers = headers or {}
        self.chunks = chunks
        self.url = url
        self.closed = False

    def iter_content(self, chunk_size: int = 65536):
        for chunk in self.chunks:
            yield chunk

    def close(self) -> None:
        self.closed = True


class TestValidateUrl(unittest.TestCase):
    def test_public_url_allowed(self):
        with patch(
            "mico.web.socket.getaddrinfo",
            return_value=_addrs("93.184.216.34"),
        ):
            self.assertEqual(
                validate_url("https://example.com/page?q=1"),
                "https://example.com/page?q=1",
            )

    def test_only_http_and_https(self):
        for url in (
            "file:///etc/passwd",
            "ftp://example.com/",
            "javascript:alert(1)",
            "//example.com/path",
        ):
            with self.subTest(url=url):
                with self.assertRaisesRegex(WebError, "http и https"):
                    validate_url(url)

    def test_credentials_rejected(self):
        with self.assertRaisesRegex(WebError, "логином"):
            validate_url("https://user:pass@example.com/")

    def test_localhost_rejected(self):
        for url in (
            "http://localhost/",
            "http://LOCALHOST./",
            "http://api.localhost/",
        ):
            with self.subTest(url=url):
                with self.assertRaisesRegex(WebError, "локальный"):
                    validate_url(url)

    def test_private_and_special_literals_rejected(self):
        for url in (
            "http://127.0.0.1/",
            "http://10.1.2.3/",
            "http://192.168.1.1/",
            "http://172.16.0.1/",
            "http://169.254.169.254/latest",
            "http://[::1]/",
            "http://0.0.0.0/",
        ):
            with self.subTest(url=url):
                with self.assertRaisesRegex(WebError, "внутренний"):
                    validate_url(url)

    def test_hostname_resolving_to_private_rejected(self):
        with patch(
            "mico.web.socket.getaddrinfo",
            return_value=_addrs("127.0.0.1"),
        ):
            with self.assertRaisesRegex(WebError, "внутренний"):
                validate_url("https://internal.example/")

    def test_dns_failure(self):
        with patch(
            "mico.web.socket.getaddrinfo",
            side_effect=socket.gaierror("fail"),
        ):
            with self.assertRaisesRegex(WebError, "разрешить"):
                validate_url("https://missing.example/")

    def test_mixed_addresses_rejected(self):
        with patch(
            "mico.web.socket.getaddrinfo",
            return_value=_addrs("93.184.216.34", "10.0.0.5"),
        ):
            with self.assertRaisesRegex(WebError, "внутренний"):
                validate_url("https://mixed.example/")

    def test_empty_url_rejected(self):
        with self.assertRaises(WebError):
            validate_url("   ")


class TestRequest(unittest.TestCase):
    def test_follows_redirect(self):
        redirect = FakeResponse(302, {"Location": "https://example.com/final"})
        final = FakeResponse(
            200,
            {"Content-Type": "text/plain; charset=utf-8"},
            (b"ok",),
            url="https://example.com/final",
        )
        with (
            patch(
                "mico.web.socket.getaddrinfo",
                return_value=_addrs("93.184.216.34"),
            ),
            patch(
                "mico.web.requests.get",
                side_effect=[redirect, final],
            ) as get,
        ):
            response = _request("https://example.com/start")
        self.assertEqual(response.text, "ok")
        self.assertEqual(response.url, "https://example.com/final")
        self.assertEqual(response.status, 200)
        self.assertTrue(redirect.closed)
        self.assertTrue(final.closed)
        self.assertEqual(get.call_count, 2)

    def test_redirect_to_private_rejected(self):
        redirect = FakeResponse(302, {"Location": "http://127.0.0.1/secret"})
        with (
            patch(
                "mico.web.socket.getaddrinfo",
                return_value=_addrs("93.184.216.34"),
            ),
            patch("mico.web.requests.get", return_value=redirect),
        ):
            with self.assertRaisesRegex(WebError, "внутренний"):
                _request("https://example.com/")
        self.assertTrue(redirect.closed)

    def test_redirect_to_file_rejected(self):
        redirect = FakeResponse(302, {"Location": "file:///etc/passwd"})
        with (
            patch(
                "mico.web.socket.getaddrinfo",
                return_value=_addrs("93.184.216.34"),
            ),
            patch("mico.web.requests.get", return_value=redirect),
        ):
            with self.assertRaisesRegex(WebError, "http и https"):
                _request("https://example.com/")

    def test_redirect_limit(self):
        redirects = [
            FakeResponse(302, {"Location": f"https://example.com/{number}"})
            for number in range(10)
        ]
        with (
            patch(
                "mico.web.socket.getaddrinfo",
                return_value=_addrs("93.184.216.34"),
            ),
            patch("mico.web.requests.get", side_effect=redirects),
        ):
            with self.assertRaisesRegex(WebError, "Слишком много"):
                _request("https://example.com/")

    def test_redirect_without_location(self):
        redirect = FakeResponse(302)
        with (
            patch(
                "mico.web.socket.getaddrinfo",
                return_value=_addrs("93.184.216.34"),
            ),
            patch("mico.web.requests.get", return_value=redirect),
        ):
            with self.assertRaisesRegex(WebError, "Location"):
                _request("https://example.com/")

    def test_body_is_truncated(self):
        body = b"0123456789" * 10
        final = FakeResponse(
            200,
            {"Content-Type": "text/plain; charset=utf-8"},
            (body,),
        )
        with (
            patch(
                "mico.web.socket.getaddrinfo",
                return_value=_addrs("93.184.216.34"),
            ),
            patch("mico.web.requests.get", return_value=final),
        ):
            response = _request("https://example.com/", max_bytes=25)
        self.assertTrue(response.truncated)
        self.assertEqual(response.text, "0123456789012345678901234")

    def test_header_charset_is_used(self):
        final = FakeResponse(
            200,
            {"Content-Type": "text/plain; charset=windows-1251"},
            ("Привет".encode("cp1251"),),
        )
        with (
            patch(
                "mico.web.socket.getaddrinfo",
                return_value=_addrs("93.184.216.34"),
            ),
            patch("mico.web.requests.get", return_value=final),
        ):
            response = _request("https://example.com/")
        self.assertEqual(response.text, "Привет")
        self.assertFalse(response.truncated)

    def test_meta_charset_is_used(self):
        page = '<html><head><meta charset="windows-1251"></head><body>Привет</body></html>'
        final = FakeResponse(
            200,
            {"Content-Type": "text/html"},
            (page.encode("cp1251"),),
        )
        with (
            patch(
                "mico.web.socket.getaddrinfo",
                return_value=_addrs("93.184.216.34"),
            ),
            patch("mico.web.requests.get", return_value=final),
        ):
            response = _request("https://example.com/")
        self.assertIn("Привет", response.text)

    def test_network_error(self):
        with (
            patch(
                "mico.web.socket.getaddrinfo",
                return_value=_addrs("93.184.216.34"),
            ),
            patch(
                "mico.web.requests.get",
                side_effect=requests.exceptions.ConnectionError("boom"),
            ),
        ):
            with self.assertRaisesRegex(WebError, "Сеть недоступна"):
                _request("https://example.com/")


class TestHtmlToText(unittest.TestCase):
    def setUp(self):
        self.text = html_to_text((FIXTURES / "page.html").read_text(encoding="utf-8"))

    def test_keeps_article_text(self):
        self.assertIn("Пример статьи", self.text)
        self.assertIn("Первый абзац с & и «кавычками».", self.text)
        self.assertIn("Второй абзац: важное слово.", self.text)
        self.assertIn("Пункт один", self.text)
        self.assertIn("Пункт два", self.text)

    def test_removes_scripts_and_styles(self):
        self.assertNotIn("не должно попасть", self.text)
        self.assertNotIn("display: none", self.text)

    def test_removes_page_chrome(self):
        self.assertNotIn("Шапка сайта", self.text)
        self.assertNotIn("Главная", self.text)
        self.assertNotIn("Боковая панель", self.text)
        self.assertNotIn("Подвал сайта", self.text)

    def test_collapses_whitespace(self):
        self.assertNotIn("  ", self.text)
        self.assertNotIn("\n\n\n", self.text)

    def test_empty_html(self):
        self.assertEqual(html_to_text(""), "")
        self.assertEqual(html_to_text("   \n  "), "")

    def test_entities_decoded(self):
        self.assertEqual(html_to_text("<p>&amp; &lt; &gt; &#1055;</p>"), "& < > П")


class TestBingParser(unittest.TestCase):
    def test_parses_items(self):
        results = _parse_bing_rss(BING_XML)
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0].title, "asyncio — Asynchronous I/O")
        self.assertEqual(
            results[0].url, "https://docs.python.org/3/library/asyncio.html"
        )
        self.assertEqual(results[2].title, "asyncio.gather documentation")

    def test_unwraps_tracking_link(self):
        results = _parse_bing_rss(BING_XML)
        self.assertEqual(results[1].url, "https://example.com/page")

    def test_strips_html_from_snippet(self):
        results = _parse_bing_rss(BING_XML)
        self.assertIn("«асинхронный ввод-вывод»", results[0].snippet)
        self.assertNotIn("<b>", results[0].snippet)
        self.assertNotIn("\n", results[0].snippet)

    def test_limit(self):
        self.assertEqual(len(_parse_bing_rss(BING_XML, 2)), 2)
        self.assertEqual(len(_parse_bing_rss(BING_XML, 10)), 3)

    def test_invalid_xml(self):
        with self.assertRaisesRegex(WebError, "невалидный RSS"):
            _parse_bing_rss("<rss><broken>")


class TestGoogleNewsParser(unittest.TestCase):
    def test_parses_items(self):
        results = _parse_google_news_rss(GOOGLE_NEWS_XML)
        self.assertEqual(len(results), 2)
        self.assertEqual(
            results[0].title, "Погода в Москве: снег и сильный ветер"
        )
        self.assertEqual(
            results[0].url, "https://news.google.com/rss/articles/abc"
        )
        self.assertIn("mos.ru", results[0].snippet)
        self.assertNotIn("<a", results[0].snippet)
        self.assertNotIn("\n", results[0].snippet)

    def test_skips_items_without_link(self):
        titles = [result.title for result in _parse_google_news_rss(GOOGLE_NEWS_XML)]
        self.assertNotIn("Без ссылки", titles)

    def test_limit(self):
        self.assertEqual(len(_parse_google_news_rss(GOOGLE_NEWS_XML, 1)), 1)

    def test_invalid_xml(self):
        with self.assertRaisesRegex(WebError, "невалидный RSS"):
            _parse_google_news_rss("<rss><broken>")


class TestGoogleNewsSearch(unittest.TestCase):
    def test_cyrillic_uses_russian_locale(self):
        calls = []

        def fake_request(url, **kwargs):
            calls.append(url)
            return WebResponse(
                url, 200, "application/xml", GOOGLE_NEWS_XML, False
            )

        with patch("mico.web._request", side_effect=fake_request):
            results = _search_google_news("погода в Москве", 5)

        self.assertEqual(len(results), 2)
        self.assertIn("hl=ru", calls[0])
        self.assertIn("gl=RU", calls[0])
        self.assertIn("ceid=RU%3Aru", calls[0])

    def test_latin_uses_english_locale(self):
        calls = []

        def fake_request(url, **kwargs):
            calls.append(url)
            return WebResponse(
                url, 200, "application/xml", GOOGLE_NEWS_XML, False
            )

        with patch("mico.web._request", side_effect=fake_request):
            _search_google_news("latest news", 5)

        self.assertIn("hl=en-US", calls[0])
        self.assertIn("ceid=US%3Aen", calls[0])

    def test_http_error(self):
        with patch(
            "mico.web._request",
            return_value=WebResponse(
                "https://news.google.com/rss/search",
                500,
                "text/html",
                "error",
                False,
            ),
        ):
            with self.assertRaisesRegex(WebError, "HTTP 500"):
                _search_google_news("news", 5)


class TestDdgParser(unittest.TestCase):
    def test_parses_both_markups(self):
        results = _parse_ddg_html(DDG_HTML)
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0].title, "asyncio — Задачи")
        self.assertEqual(
            results[0].url,
            "https://docs.python.org/3/library/asyncio-task.html",
        )
        self.assertEqual(results[1].url, "https://realpython.com/async-io-python/")
        self.assertEqual(results[2].title, "Lite result")
        self.assertEqual(results[2].url, "https://example.com/lite")

    def test_snippets(self):
        results = _parse_ddg_html(DDG_HTML)
        self.assertEqual(results[0].snippet, "Корутины и задачи в asyncio.")
        self.assertEqual(results[2].snippet, "Snippet from lite.")

    def test_limit(self):
        self.assertEqual(len(_parse_ddg_html(DDG_HTML, 1)), 1)

    def test_protocol_relative_without_uddg(self):
        html = '<a class="result__a" href="//example.com/x">X</a>'
        results = _parse_ddg_html(html)
        self.assertEqual(results[0].url, "https://example.com/x")

    def test_challenge_returns_nothing(self):
        html = "<html><body>anomaly detected, captcha</body></html>"
        self.assertEqual(_parse_ddg_html(html), [])


class TestMarginaliaParser(unittest.TestCase):
    def test_parses_results(self):
        results = _parse_marginalia_html(MARGINALIA_HTML)
        self.assertEqual(len(results), 2)
        self.assertEqual(
            results[0].title, "Coroutines and tasks — Python documentation"
        )
        self.assertEqual(
            results[0].url,
            "https://docs.python.org/3/library/asyncio-task.html",
        )
        self.assertIn("asyncio.gather", results[0].snippet)

    def test_unescapes_tags_and_entities(self):
        results = _parse_marginalia_html(MARGINALIA_HTML)
        self.assertEqual(results[1].title, "Example page")
        self.assertEqual(results[1].url, "https://example.com/page?id=1")
        self.assertIn("& entity", results[1].snippet)

    def test_skips_incomplete_blocks(self):
        self.assertEqual(len(_parse_marginalia_html(MARGINALIA_HTML, 1)), 1)

    def test_empty_page(self):
        self.assertEqual(_parse_marginalia_html("<html></html>"), [])


class TestMarginaliaSearch(unittest.TestCase):
    def test_follows_wait_link(self):
        calls = []

        def fake_request(url, **kwargs):
            calls.append(url)
            if len(calls) == 1:
                return WebResponse(url, 200, "text/html", MARGINALIA_WAIT, False)
            return WebResponse(url, 200, "text/html", MARGINALIA_HTML, False)

        with patch("mico.web._request", side_effect=fake_request):
            results = _search_marginalia("asyncio", 5)

        self.assertEqual(len(results), 2)
        self.assertEqual(len(calls), 2)
        self.assertIn("sst=S-abc", calls[1])

    def test_retries_wait_page(self):
        calls = []

        def fake_request(url, **kwargs):
            calls.append(url)
            if len(calls) < 3:
                return WebResponse(url, 200, "text/html", MARGINALIA_WAIT, False)
            return WebResponse(url, 200, "text/html", MARGINALIA_HTML, False)

        with patch("mico.web._request", side_effect=fake_request):
            results = _search_marginalia("asyncio", 5)

        self.assertEqual(len(results), 2)
        self.assertEqual(len(calls), 3)

    def test_wait_page_never_opens(self):
        with patch(
            "mico.web._request",
            return_value=WebResponse(
                "https://old-search.marginalia.nu/search",
                200,
                "text/html",
                MARGINALIA_WAIT,
                False,
            ),
        ):
            with self.assertRaisesRegex(WebError, "ожидания"):
                _search_marginalia("asyncio", 5)

    def test_wait_page_without_link(self):
        with patch(
            "mico.web._request",
            return_value=WebResponse(
                "https://old-search.marginalia.nu/search",
                200,
                "text/html",
                "<h1>Wait For A Moment</h1>",
                False,
            ),
        ):
            with self.assertRaisesRegex(WebError, "ожидания"):
                _search_marginalia("asyncio", 5)

    def test_http_error(self):
        with patch(
            "mico.web._request",
            return_value=WebResponse(
                "https://old-search.marginalia.nu/search",
                429,
                "text/html",
                "slow down",
                False,
            ),
        ):
            with self.assertRaisesRegex(WebError, "HTTP 429"):
                _search_marginalia("asyncio", 5)


class TestRelevance(unittest.TestCase):
    def make(self, title: str, snippet: str = "") -> SearchResult:
        return SearchResult(title, "https://example.com/", snippet)

    def test_matching_results_are_relevant(self):
        results = [self.make("Weather in Moscow")]
        self.assertTrue(_relevant("weather in Moscow", results))

    def test_poisoned_results_are_rejected(self):
        results = [self.make("Источник бесперебойного питания"), self.make("Авто.ру")]
        self.assertFalse(_relevant("Qwen3 tool calling", results))

    def test_partial_three_word_match_is_rejected(self):
        results = [self.make("Welcome to Python.org")]
        self.assertFalse(_relevant("python asyncio gather", results))

    def test_two_word_match_is_required(self):
        results = [self.make("Capital Group — недвижимость")]
        self.assertFalse(_relevant("capital of France", results))

    def test_two_word_full_match_is_relevant(self):
        results = [self.make("Capital of France — Wikipedia")]
        self.assertTrue(_relevant("capital of France", results))

    def test_query_without_terms_is_relevant(self):
        self.assertTrue(_relevant("как это", [self.make("что угодно")]))

    def test_english_stopwords_are_ignored(self):
        self.assertEqual(_query_terms("how to cook pasta"), ["cook", "pasta"])
        results = [self.make("COOK frozen meals", "how to cook")]
        self.assertFalse(_relevant("how to cook pasta", results))

    def test_russian_stopwords_are_ignored(self):
        self.assertEqual(_query_terms("погода в Москве"), ["погода", "москве"])
        results = [self.make("Погода в Москве")]
        self.assertTrue(_relevant("погода в Москве", results))

    def test_news_relevance_can_span_results(self):
        results = [
            self.make("Record snowfall hits Moscow"),
            self.make("How to better forecast extreme weather"),
        ]
        self.assertFalse(_relevant("weather in Moscow", results))
        self.assertTrue(_relevant_anywhere("weather in Moscow", results))

    def test_news_relevance_needs_every_term(self):
        results = [self.make("Record snowfall hits Moscow")]
        self.assertFalse(_relevant_anywhere("weather in Moscow", results))

    def test_has_cyrillic(self):
        self.assertTrue(_has_cyrillic("погода в Москве"))
        self.assertFalse(_has_cyrillic("weather in Moscow"))

    def test_news_like(self):
        self.assertTrue(_news_like("latest news"))
        self.assertTrue(_news_like("последние новости"))
        self.assertTrue(_news_like("weather in Moscow"))
        self.assertFalse(_news_like("latest python version"))

    def test_long_query_allows_one_missing_term(self):
        results = [self.make("Python asyncio gather timeout example")]
        self.assertTrue(
            _relevant("python asyncio gather timeout", results)
        )
        results = [self.make("Python asyncio example")]
        self.assertFalse(
            _relevant("python asyncio gather timeout", results)
        )


class TestSearchWeb(unittest.TestCase):
    def test_bing_is_primary(self):
        calls = []

        def fake_request(url, **kwargs):
            calls.append(url)
            return WebResponse(url, 200, "text/xml", BING_XML, False)

        with patch("mico.web._request", side_effect=fake_request):
            results = search_web("asyncio", 3)

        self.assertEqual(len(results), 3)
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0].startswith("https://www.bing.com/"))
        self.assertIn("format=rss", calls[0])

    def test_falls_back_to_ddg(self):
        calls = []

        def fake_request(url, **kwargs):
            calls.append(url)
            if "bing.com" in url:
                return WebResponse(url, 200, "text/html", "<html>captcha</html>", False)
            return WebResponse(url, 200, "text/html", DDG_HTML, False)

        with patch("mico.web._request", side_effect=fake_request):
            results = search_web("asyncio")

        self.assertEqual(len(results), 3)
        self.assertEqual(len(calls), 2)
        self.assertIn("duckduckgo.com", calls[1])

    def test_all_engines_fail(self):
        def fake_request(url, **kwargs):
            return WebResponse(url, 500, "text/html", "error", False)

        with patch("mico.web._request", side_effect=fake_request):
            with self.assertRaises(WebError) as raised:
                search_web("asyncio")
        message = str(raised.exception)
        self.assertIn("Bing", message)
        self.assertIn("DuckDuckGo", message)
        self.assertIn("Marginalia", message)

    def test_falls_back_to_marginalia(self):
        def fake_request(url, **kwargs):
            if "bing.com" in url:
                return WebResponse(
                    url,
                    200,
                    "text/xml",
                    "<rss><channel><item><title>UPS</title>"
                    "<link>https://example.com/ups</link></item></channel></rss>",
                    False,
                )
            if "duckduckgo.com" in url:
                return WebResponse(url, 200, "text/html", "<html>captcha</html>", False)
            return WebResponse(url, 200, "text/html", MARGINALIA_HTML, False)

        with patch("mico.web._request", side_effect=fake_request):
            results = search_web("asyncio", 5)

        self.assertEqual(len(results), 2)
        self.assertIn("docs.python.org", results[0].url)

    def test_cyrillic_falls_back_to_google_news(self):
        news = [SearchResult("Погода в Москве", "https://example.com", "")]
        with (
            patch("mico.web._search_bing", return_value=[]),
            patch("mico.web._search_ddg", side_effect=WebError("антибот")),
            patch("mico.web._search_marginalia", return_value=[]),
            patch("mico.web._search_google_news", return_value=news) as google,
        ):
            results = search_web("погода в Москве", 5)

        self.assertEqual(results, news)
        google.assert_called_once()

    def test_news_query_uses_google_news_before_marginalia(self):
        news = [SearchResult("Latest news", "https://example.com", "")]
        with (
            patch("mico.web._search_bing", return_value=[]),
            patch("mico.web._search_ddg", side_effect=WebError("антибот")),
            patch("mico.web._search_marginalia") as marginalia,
            patch("mico.web._search_google_news", return_value=news) as google,
        ):
            results = search_web("latest news", 5)

        self.assertEqual(results, news)
        google.assert_called_once()
        marginalia.assert_not_called()

    def test_cyrillic_all_engines_fail(self):
        with (
            patch("mico.web._search_bing", return_value=[]),
            patch("mico.web._search_ddg", side_effect=WebError("антибот")),
            patch("mico.web._search_marginalia", return_value=[]),
            patch("mico.web._search_google_news", side_effect=WebError("HTTP 500")),
        ):
            with self.assertRaises(WebError) as raised:
                search_web("погода в Москве", 5)

        self.assertIn("Google News", str(raised.exception))

    def test_limit_is_capped(self):
        many = [
            SearchResult("asyncio result", "https://example.com", "")
            for _ in range(20)
        ]
        with patch("mico.web._search_bing", return_value=many):
            results = search_web("asyncio", 50)
        self.assertEqual(len(results), 8)

    def test_empty_query(self):
        for query in ("", "   "):
            with self.subTest(query=query):
                with self.assertRaisesRegex(WebError, "query"):
                    search_web(query)

    def test_bad_limit(self):
        with self.assertRaisesRegex(WebError, "limit"):
            search_web("asyncio", 0)


class TestFormatResults(unittest.TestCase):
    def test_formats_title_url_snippet(self):
        text = format_results(
            "asyncio",
            [
                SearchResult(
                    "asyncio — Asynchronous I/O",
                    "https://docs.python.org/3/library/asyncio.html",
                    "Корутины и задачи.",
                )
            ],
        )
        self.assertIn("asyncio", text)
        self.assertIn("https://docs.python.org/3/library/asyncio.html", text)
        self.assertIn("Корутины и задачи.", text)

    def test_long_snippet_is_shortened(self):
        text = format_results(
            "q", [SearchResult("t", "https://example.com", "x" * 1000)]
        )
        self.assertIn("…", text)
        self.assertNotIn("x" * 500, text)

    def test_output_is_bounded(self):
        results = [
            SearchResult("t" * 100, "https://example.com/" + str(number), "y" * 1000)
            for number in range(8)
        ]
        text = format_results("q", results)
        self.assertLessEqual(len(text), SEARCH_OUTPUT_LIMIT)

    def test_empty_results(self):
        self.assertIn("нет результатов", format_results("q", []))


class TestFetchPage(unittest.TestCase):
    def fetch(self, response: WebResponse, limit: int = 6000) -> str:
        with patch("mico.web._request", return_value=response):
            return fetch_page("https://example.com/", limit)

    def test_html_is_converted_to_text(self):
        page = "<html><body><h1>Заголовок</h1><p>Текст статьи.</p></body></html>"
        result = self.fetch(
            WebResponse(
                "https://example.com/final",
                200,
                "text/html; charset=utf-8",
                page,
                False,
            )
        )
        self.assertIn("URL: https://example.com/final", result)
        self.assertIn("Заголовок", result)
        self.assertIn("Текст статьи.", result)
        self.assertNotIn("<h1>", result)

    def test_plain_text_and_json_are_returned_as_is(self):
        for content_type, body in (
            ("text/plain; charset=utf-8", "простой текст"),
            ("application/json", '{"key": "value"}'),
            ("application/xml", "<root>value</root>"),
        ):
            with self.subTest(content_type=content_type):
                result = self.fetch(
                    WebResponse("https://example.com/", 200, content_type, body, False)
                )
                self.assertIn(body, result)

    def test_binary_formats_are_rejected(self):
        for content_type in ("application/pdf", "image/png", "application/zip"):
            with self.subTest(content_type=content_type):
                with self.assertRaisesRegex(WebError, "Не текстовый формат"):
                    self.fetch(
                        WebResponse(
                            "https://example.com/", 200, content_type, "data", False
                        )
                    )

    def test_http_error(self):
        with self.assertRaisesRegex(WebError, "HTTP 404"):
            self.fetch(
                WebResponse("https://example.com/", 404, "text/html", "нет", False)
            )

    def test_empty_page(self):
        result = self.fetch(
            WebResponse("https://example.com/", 200, "text/html", "<html></html>", False)
        )
        self.assertIn("(пусто)", result)

    def test_long_page_is_truncated(self):
        result = self.fetch(
            WebResponse("https://example.com/", 200, "text/plain", "x" * 20000, False),
            limit=1000,
        )
        self.assertIn("[...обрезано", result)
        self.assertLessEqual(len(result), 1100)

    def test_size_limit_note(self):
        result = self.fetch(
            WebResponse("https://example.com/", 200, "text/plain", "текст", True)
        )
        self.assertIn("обрезана по лимиту", result)

    def test_binary_body_without_content_type(self):
        with self.assertRaisesRegex(WebError, "Двоичный"):
            self.fetch(
                WebResponse(
                    "https://example.com/", 200, "", "текст\x00бинарный", False
                )
            )


if __name__ == "__main__":
    unittest.main()
