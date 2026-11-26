from __future__ import annotations

import argparse

from mico.web import (
    WebError,
    _search_bing,
    _search_ddg,
    _search_google_news,
    _search_marginalia,
    fetch_page,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Проверка интернет-поиска mico.")
    parser.add_argument("query", nargs="?", default="python asyncio gather")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--page", help="проверить только эту страницу")
    args = parser.parse_args()

    first_url = args.page
    if not args.page:
        print(f"Запрос: {args.query}")
        engines = (
            ("Bing", _search_bing),
            ("DuckDuckGo", _search_ddg),
            ("Google News", _search_google_news),
            ("Marginalia", _search_marginalia),
        )
        for name, engine in engines:
            try:
                results = engine(args.query, args.limit)
            except WebError as error:
                print(f"{name}: ошибка: {error}")
                continue
            print(f"{name}: {len(results)} результатов")
            for number, result in enumerate(results, 1):
                print(f"  {number}. {result.title}")
                print(f"     {result.url}")
                if first_url is None:
                    first_url = result.url
        if first_url is None:
            print("Обе поисковые системы не дали результатов.")
            return 1

    print()
    print(f"Страница: {first_url}")
    try:
        page = fetch_page(first_url)
    except WebError as error:
        print(f"Ошибка: {error}")
        return 1
    print(page[:2000])
    if len(page) > 2000:
        print("...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
