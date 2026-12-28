"""Phase 4 validation: URL validation, fallback simulation, live search & @tool check."""

from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import settings
from src.tools.web_tool import (
    _classify_source_domain,
    _normalize_results,
    _validate_http_url,
    search_web,
    web_search_tool,
)


def main() -> None:
    print("=== 1. Active Configuration ===")
    print(f"Configured default provider : {settings.web_provider}")
    print(f"Tavily API key set          : {bool(settings.tavily_api_key.strip())}")
    print(f"Default max_web_results     : {settings.max_web_results}")

    print("\n=== 2. Offline Unit Checks (URL Filter, Deduplication, Source Tiers) ===")
    assert _validate_http_url("javascript:alert(1)") is None
    assert _validate_http_url("file:///etc/passwd") is None
    assert _validate_http_url("not-a-url") is None
    valid_url, valid_domain = _validate_http_url("https://www.environment.ec.europa.eu/topics/waste_en")
    assert valid_url.startswith("https://") and valid_domain == "environment.ec.europa.eu"

    assert _classify_source_domain("environment.ec.europa.eu") == "official_institution"
    assert _classify_source_domain("unep.org") == "official_institution"
    assert _classify_source_domain("ellenmacarthurfoundation.org") == "academic_or_org"
    assert _classify_source_domain("exampleblog.com") == "general_web"

    raw_mock = [
        {"title": "EU Page", "url": "https://environment.ec.europa.eu/textiles", "snippet": "Official EU page."},
        {"title": "EU Page Duplicate", "url": "https://environment.ec.europa.eu/textiles/", "snippet": "Duplicate."},
        {"title": "Bad Scheme", "url": "javascript:void(0)", "snippet": "Unsafe."},
        {"title": "General Site", "url": "https://example.com/news", "snippet": "General web article."},
    ]
    cleaned = _normalize_results(raw_mock, provider="mock")
    assert len(cleaned) == 2, f"Expected 2 clean unique results, got {len(cleaned)}"
    assert cleaned[0]["source_tier"] == "official_institution"
    assert cleaned[1]["source_tier"] == "general_web"
    print("  [OK] URL validation, scheme blocking, deduplication & domain tiers passed.")

    print("\n=== 3. Empty Query Guardrail ===")
    empty_res = search_web("   ")
    assert not empty_res["ok"] and empty_res["error"] == "Query cannot be empty."
    print("  [OK] Empty query rejected cleanly without network call.")

    print("\n=== 4. Simulated Tavily -> DDGS Automatic Fallback ===")
    with (
        patch("src.tools.web_tool._search_tavily", side_effect=RuntimeError("HTTP 429 quota exceeded")),
        patch(
            "src.tools.web_tool._search_ddgs",
            return_value=(
                [
                    {
                        "title": "EU Circular Textiles Update",
                        "url": "https://environment.ec.europa.eu/topics/waste-and-recycling/textiles_en",
                        "snippet": "Mock fallback result for textile regulations.",
                        "published_date": None,
                        "score": None,
                    }
                ],
                [],
            ),
        ),
    ):
        fb_res = search_web("EU textiles strategy", provider="tavily", allow_fallback=True)
        assert fb_res["ok"] is True
        assert fb_res["provider_used"] == "ddgs"
        assert fb_res["fallback_triggered"] is True
        assert any("429" in w for w in fb_res["warnings"])
    print("  [OK] Simulated Tavily failure fell back to DDGS cleanly with warning logged.")

    print("\n=== 5. Live Web Search — General Query ===")
    q_general = "EU Digital Product Passport textiles timeline"
    live_gen = search_web(q_general, topic="general", max_results=3)
    print(
        f"  ok={live_gen['ok']} | provider={live_gen['provider_used']} "
        f"| fallback={live_gen['fallback_triggered']} | count={live_gen['count']}"
    )
    if live_gen["warnings"]:
        print(f"  warnings: {live_gen['warnings']}")
    if not live_gen["ok"]:
        raise RuntimeError(f"Live general web search failed: {live_gen['error']}")
    for r in live_gen["results"]:
        print(f"  [{r['rank']}] ({r['source_tier']}) {r['title']} — {r['domain']}")
        print(f"      {r['url']}")

    print("\n=== 6. Live Web Search — News Query (2026) ===")
    q_news = "EU textile waste extended producer responsibility 2026"
    live_news = search_web(q_news, topic="news", time_range="year", max_results=3)
    print(
        f"  ok={live_news['ok']} | provider={live_news['provider_used']} "
        f"| count={live_news['count']} | warnings={live_news['warnings']}"
    )
    if live_news["ok"]:
        for r in live_news["results"]:
            pub = r["published_date"] or "Unknown"
            print(f"  [{r['rank']}] [{pub}] {r['title']} — {r['domain']}")
    else:
        print(f"  [WARN] News search returned no results: {live_news['error']}")

    print("\n=== 7. LangChain @tool Invocation ===")
    tool_output = web_search_tool.invoke({
        "query": "EU strategy for sustainable and circular textiles official page",
        "topic": "general",
        "max_results": 2,
    })
    print(tool_output[:700] + ("..." if len(tool_output) > 700 else ""))
    assert tool_output.startswith("STATUS: OK"), f"Tool call failed: {tool_output}"

    print("\nPhase 4 validation PASSED.")


if __name__ == "__main__":
    main()