"""Online retrieval module (optional).

Uses Wikipedia APIs to fetch small web context blocks when transcript context is insufficient.
"""

from __future__ import annotations

import re
from urllib.parse import quote_plus, quote
from urllib.request import urlopen, Request
import json

GTA_FANDOM_URL = "https://gta.fandom.com/wiki/Grand_Theft_Auto_V"
GTA_FANDOM_API = "https://gta.fandom.com/api.php"


def _get_json(url: str) -> dict | list:
    request = Request(
        url,
        headers={
            "User-Agent": "TranscriptRAGQA/1.0 (local-cli; +https://example.local)",
            "Accept": "application/json",
        },
    )
    with urlopen(request, timeout=15) as response:
        data = response.read().decode("utf-8")
    return json.loads(data)


def _get_text(url: str) -> str:
    request = Request(
        url,
        headers={
            "User-Agent": "TranscriptRAGQA/1.0 (local-cli; +https://example.local)",
            "Accept": "text/html,application/xhtml+xml",
        },
    )
    with urlopen(request, timeout=20) as response:
        return response.read().decode("utf-8", errors="ignore")


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9']+", text.lower()) if len(t) > 2}


def search_gta_fandom(query: str, limit: int = 3) -> list[dict]:
    """Retrieve relevant snippets from the GTA V Fandom page."""
    try:
        html = _get_text(GTA_FANDOM_URL)
    except Exception:
        return []

    # Extract paragraph blocks for lightweight snippet retrieval.
    paragraphs = re.findall(r"<p[^>]*>(.*?)</p>", html, flags=re.IGNORECASE | re.DOTALL)
    if not paragraphs:
        return []

    q_tokens = _tokenize(query)
    scored: list[tuple[float, str]] = []
    for raw in paragraphs:
        # Strip tags and normalize spacing.
        text = re.sub(r"<[^>]+>", " ", raw)
        text = re.sub(r"\[[0-9]+\]", " ", text)
        text = re.sub(r"&nbsp;|&#160;", " ", text)
        text = re.sub(r"&amp;", "&", text)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) < 60:
            continue
        t_tokens = _tokenize(text)
        if not t_tokens:
            continue
        overlap = len(q_tokens & t_tokens) / max(1, len(q_tokens))
        # Slight boost for GTA-specific terms.
        if "gta" in text.lower() or "grand theft auto v" in text.lower():
            overlap += 0.05
        scored.append((overlap, text))

    scored.sort(key=lambda x: x[0], reverse=True)
    selected = [snippet for score, snippet in scored if score > 0][:limit]
    if not selected:
        # If query overlap fails, still return the first broad overview snippet.
        for _, snippet in scored[:1]:
            selected.append(snippet)

    results: list[dict] = []
    for snippet in selected:
        results.append(
            {
                "title": "Grand Theft Auto V - GTA Wiki",
                "text": snippet,
                "url": GTA_FANDOM_URL,
            }
        )
    return results


def search_gta_fandom_pages(query: str, limit: int = 3) -> list[dict]:
    """Search GTA Wiki pages directly for entity-specific lookups."""
    search_url = (
        f"{GTA_FANDOM_API}?"
        f"action=query&list=search&srsearch={quote_plus(query)}&srlimit={limit}&format=json"
    )
    try:
        payload = _get_json(search_url)
    except Exception:
        return []

    items = []
    if isinstance(payload, dict):
        items = payload.get("query", {}).get("search", [])
    if not isinstance(items, list):
        return []

    results: list[dict] = []
    for item in items[:limit]:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title", "")).strip()
        if not title:
            continue
        extract_url = (
            f"{GTA_FANDOM_API}?"
            f"action=query&prop=extracts&exintro=1&explaintext=1&titles={quote_plus(title)}&format=json"
        )
        try:
            extract_payload = _get_json(extract_url)
        except Exception:
            continue
        pages = extract_payload.get("query", {}).get("pages", {}) if isinstance(extract_payload, dict) else {}
        extract = ""
        if isinstance(pages, dict):
            for page in pages.values():
                if not isinstance(page, dict):
                    continue
                extract = str(page.get("extract", "")).strip()
                if extract:
                    break
        if not extract:
            continue
        results.append(
            {
                "title": title,
                "text": extract,
                "url": f"https://gta.fandom.com/wiki/{quote(str(title).replace(' ', '_'), safe='')}",
            }
        )
    return results


def search_wikipedia(query: str, limit: int = 3) -> list[dict]:
    """Search Wikipedia and return top pages with summary text and source URLs."""
    search_url = (
        "https://en.wikipedia.org/w/api.php?"
        f"action=opensearch&search={quote_plus(query)}&limit={limit}&namespace=0&format=json"
    )
    payload = _get_json(search_url)
    titles: list[str] = []
    if isinstance(payload, list) and len(payload) >= 2 and isinstance(payload[1], list):
        titles = [str(t) for t in payload[1] if str(t).strip()]

    # Fallback: use MediaWiki search API when opensearch is empty.
    if not titles:
        fallback_url = (
            "https://en.wikipedia.org/w/api.php?"
            f"action=query&list=search&srsearch={quote_plus(query)}&srlimit={limit}&format=json"
        )
        try:
            fallback_payload = _get_json(fallback_url)
        except Exception:
            fallback_payload = {}
        if isinstance(fallback_payload, dict):
            items = (
                fallback_payload.get("query", {})
                .get("search", [])
            )
            if isinstance(items, list):
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    title = str(item.get("title", "")).strip()
                    if title:
                        titles.append(title)
        if titles:
            titles = titles[:limit]

    if not titles:
        return []

    results: list[dict] = []
    for title in titles:
        summary_url = (
            "https://en.wikipedia.org/api/rest_v1/page/summary/"
            f"{quote(str(title), safe='')}"
        )
        try:
            summary_payload = _get_json(summary_url)
        except Exception:
            continue

        if not isinstance(summary_payload, dict):
            continue

        extract = str(summary_payload.get("extract", "")).strip()
        page_title = str(summary_payload.get("title", title)).strip()
        content_url = (
            summary_payload.get("content_urls", {})
            .get("desktop", {})
            .get("page", "")
        )
        if not extract:
            continue
        results.append(
            {
                "title": page_title,
                "text": extract,
                "url": str(content_url),
            }
        )
    return results


def build_web_context(web_results: list[dict]) -> str:
    """Format web snippets for prompting."""
    blocks = []
    for idx, item in enumerate(web_results, start=1):
        blocks.append(
            f"[WEB_{idx}] {item['title']}\n"
            f"Source: {item['url']}\n"
            f"Summary: {item['text']}"
        )
    return "\n\n".join(blocks)


REFERENCE_STOPWORDS = {
    "who", "what", "when", "where", "why", "how", "which",
    "game", "games", "video", "transcript", "best", "funniest",
    "toxic", "won", "winner", "real", "life", "they", "them",
    "yeah", "sometimes", "welcome", "losers", "episode",
    "you", "your", "yours", "i", "me", "my", "mine", "it", "its",
    "we", "our", "ours", "he", "she", "his", "hers", "this", "that",
    "these", "those",
    "well", "today", "lets", "it's", "who's", "deeeel",
}

GAME_ENTITY_HINTS = {
    "san andreas": "San Andreas",
    "gta mode": "Grand Theft Auto Online",
    "gta rules": "Grand Theft Auto Online",
    "dom torreto": "Dominic Toretto",
    "dominic toretto": "Dominic Toretto",
    "bravado": "Bravado (GTA)",
    "gauntlet": "Bravado Gauntlet Classic",
    "declasse": "Declasse",
    "vamos": "Declasse Vamos",
    "imponte": "Imponte",
    "peyote gasser": "Vapid Peyote Gasser",
    "elden ring": "Elden Ring",
    "genshin": "Genshin Impact",
}


def _extract_capitalized_phrases(text: str) -> list[str]:
    """Extract short capitalized phrases from transcript context."""
    pattern = re.compile(r"\b[A-Z][A-Za-z0-9'-]*(?:\s+[A-Z][A-Za-z0-9'-]*){0,3}\b")
    return [m.group(0).strip() for m in pattern.finditer(text)]


def extract_reference_queries(question: str, context: str, max_terms: int = 5) -> list[str]:
    """Build pragmatic lookup queries from question + retrieved transcript context."""
    candidates: list[str] = [question.strip()]

    # Capitalized phrases often contain game-specific entities (cars, bosses, map names).
    for phrase in _extract_capitalized_phrases(context):
        lower = phrase.lower()
        tokens = re.findall(r"[a-z0-9']+", lower)
        if not tokens:
            continue
        if len(tokens) == 1:
            continue
        if all(token in REFERENCE_STOPWORDS for token in tokens):
            continue
        candidates.append(phrase)

    lower_context = context.lower()
    for marker, query in GAME_ENTITY_HINTS.items():
        if marker in lower_context:
            candidates.append(query)

    # Also include longer informative query tokens.
    for token in re.findall(r"[a-z0-9']+", question.lower()):
        if len(token) < 4 or token in REFERENCE_STOPWORDS:
            continue
        candidates.append(token)

    deduped: list[str] = []
    seen: set[str] = set()
    for cand in candidates:
        key = cand.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(cand)
        if len(deduped) >= max_terms:
            break
    return deduped


def search_pragmatic_references(
    question: str,
    context: str,
    max_terms: int = 5,
    per_term_limit: int = 1,
) -> list[dict]:
    """Search small online references for transcript entities and terms."""
    queries = extract_reference_queries(question, context, max_terms=max_terms)
    results: list[dict] = []
    seen_urls: set[str] = set()

    for query in queries:
        try:
            hits = search_wikipedia(query, limit=per_term_limit)
        except Exception:
            continue
        for hit in hits:
            url = str(hit.get("url", "")).strip()
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            results.append(
                {
                    "query": query,
                    "title": hit.get("title", ""),
                    "text": hit.get("text", ""),
                    "url": url,
                }
            )
    return results


def build_pragmatic_context(web_results: list[dict]) -> str:
    """Format pragmatic reference snippets for grounded disambiguation."""
    blocks = []
    for idx, item in enumerate(web_results, start=1):
        blocks.append(
            f"[REF_{idx}] Query: {item['query']}\n"
            f"Title: {item['title']}\n"
            f"Source: {item['url']}\n"
            f"Summary: {item['text']}"
        )
    return "\n\n".join(blocks)
