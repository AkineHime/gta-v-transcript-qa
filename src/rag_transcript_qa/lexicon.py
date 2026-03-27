"""Gaming slang and meme lexicon utilities."""

from __future__ import annotations

from pathlib import Path
import json
import re


DEFAULT_LEXICON_PATH = Path(__file__).parent / "data" / "gaming_lexicon.json"
DEFAULT_GTA_PROTECTED_TERMS_PATH = Path(__file__).parent / "data" / "gta_protected_terms.json"


def load_gaming_lexicon(lexicon_path: Path | None = None) -> dict:
    """Load lexicon JSON used for normalization and query expansion."""
    path = lexicon_path or DEFAULT_LEXICON_PATH
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("Gaming lexicon must be a JSON object.")
    return data


def load_gta_protected_terms(terms_path: Path | None = None) -> list[str]:
    """Load GTA-specific protected terms from JSON.

    Returns a flat list of all protected terms (phrases and single words).
    Multi-word terms are preserved as phrases (e.g., "ls customs").

    The JSON can have nested categories. All string values in lists
    at any depth are collected.
    """
    path = terms_path or DEFAULT_GTA_PROTECTED_TERMS_PATH
    if not path.exists():
        return []

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError("GTA protected terms must be a JSON object.")

    protected_set: set[str] = set()

    def _collect_from_any(obj):
        if isinstance(obj, list):
            for item in obj:
                _collect_from_any(item)
        elif isinstance(obj, dict):
            for value in obj.values():
                _collect_from_any(value)
        else:
            term_str = str(obj).strip().lower()
            if term_str:
                protected_set.add(term_str)

    _collect_from_any(data)

    # Longer terms first for longest-match-first replacement.
    return sorted(protected_set, key=lambda x: len(x.split()), reverse=True)


def _replace_phrases(text: str, phrase_map: dict[str, str]) -> str:
    if not phrase_map:
        return text

    out = text
    # Replace longer phrases first to avoid partial collisions.
    for src, dst in sorted(phrase_map.items(), key=lambda x: len(x[0]), reverse=True):
        src_clean = src.strip().lower()
        dst_clean = dst.strip().lower()
        if not src_clean or not dst_clean:
            continue
        pattern = r"\b" + re.escape(src_clean) + r"\b"
        out = re.sub(pattern, dst_clean, out)
    return out


def _protect_terms(text: str, protected_terms: list[str]) -> tuple[str, dict[str, str]]:
    """Replace protected GTA terms with placeholders to preserve them during normalization.

    Args:
        text: Already lowercased input text.
        protected_terms: List of protected terms (already lowercased).

    Returns:
        (text_with_placeholders, mapping_placeholder_to_original_term)
    """
    protected_map: dict[str, str] = {}
    out = text
    for idx, term in enumerate(protected_terms):
        term_clean = term.strip()
        if not term_clean:
            continue
        placeholder = f"gtaatomicterm{idx}"
        pattern = r"\b" + re.escape(term_clean) + r"\b"
        out = re.sub(pattern, placeholder, out)
        protected_map[placeholder] = term_clean
    return out, protected_map


def normalize_gaming_text(text: str, lexicon: dict) -> str:
    """Normalize slang/meme text while preserving GTA-specific terms.

    Normalization flow:
    1. Lowercase entire text.
    2. Protect GTA-specific multi-word and single-word terms from alteration.
    3. Apply phrase map replacements.
    4. Tokenize and apply token map replacements.
    5. Drop filler tokens specified in drop_tokens.
    6. Merge consecutive duplicates.

    Protected GTA terms are loaded from the GTA protected terms data file and
    are preserved as atomic units to maintain semantic integrity (e.g., "ls customs",
    "union depository", "trevor" remain intact).
    """
    if not text:
        return ""

    phrase_map = {
        str(k).strip().lower(): str(v).strip().lower()
        for k, v in dict(lexicon.get("phrase_map", {})).items()
    }
    token_map = {
        str(k).strip().lower(): str(v).strip().lower()
        for k, v in dict(lexicon.get("token_map", {})).items()
    }
    drop_tokens = {
        str(x).strip().lower()
        for x in list(lexicon.get("drop_tokens", []))
        if str(x).strip()
    }
    protected_terms = list(lexicon.get("gta_protected_terms", []))

    lowered = text.lower()
    lowered, protected_map = _protect_terms(lowered, protected_terms)
    lowered = _replace_phrases(lowered, phrase_map)

    raw_tokens = re.findall(r"[a-z0-9']+", lowered)
    norm_tokens: list[str] = []
    for token in raw_tokens:
        if token in protected_map:
            mapped = protected_map[token]
        else:
            mapped = token_map.get(token, token)
        if mapped in drop_tokens:
            continue
        # Collapse immediate token repeats from expressive speech.
        if norm_tokens and norm_tokens[-1] == mapped:
            continue
        norm_tokens.append(mapped)

    return " ".join(norm_tokens).strip()


def add_normalized_text_to_segments(segments: list[dict], lexicon: dict) -> list[dict]:
    """Attach normalized text field for indexing/search robustness."""
    enriched: list[dict] = []
    for segment in segments:
        copied = dict(segment)
        copied["normalized_text"] = normalize_gaming_text(str(segment.get("text", "")), lexicon)
        enriched.append(copied)
    return enriched


def expand_query_with_lexicon(question: str, lexicon: dict) -> tuple[str, list[str]]:
    """Expand query with synonyms for better slang/meme recall.

    Returns:
        expanded_query, matched_canonical_terms
    """
    normalized_question = normalize_gaming_text(question, lexicon)
    query_synonyms = dict(lexicon.get("query_synonyms", {}))

    extra_terms: list[str] = []
    matched_canonical: list[str] = []
    for canonical, synonyms in query_synonyms.items():
        canonical_text = str(canonical).strip().lower()
        if not canonical_text:
            continue
        candidates = [canonical_text] + [str(x).strip().lower() for x in list(synonyms)]
        if any(term and term in normalized_question for term in candidates):
            matched_canonical.append(canonical_text)
            extra_terms.extend(candidates)

    if not extra_terms:
        return question, []

    unique_terms = sorted({t for t in extra_terms if t})
    expanded = f"{question} {' '.join(unique_terms)}"
    return expanded, sorted(set(matched_canonical))


def build_lexicon_hints(lexicon: dict, matched_canonical_terms: list[str]) -> str:
    """Create compact hint text for prompt-time slang interpretation."""
    if not matched_canonical_terms:
        return ""

    query_synonyms = dict(lexicon.get("query_synonyms", {}))
    lines: list[str] = []
    for canonical in matched_canonical_terms:
        synonyms = [str(x).strip().lower() for x in list(query_synonyms.get(canonical, []))]
        synonyms = [s for s in synonyms if s and s != canonical]
        if synonyms:
            lines.append(f"- {canonical}: {', '.join(sorted(set(synonyms)))}")
        else:
            lines.append(f"- {canonical}")
    return "\n".join(lines)
