"""Transcript normalization utilities.

This module keeps normalization intentionally small:
- lowercase for consistency
- preserve GTA-specific terms as atomic units
- remove punctuation noise
"""

from __future__ import annotations

from pathlib import Path
import json
import re


DEFAULT_GTA_PROTECTED_TERMS_PATH = Path(__file__).parent / "data" / "gta_protected_terms.json"


def load_gta_protected_terms(terms_path: Path | None = None) -> list[str]:
    """Load GTA-specific protected terms from JSON."""
    path = terms_path or DEFAULT_GTA_PROTECTED_TERMS_PATH
    if not path.exists():
        return []

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError("GTA protected terms must be a JSON object.")

    protected_set: set[str] = set()

    def _collect(obj: object) -> None:
        if isinstance(obj, list):
            for item in obj:
                _collect(item)
        elif isinstance(obj, dict):
            for value in obj.values():
                _collect(value)
        else:
            text = str(obj).strip().lower()
            if text:
                protected_set.add(text)

    _collect(data)
    return sorted(protected_set, key=lambda x: (len(x.split()), len(x)), reverse=True)


def _protect_terms(text: str, protected_terms: list[str]) -> tuple[str, dict[str, str]]:
    protected_map: dict[str, str] = {}
    out = text
    for idx, term in enumerate(protected_terms):
        placeholder = f"gtaatomicterm{idx}"
        pattern = r"\b" + re.escape(term) + r"\b"
        out = re.sub(pattern, placeholder, out)
        protected_map[placeholder] = term
    return out, protected_map


def normalize_transcript_text(text: str, protected_terms: list[str]) -> str:
    """Normalize transcript text while preserving GTA-specific entities."""
    if not text:
        return ""

    lowered = text.lower()
    lowered, protected_map = _protect_terms(lowered, protected_terms)
    raw_tokens = re.findall(r"[a-z0-9']+", lowered)

    normalized_tokens: list[str] = []
    for token in raw_tokens:
        mapped = protected_map.get(token, token)
        if normalized_tokens and normalized_tokens[-1] == mapped:
            continue
        normalized_tokens.append(mapped)

    return " ".join(normalized_tokens).strip()


def add_normalized_text_to_segments(segments: list[dict], protected_terms: list[str]) -> list[dict]:
    """Attach normalized text to transcript segments."""
    enriched: list[dict] = []
    for segment in segments:
        copied = dict(segment)
        copied["normalized_text"] = normalize_transcript_text(
            str(segment.get("text", "")),
            protected_terms=protected_terms,
        )
        enriched.append(copied)
    return enriched
