"""GTA 5 domain guard utilities.

Used to enforce that ingested videos are GTA 5 related.
"""

from __future__ import annotations


GTA5_MARKERS = {
    "gta 5",
    "grand theft auto",
    "los santos",
    "san andreas",
    "southern san andreas",
    "benny's",
    "ls customs",
    "rockstar",
    "franklin",
    "michael",
    "trevor",
    "vapid",
    "declasse",
    "bravado",
    "imponte",
    "gauntlet",
    "vamos",
}


def _segment_text(segment: dict) -> str:
    text = str(segment.get("normalized_text", "")).strip().lower()
    if text:
        return text
    return str(segment.get("text", "")).strip().lower()


def detect_gta5_markers(segments: list[dict]) -> list[str]:
    """Return matched GTA 5 markers found in transcript segments."""
    matches: set[str] = set()
    for segment in segments:
        text = _segment_text(segment)
        if not text:
            continue
        for marker in GTA5_MARKERS:
            if marker in text:
                matches.add(marker)
    return sorted(matches)


def is_gta5_transcript(segments: list[dict], min_markers: int = 2) -> tuple[bool, list[str]]:
    """Heuristic GTA 5 check using transcript markers."""
    matches = detect_gta5_markers(segments)
    return len(matches) >= min_markers, matches
