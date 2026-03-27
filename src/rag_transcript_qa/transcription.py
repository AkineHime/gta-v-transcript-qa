"""Transcription module.

Runs Whisper locally and saves transcript with timestamps as JSON.
"""

from pathlib import Path
import json
import re

import whisper

from rag_transcript_qa.lexicon import load_gaming_lexicon, load_gta_protected_terms, add_normalized_text_to_segments


def _normalize_text_for_dedupe(text: str) -> str:
    # Remove punctuation for robust comparison (e.g. "Hello." == "Hello")
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.strip().lower().split())


def collapse_consecutive_duplicate_segments(
    segments: list[dict],
    max_gap_seconds: float = 1.5,
) -> list[dict]:
    """Merge consecutive duplicate lines (same normalized text)."""
    if not segments:
        return []

    collapsed: list[dict] = []
    current = dict(segments[0])
    current["repeat_count"] = 1

    for nxt in segments[1:]:
        current_text = _normalize_text_for_dedupe(str(current.get("text", "")))
        next_text = _normalize_text_for_dedupe(str(nxt.get("text", "")))
        gap = float(nxt.get("start", 0.0)) - float(current.get("end", 0.0))

        should_merge = (
            current_text
            and current_text == next_text
            and gap <= max_gap_seconds
        )

        if should_merge:
            current["end"] = float(nxt["end"])
            current["repeat_count"] = int(current.get("repeat_count", 1)) + 1
        else:
            collapsed.append(current)
            current = dict(nxt)
            current["repeat_count"] = 1

    collapsed.append(current)

    # Keep JSON clean by dropping repeat_count where nothing was collapsed.
    for segment in collapsed:
        if int(segment.get("repeat_count", 1)) <= 1:
            segment.pop("repeat_count", None)

    return collapsed


def clean_transcript_artifacts(
    segments: list[dict],
    min_alpha_chars: int = 2,
) -> list[dict]:
    """Drop obvious low-value ASR artifacts while preserving valid short words."""
    cleaned: list[dict] = []
    for segment in segments:
        text = str(segment.get("text", "")).strip()
        if not text:
            continue

        alpha_chars = re.sub(r"[^a-zA-Z]", "", text)
        if len(alpha_chars) < min_alpha_chars:
            continue

        # Remove pure filler-only lines.
        normalized = _normalize_text_for_dedupe(text)
        if normalized in {"uh", "um", "hmm", "ah", "oh"}:
            continue

        cleaned.append(dict(segment))

    return cleaned


def transcribe_audio(
    audio_path: Path,
    transcript_json_path: Path,
    source_title: str | None = None,
    source_path: str | None = None,
    model_name: str = "small",
    task: str | None = None,
    language: str | None = None,
    collapse_duplicates: bool = True,
    clean_artifacts: bool = True,
    apply_gaming_normalization: bool = True,
) -> list[dict]:
    """Transcribe audio with Whisper and save segments with timestamps.

    Args:
        audio_path: Path to input WAV file.
        transcript_json_path: Where transcript JSON is written.
        source_title: Optional source video title stored in transcript metadata.
        source_path: Optional source video path stored in transcript metadata.
        model_name: Whisper model name (e.g., small, medium, large-v3).
        task: Optional Whisper task ("transcribe" or "translate").
        language: Optional language code (e.g., "ko", "en").
        collapse_duplicates: Merge consecutive duplicate lines to reduce noise.
        clean_artifacts: Remove obvious low-value ASR artifact segments.
        apply_gaming_normalization: Attach normalized text for slang-robust retrieval.

    Returns:
        List of transcript segments.
    """
    model = whisper.load_model(model_name)

    # fp16=False improves compatibility on CPU-only environments.
    transcribe_kwargs = {
        "fp16": False,
        "verbose": False,
    }
    if task:
        transcribe_kwargs["task"] = task
    if language:
        transcribe_kwargs["language"] = language

    result = model.transcribe(str(audio_path), **transcribe_kwargs)

    segments: list[dict] = []
    for segment in result.get("segments", []):
        segments.append(
            {
                "start": float(segment["start"]),
                "end": float(segment["end"]),
                "text": str(segment["text"]).strip(),
            }
        )

    if collapse_duplicates:
        segments = collapse_consecutive_duplicate_segments(segments)

    if clean_artifacts:
        segments = clean_transcript_artifacts(segments)

    if apply_gaming_normalization:
        lexicon = load_gaming_lexicon()
        protected_terms = load_gta_protected_terms()
        lexicon["gta_protected_terms"] = protected_terms
        segments = add_normalized_text_to_segments(segments, lexicon)

    transcript_json_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": {
            "title": str(source_title or "").strip(),
            "source_path": str(source_path or "").strip(),
        },
        "segments": segments,
    }
    with transcript_json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return segments
