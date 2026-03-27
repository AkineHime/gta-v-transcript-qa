"""Chunking module.

Creates overlapping transcript chunks with timing metadata.
"""

from pathlib import Path
import json


def _prepare_segment_texts(segment: dict) -> tuple[str, str, int]:
    raw_text = str(segment.get("text", "")).strip()
    normalized_text = str(segment.get("normalized_text", raw_text)).strip()

    text = raw_text
    search_text = normalized_text
    word_count = len(search_text.split())
    return text, search_text, word_count


def _build_chunk_payload(chunk_idx: int, parts: list[dict]) -> dict:
    chunk_start = float(parts[0]["start"])
    chunk_end = float(parts[-1]["end"])
    text = " ".join(x["text"] for x in parts).strip()
    search_text = " ".join(x["search_text"] for x in parts).strip()
    word_count = sum(int(x["words"]) for x in parts)
    return {
        "id": f"chunk_{chunk_idx:04d}",
        "start": chunk_start,
        "end": chunk_end,
        "text": text,
        "search_text": search_text,
        "metadata": {
            "start_time": chunk_start,
            "end_time": chunk_end,
            "word_count": word_count,
            "segment_count": len(parts),
        },
    }


def chunk_transcript(
    segments: list[dict],
    min_words: int = 50,
    max_words: int = 150,
    overlap_words: int = 20,
) -> list[dict]:
    """Group transcript segments into overlapping sliding-window chunks."""
    chunks: list[dict] = []

    current_parts: list[dict] = []
    current_word_count = 0
    chunk_idx = 0

    def _emit_current() -> None:
        nonlocal current_parts, current_word_count, chunk_idx
        if not current_parts:
            return
        chunks.append(_build_chunk_payload(chunk_idx, current_parts))
        chunk_idx += 1

        if overlap_words <= 0:
            current_parts = []
            current_word_count = 0
            return

        # Keep tail overlap for next chunk.
        tail: list[dict] = []
        tail_words = 0
        for item in reversed(current_parts):
            tail.insert(0, item)
            tail_words += int(item["words"])
            if tail_words >= overlap_words:
                break

        current_parts = tail
        current_word_count = tail_words

    for segment in segments:
        text, search_text, seg_word_count = _prepare_segment_texts(segment)
        if not text or seg_word_count == 0:
            continue

        # If adding this segment makes chunk too big and we already satisfy min,
        # close the current chunk first.
        if current_word_count >= min_words and (current_word_count + seg_word_count) > max_words:
            _emit_current()

        current_parts.append(
            {
                "start": float(segment.get("start", 0.0)),
                "end": float(segment.get("end", 0.0)),
                "text": text,
                "search_text": search_text,
                "words": seg_word_count,
            }
        )
        current_word_count += seg_word_count

        # Prefer natural sentence breaks if we have enough words.
        # This prevents chunks from ending in the middle of a sentence.
        if current_word_count >= min_words and text.strip().endswith((".", "!", "?")):
            _emit_current()

        # Hard limit guard.
        if current_word_count >= max_words:
            _emit_current()

    if current_parts:
        # Avoid creating an almost-duplicate final overlap chunk.
        if not chunks:
            _emit_current()
        else:
            new_text = " ".join(x["text"] for x in current_parts).strip()
            if new_text and new_text != chunks[-1]["text"]:
                chunks.append(_build_chunk_payload(chunk_idx, current_parts))

    return chunks


def save_chunks(chunks: list[dict], chunks_json_path: Path) -> None:
    """Save chunk list to JSON for inspection and debugging."""
    chunks_json_path.parent.mkdir(parents=True, exist_ok=True)
    with chunks_json_path.open("w", encoding="utf-8") as f:
        json.dump({"chunks": chunks}, f, ensure_ascii=False, indent=2)
