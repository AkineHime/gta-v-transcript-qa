"""Retrieval module.

Embeds query, searches FAISS, and resolves IDs back to chunk text.
"""

from pathlib import Path
import json
import re

import faiss
from sentence_transformers import SentenceTransformer


STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "am",
    "to", "of", "in", "on", "at", "for", "from", "with",
    "and", "or", "but", "if", "then", "than", "as",
    "who", "what", "when", "where", "why", "how",
    "this", "that", "these", "those", "it", "its",
    "do", "does", "did", "done", "be", "been", "being",
    "i", "you", "he", "she", "we", "they", "me", "him", "her", "them",
}

TOKEN_NORMALIZATION = {
    "won": "win",
    "wins": "win",
    "winner": "win",
    "references": "reference",
}

AMBIGUOUS_HINTS = {
    "who", "what", "which", "reference", "references", "game", "winner", "won",
}


def _tokenize(text: str) -> set[str]:
    raw = re.findall(r"[a-z0-9']+", text.lower())
    normalized: set[str] = set()
    for token in raw:
        mapped = TOKEN_NORMALIZATION.get(token, token)
        if mapped in STOPWORDS or len(mapped) <= 1:
            continue
        normalized.add(mapped)
    return normalized


def _lexical_overlap_score(query: str, text: str) -> float:
    query_tokens = _tokenize(query)
    text_tokens = _tokenize(text)
    if not query_tokens or not text_tokens:
        return 0.0
    return len(query_tokens & text_tokens) / len(query_tokens)


def _to_result_entry(chunk_id: str, payload: object, score: float) -> dict:
    if isinstance(payload, dict):
        text = str(payload.get("text", ""))
        start = float(payload.get("start", 0.0))
        end = float(payload.get("end", 0.0))
    else:
        text = str(payload)
        start = 0.0
        end = 0.0
    return {
        "id": chunk_id,
        "text": text,
        "start": start,
        "end": end,
        "score": float(score),
    }


def compute_effective_top_k(
    question: str,
    requested_top_k: int,
    min_top_k: int = 3,
    max_top_k: int = 8,
) -> int:
    """Adjust retrieval depth by question ambiguity."""
    tokens = _tokenize(question)
    ambiguous = bool(tokens & AMBIGUOUS_HINTS)
    short_query = len(tokens) <= 4

    effective = max(requested_top_k, min_top_k)
    if ambiguous or short_query:
        effective += 2
    return max(min_top_k, min(max_top_k, effective))


class TranscriptRetriever:
    """Stateful retriever to avoid reloading artifacts on every query."""

    def __init__(
        self,
        embedder: SentenceTransformer,
        faiss_index_path: Path,
        chunk_text_map_path: Path,
        row_to_chunk_id_path: Path,
    ):
        if not faiss_index_path.exists():
            raise FileNotFoundError(f"Index not found at {faiss_index_path}. Did you run 'build'?")

        self.embedder = embedder
        self.index = faiss.read_index(str(faiss_index_path))

        with chunk_text_map_path.open("r", encoding="utf-8") as f:
            self.chunk_text_map = json.load(f)

        with row_to_chunk_id_path.open("r", encoding="utf-8") as f:
            self.row_to_chunk_id = json.load(f)

    def retrieve(
        self,
        question: str,
        top_k: int = 3,
        debug: bool = False,
    ) -> list[dict]:
        """Return top-k retrieved chunks with scores."""
        query_embedding = self.embedder.encode([question], normalize_embeddings=True)
        faiss.normalize_L2(query_embedding)

        # Pull a wider candidate set for semantic retrieval.
        candidate_k = min(max(top_k * 4, top_k), self.index.ntotal)
        scores, indices = self.index.search(query_embedding, candidate_k)

        candidates_by_id: dict[str, dict] = {}
        for semantic_score, row_idx in zip(scores[0], indices[0]):
            if row_idx < 0:
                continue
            chunk_id = self.row_to_chunk_id[row_idx]
            payload = self.chunk_text_map.get(chunk_id, "")
            entry = _to_result_entry(chunk_id, payload, float(semantic_score))
            lexical_score = _lexical_overlap_score(question, entry["text"])
            entry["semantic_score"] = float(semantic_score)
            entry["lexical_score"] = lexical_score
            entry["score"] = 0.8 * entry["semantic_score"] + 0.2 * lexical_score
            candidates_by_id[chunk_id] = entry

        # Add lexical-only candidates from all chunks so exact mentions are not missed.
        # Note: In a massive production index, iterating all chunks is too slow,
        # but for single-video transcripts, this ensures high recall for specific terms.
        for chunk_id, payload in self.chunk_text_map.items():
            if chunk_id in candidates_by_id:
                continue
            # Quick check to avoid overhead if no overlap
            text = payload.get("text", "") if isinstance(payload, dict) else str(payload)
            if not _lexical_overlap_score(question, text):
                continue

            entry = _to_result_entry(chunk_id, payload, 0.0)
            lexical_score = _lexical_overlap_score(question, entry["text"])
            
            entry["semantic_score"] = 0.0
            entry["lexical_score"] = lexical_score
            entry["score"] = 0.35 * lexical_score
            candidates_by_id[chunk_id] = entry

        candidates = list(candidates_by_id.values())
        candidates.sort(key=lambda x: x["score"], reverse=True)
        results = candidates[:top_k]

        if not debug:
            for item in results:
                item.pop("semantic_score", None)
                item.pop("lexical_score", None)

        return results


def retrieve_top_k(
    question: str,
    embedder: SentenceTransformer,
    faiss_index_path: Path,
    chunk_text_map_path: Path,
    row_to_chunk_id_path: Path,
    top_k: int = 3,
    debug: bool = False,
) -> list[dict]:
    """Wrapper for backward compatibility."""
    retriever = TranscriptRetriever(
        embedder=embedder,
        faiss_index_path=faiss_index_path,
        chunk_text_map_path=chunk_text_map_path,
        row_to_chunk_id_path=row_to_chunk_id_path,
    )
    return retriever.retrieve(question, top_k=top_k, debug=debug)


def build_context(retrieved_chunks: list[dict]) -> str:
    """Format retrieved chunks into a compact context block for LLM prompting."""
    blocks = []
    for chunk in retrieved_chunks:
        start = float(chunk.get("start", 0.0))
        end = float(chunk.get("end", 0.0))
        blocks.append(f"[{chunk['id']} | {start:.1f}s-{end:.1f}s] {chunk['text']}")
    return "\n\n".join(blocks)
