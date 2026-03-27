"""Embedding and indexing module.

Builds normalized embeddings, stores them in FAISS, and audits row mappings.
"""

from pathlib import Path
import json

import faiss
from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def _validate_chunk_mappings(
    chunks: list[dict],
    chunk_text_map: dict[str, dict],
    row_to_chunk_ids: list[str],
    faiss_rows: int,
) -> dict:
    """Verify FAISS row order matches saved chunk mappings exactly."""
    if faiss_rows != len(chunks):
        raise ValueError(
            f"FAISS row count mismatch: index has {faiss_rows} rows but {len(chunks)} chunks were saved."
        )
    if len(row_to_chunk_ids) != len(chunks):
        raise ValueError(
            f"Row mapping mismatch: {len(row_to_chunk_ids)} ids for {len(chunks)} chunks."
        )
    if chunks and str(chunks[0].get("id")) != "chunk_0000":
        raise ValueError(
            f"Chunk numbering mismatch: expected first chunk id chunk_0000, got {chunks[0].get('id')}."
        )
    if row_to_chunk_ids and row_to_chunk_ids[0] == "chunk_0001" and "chunk_0000" in chunk_text_map:
        raise ValueError("Detected likely 1-index mismatch: FAISS row 0 points to chunk_0001.")

    for row_idx, (chunk, chunk_id) in enumerate(zip(chunks, row_to_chunk_ids)):
        expected_id = str(chunk.get("id", ""))
        if chunk_id != expected_id:
            raise ValueError(
                f"Row {row_idx} mismatch: expected {expected_id} but mapping stores {chunk_id}."
            )
        mapped = chunk_text_map.get(chunk_id)
        if mapped is None:
            raise ValueError(f"Missing chunk mapping for FAISS row {row_idx}: {chunk_id}.")
        if str(mapped.get("text", "")) != str(chunk.get("text", "")):
            raise ValueError(
                f"Chunk text mismatch at row {row_idx} for {chunk_id}: mapping text differs from chunk payload."
            )

    return {
        "status": "ok",
        "rows_checked": faiss_rows,
        "chunk_count": len(chunks),
    }


def build_and_save_index(
    chunks: list[dict],
    faiss_index_path: Path,
    chunk_text_map_path: Path,
    row_to_chunk_id_path: Path,
) -> dict:
    """Create embeddings for chunks, normalize, save FAISS, and audit mappings."""
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    chunk_ids = [chunk["id"] for chunk in chunks]
    chunk_texts = [chunk.get("search_text", chunk["text"]) for chunk in chunks]

    embeddings = model.encode(chunk_texts, normalize_embeddings=True)
    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss_index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(faiss_index_path))

    chunk_text_map = {
        chunk["id"]: {
            "text": chunk["text"],
            "search_text": chunk.get("search_text", chunk["text"]),
            "start": float(chunk.get("start", 0.0)),
            "end": float(chunk.get("end", 0.0)),
            "metadata": dict(chunk.get("metadata", {})),
        }
        for chunk in chunks
    }
    with chunk_text_map_path.open("w", encoding="utf-8") as f:
        json.dump(chunk_text_map, f, ensure_ascii=False, indent=2)

    with row_to_chunk_id_path.open("w", encoding="utf-8") as f:
        json.dump(chunk_ids, f, ensure_ascii=False, indent=2)

    return _validate_chunk_mappings(
        chunks=chunks,
        chunk_text_map=chunk_text_map,
        row_to_chunk_ids=chunk_ids,
        faiss_rows=index.ntotal,
    )


def load_embedder() -> SentenceTransformer:
    """Load and return the sentence-transformers embedding model."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)
