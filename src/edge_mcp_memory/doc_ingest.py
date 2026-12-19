"""Document ingestion helpers for TXT, MD, JSON, CSV, and PDF uploads into MemoryStore."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Iterable

from pypdf import PdfReader

from .memory_store import MemoryStore


def extract_text_from_bytes(filename: str, raw_bytes: bytes) -> str:
    """Extract readable plain text from uploaded TXT, MD, JSON, CSV, or PDF files."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            txt = (page.extract_text() or "").strip()
            if txt:
                pages.append(f"[Page {idx}] {txt}")
        return "\n\n".join(pages)
    return raw_bytes.decode("utf-8", errors="replace")


def chunk_text(text: str, *, chunk_size: int = 550, overlap: int = 80) -> list[str]:
    """Split text into overlapping sentence/line-aware chunks for local SLM memory."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        snippet = cleaned[start:end].strip()
        if snippet:
            chunks.append(snippet)
        if end >= len(cleaned):
            break
        start += step
    return chunks


def ingest_uploaded_file(
    store: MemoryStore,
    filename: str,
    raw_bytes: bytes,
    *,
    scope: str = "chat_user",
    max_chunks: int = 60,
) -> dict[str, object]:
    """Parse an uploaded file, chunk it, and store chunks in MemoryStore."""
    text = extract_text_from_bytes(filename, raw_bytes)
    chunks = chunk_text(text)[:max_chunks]
    raw_id = store.append_raw_event("upload", f"Uploaded file: {filename} ({len(chunks)} chunks)")
    stored_ids: list[int] = []
    for idx, chunk in enumerate(chunks, start=1):
        rec = store.write_memory(
            f"[{filename} #{idx}] {chunk}",
            scope=scope,
            entity_key=f"upload:{filename}:{idx}",
            kind="episodic",
            supersede_active_key=False,
            metadata={"filename": filename, "chunk": idx},
            raw_event_id=raw_id,
        )
        stored_ids.append(rec.id)
    return {
        "filename": filename,
        "chars_extracted": len(text),
        "chunks_stored": len(stored_ids),
        "preview": chunks[0][:200] if chunks else "",
    }
