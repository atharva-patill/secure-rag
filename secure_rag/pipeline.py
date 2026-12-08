from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Literal, Mapping, Optional

from .detection import load_detector_stack
from .embedding import embed_chunks
from .masking import get_transform, mask_document
from .pdf_loader import chunk_record
from .policies import MaskingPolicy, load_policy
from .vector_store import VectorStore

MaskMode = Literal["pre_embedding", "post_retrieval", "raw"]
TransformName = Literal["redaction", "pseudonymisation"]

# A mask mode is a (index build, answer time) pair. `post_retrieval` shares
# the raw index with `raw`; only answer-time behaviour differs.
INDEX_MODE = {
    "pre_embedding": "pre_embedding",
    "post_retrieval": "raw",
    "raw": "raw",
}


def validate_mask_mode(mask_mode: str) -> None:
    if mask_mode not in INDEX_MODE:
        available = ", ".join(sorted(INDEX_MODE))
        raise ValueError(
            f"unknown mask_mode: {mask_mode!r}; available modes: {available}"
        )


@dataclass(frozen=True)
class IndexBuild:
    vector_store: VectorStore
    chunks: List[str]
    chunk_record_ids: List[str]
    mask_mode: MaskMode
    transform: TransformName


def index_records(
    records: Mapping[str, str],
    *,
    mask_mode: MaskMode = "pre_embedding",
    policy: Optional[MaskingPolicy] = None,
    detector_profile: str = "medical",
    transform: TransformName = "redaction",
    embed_fn: Optional[Callable[[List[str]], object]] = None,
    chunk_fn: Optional[Callable[[str], List[str]]] = None,
) -> IndexBuild:
    """Build one index for an explicit mask mode.

    ``pre_embedding`` masks every record before chunking/embedding. ``raw``
    and ``post_retrieval`` build the same raw index; the difference is applied
    by ``rag_answer`` at answer time. Records keep the iteration order given
    by the caller, and ``chunk_record_ids`` is parallel to ``chunks``.
    """
    validate_mask_mode(mask_mode)
    get_transform(transform)  # validate the name even for raw builds

    embed_fn = embed_fn or embed_chunks
    chunk_fn = chunk_fn or chunk_record

    mask_at_index = INDEX_MODE[mask_mode] == "pre_embedding"
    if mask_at_index:
        resolved_policy = policy or load_policy("medical")
        detectors = load_detector_stack(detector_profile)

    chunks: List[str] = []
    chunk_record_ids: List[str] = []
    for record_id, text in records.items():
        if mask_at_index:
            text = mask_document(
                text,
                policy=resolved_policy,
                detectors=detectors,
                transform=transform,
            ).text
        record_chunks = [chunk for chunk in chunk_fn(text) if chunk and chunk.strip()]
        chunks.extend(record_chunks)
        chunk_record_ids.extend([record_id] * len(record_chunks))

    if not chunks:
        raise ValueError("No usable text chunks were found in the provided file.")

    embeddings = embed_fn(chunks)
    return IndexBuild(
        vector_store=VectorStore(embeddings),
        chunks=chunks,
        chunk_record_ids=chunk_record_ids,
        mask_mode=mask_mode,
        transform=transform,
    )
