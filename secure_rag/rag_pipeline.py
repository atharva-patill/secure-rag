import logging#for debugging and tracking
import re
from pathlib import Path #connects all modules
#imports
from .detection import load_detector_stack
from .embedding import embed_chunks
from .generator import generate_answer
from .masker import mask_text
from .masking import get_transform
from .pdf_loader import load_pdf, split_into_records
from .pipeline import INDEX_MODE, index_records, validate_mask_mode
from .policies import load_policy
from .query_router import AGGREGATE_K, DEFAULT_SINGLE_K, classify_query, routed_k
from .retriever import retrieve

logger = logging.getLogger(__name__)#logging specific to file


def clean_input_text(text: str) -> str:#helper fn that takes RAW text and returns cleaned text
    cleaned_lines = []#empty arrary 
    skip_block = False

    for line in text.splitlines():#processe input text line by line 
        stripped = line.strip()#removes whitespace

        if skip_block:
            if not stripped:
                skip_block = False
            continue

        if stripped.startswith(("Context:", "Question:")):#skip condition
            skip_block = True
            continue

        if (#often appearing cli transcripts
            not stripped
            or stripped in {"[/INST]", "Thinking...", "Exiting", "Secure RAG Chat", "Type 'exit' to quit"}
            or stripped.startswith(("You:", "LLM:"))
            or re.fullmatch(r"[╭╰─│]+", stripped)
        ):
            if not stripped:
                cleaned_lines.append(line)
            continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def load_data(file_path):#fn load data
    path = Path(file_path)#convert to path for validation checks
    if not path.exists():#validation
        raise FileNotFoundError(f"File not found: {path}")
    if not path.is_file():#validate if it's a file
        raise ValueError(f"Expected a file path, got: {path}")

    suffix = path.suffix.lower()#detects file type
    if suffix == ".txt":
        return clean_input_text(path.read_text(encoding="utf-8"))#handles text
    if suffix == ".pdf":
        return clean_input_text(load_pdf(path))#handles pdf

    raise ValueError(#error
        f"Unsupported file format: {suffix or 'unknown'}. Supported formats are .txt and .pdf."
    )


def build_rag(
    file_path,
    policy=None,
    detector_profile="medical",
    *,
    mask_mode="pre_embedding",
    transform="redaction",
):
    """Load a document and build an index for an explicit mask mode.

    ``mask_mode`` describes the intended privacy configuration. The index is
    built with its index-side mode: ``pre_embedding`` masks before chunking,
    while ``post_retrieval`` and ``raw`` build the same raw index. Pair a
    ``post_retrieval`` build with ``rag_answer(..., mask_mode="post_retrieval")``.
    """
    text = load_data(file_path)
    records = split_into_records(text)
    ordered = {f"record-{index}": record for index, record in enumerate(records)}

    validate_mask_mode(mask_mode)
    build = index_records(
        ordered,
        mask_mode=INDEX_MODE[mask_mode],
        policy=policy,
        detector_profile=detector_profile,
        transform=transform,
        embed_fn=embed_chunks,
    )
    return build.vector_store, build.chunks


def _truncate_at_stop_marker(text: str) -> str:
    stop_markers = ("\nContext:", "\nQuestion:", "[/INST]")
    positions = [text.find(m) for m in stop_markers if m in text]
    if positions:
        text = text[: min(positions)]
    return text.strip()


def rag_answer(
    query: str,
    vector_store,
    chunks,
    routed: bool = False,
    k: int | None = None,
    *,
    mask_mode="pre_embedding",
    policy=None,
    detector_profile="medical",
    transform="redaction",
):
    """
    Answer a query using retrieved context.

    Default production: routed=False -> K=DEFAULT_SINGLE_K (2).
    Routed mode: routed=True -> K = classify_query(query) ? AGGREGATE_K : DEFAULT_SINGLE_K
    (single->2, multi->20). Research-only k override: if k is not None, use that
    value directly (not exposed via CLI).

    ``mask_mode`` pairs with the index build: ``pre_embedding`` and ``raw`` use
    retrieved context as-is; ``post_retrieval`` masks each retrieved chunk
    before generation. The query is never masked in any mode.
    """
    validate_mask_mode(mask_mode)
    get_transform(transform)

    if k is not None:
        selected_k = int(k)
    elif routed:
        selected_k = routed_k(query, enabled=True)
    else:
        selected_k = DEFAULT_SINGLE_K
    context_chunks = retrieve(query, vector_store, chunks, k=selected_k)

    if mask_mode == "post_retrieval":
        resolved_policy = policy or load_policy("medical")
        detectors = load_detector_stack(detector_profile)
        selected_chunks = [
            mask_text(
                chunk,
                policy=resolved_policy,
                detectors=detectors,
                transform=transform,
            )
            for chunk in context_chunks
            if chunk
        ]
    else:
        selected_chunks = [chunk for chunk in context_chunks if chunk]

    context = "\n\n".join(selected_chunks)
    response = "".join(generate_answer(context, f"{query}\n\nAnswer:"))
    yield _truncate_at_stop_marker(response)
