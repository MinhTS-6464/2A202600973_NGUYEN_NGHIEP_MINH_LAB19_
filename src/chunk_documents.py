"""Prepare clean, overlapping chunks for full-corpus LangExtract indexing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "documents.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "chunks.json"
DEFAULT_REPORT = PROJECT_ROOT / "data" / "chunking_report.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--chunk-size", type=int, default=3000)
    parser.add_argument("--overlap", type=int, default=300)
    parser.add_argument(
        "--max-replacement-ratio",
        type=float,
        default=0.005,
        help="Skip binary/corrupt text above this U+FFFD ratio.",
    )
    parser.add_argument(
        "--max-control-ratio",
        type=float,
        default=0.005,
        help="Skip binary/corrupt text above this control-character ratio.",
    )
    return parser.parse_args()


def quality_metrics(text: str) -> dict[str, float]:
    length = max(1, len(text))
    return {
        "replacement_ratio": text.count("\ufffd") / length,
        "control_ratio": (
            sum(ord(char) < 32 and char not in "\n\r\t" for char in text)
            / length
        ),
    }


def choose_boundary(text: str, start: int, target_end: int) -> int:
    """Prefer a paragraph or sentence boundary near the target end."""
    if target_end >= len(text):
        return len(text)

    lower_bound = start + int((target_end - start) * 0.65)
    window = text[lower_bound:target_end]
    candidates = [
        window.rfind("\n\n"),
        window.rfind(". "),
        window.rfind("! "),
        window.rfind("? "),
        window.rfind("\n"),
    ]
    relative = max(candidates)
    if relative < 0:
        return target_end

    end = lower_bound + relative
    if text[end : end + 2] == "\n\n":
        return end
    return min(len(text), end + 1)


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[dict[str, Any]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    chunks: list[dict[str, Any]] = []
    start = 0

    while start < len(text):
        target_end = min(len(text), start + chunk_size)
        end = choose_boundary(text, start, target_end)
        if end <= start:
            end = target_end

        raw_chunk = text[start:end]
        left_trim = len(raw_chunk) - len(raw_chunk.lstrip())
        right_trimmed = raw_chunk.rstrip()
        chunk_start = start + left_trim
        chunk_end = start + len(right_trimmed)
        chunk = text[chunk_start:chunk_end]

        if chunk:
            chunks.append(
                {
                    "text": chunk,
                    "start_char": chunk_start,
                    "end_char": chunk_end,
                }
            )

        if end >= len(text):
            break

        next_start = max(start + 1, end - overlap)
        # Avoid beginning the next chunk in the middle of whitespace.
        while next_start < end and text[next_start].isspace():
            next_start += 1
        start = next_start

    return chunks


def main() -> int:
    args = parse_args()
    documents = json.loads(args.input.read_text(encoding="utf-8"))

    all_chunks: list[dict[str, Any]] = []
    skipped_documents: list[dict[str, Any]] = []
    document_stats: list[dict[str, Any]] = []

    for document in documents:
        document_id = str(document["document_id"])
        text = str(document.get("text", ""))
        metrics = quality_metrics(text)

        skip_reasons: list[str] = []
        if not text.strip():
            skip_reasons.append("empty_text")
        if metrics["replacement_ratio"] > args.max_replacement_ratio:
            skip_reasons.append("excessive_replacement_characters")
        if metrics["control_ratio"] > args.max_control_ratio:
            skip_reasons.append("excessive_control_characters")

        if skip_reasons:
            skipped_documents.append(
                {
                    "document_id": document_id,
                    "title": document.get("title"),
                    "character_count": len(text),
                    **metrics,
                    "reasons": skip_reasons,
                }
            )
            continue

        chunks = chunk_text(text, args.chunk_size, args.overlap)
        for index, chunk in enumerate(chunks):
            all_chunks.append(
                {
                    "chunk_id": f"{document_id}::chunk_{index:04d}",
                    "document_id": document_id,
                    "chunk_index": index,
                    "title": document.get("title"),
                    "url": document.get("url"),
                    **chunk,
                }
            )

        document_stats.append(
            {
                "document_id": document_id,
                "character_count": len(text),
                "chunk_count": len(chunks),
                **metrics,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(all_chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report = {
        "source_document_count": len(documents),
        "processed_document_count": len(document_stats),
        "skipped_document_count": len(skipped_documents),
        "chunk_count": len(all_chunks),
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "document_stats": document_stats,
        "skipped_documents": skipped_documents,
    }
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Source documents   : {len(documents)}")
    print(f"Processed documents: {len(document_stats)}")
    print(f"Skipped documents  : {len(skipped_documents)}")
    print(f"Chunks             : {len(all_chunks)}")
    print(f"Output             : {args.output.resolve()}")
    print(f"Report             : {args.report.resolve()}")
    for skipped in skipped_documents:
        print(
            f"  SKIP {skipped['document_id']}: "
            + ", ".join(skipped["reasons"])
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
