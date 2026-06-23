"""Convert validated LangExtract relationships into provenance-rich triples."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "extractions_valid.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "triples_raw.json"
DEFAULT_REPORT = PROJECT_ROOT / "data" / "triples_raw_report.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser.parse_args()


def interval_positions(
    extraction: dict[str, Any],
    chunk_start: int,
) -> tuple[int | None, int | None, int | None, int | None]:
    interval = extraction.get("char_interval") or {}
    local_start = interval.get("start_pos")
    local_end = interval.get("end_pos")
    if local_start is None or local_end is None:
        return None, None, None, None
    return (
        int(local_start),
        int(local_end),
        chunk_start + int(local_start),
        chunk_start + int(local_end),
    )


def main() -> int:
    args = parse_args()
    triples: list[dict[str, Any]] = []
    predicate_counts: Counter[str] = Counter()
    document_counts: Counter[str] = Counter()

    with args.input.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            metadata = payload.get("metadata") or {}
            chunk_start = int(metadata.get("start_char", 0))

            for extraction_index, extraction in enumerate(
                payload.get("extractions", [])
            ):
                if extraction.get("extraction_class") != "relationship":
                    continue

                attributes = extraction.get("attributes") or {}
                subject = str(attributes.get("subject", "")).strip()
                predicate = str(attributes.get("predicate", "")).strip()
                object_value = str(attributes.get("object", "")).strip()
                if not subject or not predicate or not object_value:
                    continue

                (
                    local_start,
                    local_end,
                    global_start,
                    global_end,
                ) = interval_positions(extraction, chunk_start)

                triple = {
                    "triple_id": f"triple_{len(triples) + 1:06d}",
                    "subject": subject,
                    "subject_type": attributes["subject_type"],
                    "predicate": predicate,
                    "object": object_value,
                    "object_type": attributes["object_type"],
                    "evidence": extraction.get("extraction_text", ""),
                    "document_id": metadata.get("parent_document_id"),
                    "chunk_id": payload.get("document_id"),
                    "chunk_index": metadata.get("chunk_index"),
                    "title": metadata.get("title"),
                    "url": metadata.get("url"),
                    "local_start_char": local_start,
                    "local_end_char": local_end,
                    "document_start_char": global_start,
                    "document_end_char": global_end,
                }
                triples.append(triple)
                predicate_counts[predicate] += 1
                document_counts[str(metadata.get("parent_document_id"))] += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(triples, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report = {
        "triple_count": len(triples),
        "document_count": len(document_counts),
        "predicate_counts": dict(sorted(predicate_counts.items())),
        "triples_per_document": dict(sorted(document_counts.items())),
    }
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Triples   : {len(triples)}")
    print(f"Documents : {len(document_counts)}")
    print(f"Output    : {args.output.resolve()}")
    print(f"Report    : {args.report.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
