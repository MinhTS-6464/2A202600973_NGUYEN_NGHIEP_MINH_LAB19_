"""Extract the complete LAB19 corpus with resumable LangExtract checkpoints."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import langextract as lx
from dotenv import load_dotenv
from langextract import data_lib, prompt_validation

from extraction_schema import (
    ENTITY_CLASS,
    ENTITY_TYPES,
    EXAMPLES,
    PROMPT_DESCRIPTION,
    RELATIONSHIP_CLASS,
    RELATIONSHIP_TYPES,
    validate_schema,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHUNKS = PROJECT_ROOT / "data" / "chunks.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "extractions.jsonl"
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "extraction_manifest.json"
DEFAULT_ERRORS = PROJECT_ROOT / "data" / "extraction_errors.jsonl"
_PRINT_LOCK = threading.Lock()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--errors", type=Path, default=DEFAULT_ERRORS)
    parser.add_argument("--model", default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-char-buffer", type=int, default=3000)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most N pending chunks; useful for a smoke test.",
    )
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="Retry chunks previously recorded in the error log.",
    )
    return parser.parse_args()


def read_jsonl_ids(path: Path, id_key: str) -> set[str]:
    ids: set[str] = set()
    if not path.exists():
        return ids
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            value = item.get(id_key)
            if value:
                ids.add(str(value))
    return ids


def validate_extraction(extraction: lx.data.Extraction) -> list[str]:
    issues: list[str] = []
    attributes = extraction.attributes or {}
    if extraction.char_interval is None:
        issues.append("not_grounded")

    if extraction.extraction_class == ENTITY_CLASS:
        if not attributes.get("canonical_name"):
            issues.append("missing_canonical_name")
        if attributes.get("entity_type") not in ENTITY_TYPES:
            issues.append("invalid_entity_type")
    elif extraction.extraction_class == RELATIONSHIP_CLASS:
        for key in ("subject", "predicate", "object"):
            if not attributes.get(key):
                issues.append(f"missing_{key}")
        if attributes.get("predicate") not in RELATIONSHIP_TYPES:
            issues.append("invalid_predicate")
        for key in ("subject_type", "object_type"):
            if attributes.get(key) not in ENTITY_TYPES:
                issues.append(f"invalid_{key}")
    else:
        issues.append("invalid_extraction_class")
    return issues


def run_chunk(
    chunk: dict[str, Any],
    *,
    model: str,
    api_key: str,
    max_char_buffer: int,
    retries: int,
) -> tuple[lx.data.AnnotatedDocument, dict[str, Any]]:
    document = lx.data.Document(
        text=chunk["text"],
        document_id=chunk["chunk_id"],
        additional_context=(
            f"Parent document: {chunk['document_id']}\n"
            f"Title: {chunk.get('title', '')}\n"
            f"Source URL: {chunk.get('url', '')}"
        ),
    )

    last_error: Exception | None = None
    for attempt in range(1, retries + 2):
        started = time.perf_counter()
        try:
            result = lx.extract(
                text_or_documents=[document],
                prompt_description=PROMPT_DESCRIPTION,
                examples=EXAMPLES,
                model_id=model,
                api_key=api_key,
                temperature=0,
                max_char_buffer=max_char_buffer,
                batch_length=1,
                max_workers=1,
                extraction_passes=1,
                prompt_validation_level=(
                    prompt_validation.PromptValidationLevel.OFF
                ),
                show_progress=False,
            )
            annotated = result[0] if isinstance(result, list) else result
            elapsed = time.perf_counter() - started
            extractions = annotated.extractions or []
            issue_count = sum(
                bool(validate_extraction(extraction))
                for extraction in extractions
            )
            summary = {
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "elapsed_seconds": round(elapsed, 3),
                "attempt": attempt,
                "extraction_count": len(extractions),
                "entity_count": sum(
                    item.extraction_class == ENTITY_CLASS
                    for item in extractions
                ),
                "relationship_count": sum(
                    item.extraction_class == RELATIONSHIP_CLASS
                    for item in extractions
                ),
                "grounded_count": sum(
                    item.char_interval is not None for item in extractions
                ),
                "validation_issue_count": issue_count,
            }
            return annotated, summary
        except Exception as exc:  # Provider exceptions vary by SDK version.
            last_error = exc
            if attempt <= retries:
                time.sleep(min(2**attempt, 8))

    assert last_error is not None
    raise last_error


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        handle.flush()


def build_manifest(
    *,
    chunks: list[dict[str, Any]],
    output_path: Path,
    errors_path: Path,
    model: str,
    workers: int,
    started_at: str,
    run_summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    completed_ids = read_jsonl_ids(output_path, "document_id")
    error_ids = read_jsonl_ids(errors_path, "chunk_id")
    all_ids = {str(chunk["chunk_id"]) for chunk in chunks}

    class_counts: Counter[str] = Counter()
    predicate_counts: Counter[str] = Counter()
    extraction_count = 0
    grounded_count = 0
    validation_issue_count = 0

    if output_path.exists():
        with output_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for extraction in item.get("extractions", []):
                    extraction_count += 1
                    extraction_class = extraction.get("extraction_class", "")
                    class_counts[extraction_class] += 1
                    if extraction.get("char_interval") is not None:
                        grounded_count += 1
                    attributes = extraction.get("attributes") or {}
                    predicate = attributes.get("predicate")
                    if extraction_class == RELATIONSHIP_CLASS and predicate:
                        predicate_counts[str(predicate)] += 1
                    # Rehydrate only enough state for shared validation logic.
                    try:
                        restored = data_lib.dict_to_annotated_document(
                            {
                                "document_id": "validation",
                                "text": "",
                                "extractions": [extraction],
                            }
                        )
                        if restored.extractions and validate_extraction(
                            restored.extractions[0]
                        ):
                            validation_issue_count += 1
                    except (TypeError, ValueError):
                        validation_issue_count += 1

    return {
        "status": (
            "complete"
            if all_ids <= completed_ids
            else "running_or_incomplete"
        ),
        "started_at": started_at,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "workers": workers,
        "total_chunk_count": len(chunks),
        "completed_chunk_count": len(all_ids & completed_ids),
        "pending_chunk_count": len(all_ids - completed_ids),
        "error_chunk_count": len(error_ids - completed_ids),
        "source_document_count": len(
            {str(chunk["document_id"]) for chunk in chunks}
        ),
        "completed_document_count": len(
            {
                str(chunk["document_id"])
                for chunk in chunks
                if str(chunk["chunk_id"]) in completed_ids
            }
        ),
        "extraction_count": extraction_count,
        "entity_count": class_counts.get(ENTITY_CLASS, 0),
        "relationship_count": class_counts.get(RELATIONSHIP_CLASS, 0),
        "grounded_count": grounded_count,
        "validation_issue_count": validation_issue_count,
        "predicate_counts": dict(sorted(predicate_counts.items())),
        "latest_run_chunks": run_summaries,
    }


def main() -> int:
    args = parse_args()
    load_dotenv(PROJECT_ROOT / ".env")

    api_key = os.getenv("OPENAI_API_KEY")
    model = args.model or os.getenv("OPENAI_MODEL")
    if not api_key:
        print("[ERROR] OPENAI_API_KEY is missing.", file=sys.stderr)
        return 1
    if not model:
        print("[ERROR] OPENAI_MODEL is missing.", file=sys.stderr)
        return 1
    if args.workers <= 0 or args.max_char_buffer <= 0 or args.retries < 0:
        print("[ERROR] Invalid workers/buffer/retries value.", file=sys.stderr)
        return 1

    schema_errors = validate_schema()
    if schema_errors:
        print("[ERROR] Extraction schema is invalid:", file=sys.stderr)
        for error in schema_errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    try:
        chunks = json.loads(args.chunks.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[ERROR] Cannot read chunks: {exc}", file=sys.stderr)
        return 1

    completed_ids = read_jsonl_ids(args.output, "document_id")
    failed_ids = read_jsonl_ids(args.errors, "chunk_id")
    pending = [
        chunk
        for chunk in chunks
        if chunk["chunk_id"] not in completed_ids
        and (args.retry_errors or chunk["chunk_id"] not in failed_ids)
    ]
    if args.limit is not None:
        pending = pending[: args.limit]

    started_at = datetime.now(timezone.utc).isoformat()
    print(f"Model             : {model}")
    print(f"Workers           : {args.workers}")
    print(f"Total chunks      : {len(chunks)}")
    print(f"Already completed : {len(completed_ids)}")
    print(f"Pending this run  : {len(pending)}")
    print(f"Output            : {args.output.resolve()}")

    if not pending:
        manifest = build_manifest(
            chunks=chunks,
            output_path=args.output,
            errors_path=args.errors,
            model=model,
            workers=args.workers,
            started_at=started_at,
            run_summaries=[],
        )
        args.manifest.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print("No pending chunks.")
        return 0

    run_summaries: list[dict[str, Any]] = []
    failures = 0
    run_started = time.perf_counter()

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_map: dict[Future[Any], dict[str, Any]] = {
            executor.submit(
                run_chunk,
                chunk,
                model=model,
                api_key=api_key,
                max_char_buffer=args.max_char_buffer,
                retries=args.retries,
            ): chunk
            for chunk in pending
        }

        for completed_index, future in enumerate(
            as_completed(future_map), start=1
        ):
            chunk = future_map[future]
            try:
                annotated, summary = future.result()
                payload = data_lib.annotated_document_to_dict(annotated)
                payload["metadata"] = {
                    "parent_document_id": chunk["document_id"],
                    "chunk_index": chunk["chunk_index"],
                    "start_char": chunk["start_char"],
                    "end_char": chunk["end_char"],
                    "title": chunk.get("title"),
                    "url": chunk.get("url"),
                    **summary,
                }
                append_jsonl(args.output, payload)
                run_summaries.append(summary)
                message = (
                    f"[{completed_index}/{len(pending)}] "
                    f"{chunk['chunk_id']} OK "
                    f"ext={summary['extraction_count']} "
                    f"grounded={summary['grounded_count']} "
                    f"time={summary['elapsed_seconds']}s"
                )
            except Exception as exc:
                failures += 1
                append_jsonl(
                    args.errors,
                    {
                        "chunk_id": chunk["chunk_id"],
                        "document_id": chunk["document_id"],
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                )
                message = (
                    f"[{completed_index}/{len(pending)}] "
                    f"{chunk['chunk_id']} ERROR "
                    f"{type(exc).__name__}: {exc}"
                )

            with _PRINT_LOCK:
                print(message, flush=True)

            if completed_index % 10 == 0 or completed_index == len(pending):
                manifest = build_manifest(
                    chunks=chunks,
                    output_path=args.output,
                    errors_path=args.errors,
                    model=model,
                    workers=args.workers,
                    started_at=started_at,
                    run_summaries=run_summaries[-20:],
                )
                args.manifest.parent.mkdir(parents=True, exist_ok=True)
                args.manifest.write_text(
                    json.dumps(manifest, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

    elapsed = time.perf_counter() - run_started
    print(f"Run time : {elapsed:.1f}s")
    print(f"Failures : {failures}")
    print(f"Manifest : {args.manifest.resolve()}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
