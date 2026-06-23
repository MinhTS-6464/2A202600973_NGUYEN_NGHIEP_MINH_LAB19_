"""Filter raw LangExtract output to grounded, schema-valid extractions."""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path

from langextract import data_lib

from extract_corpus import PROJECT_ROOT, validate_extraction


DEFAULT_INPUT = PROJECT_ROOT / "data" / "extractions.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "extractions_valid.jsonl"
DEFAULT_REPORT = PROJECT_ROOT / "data" / "extraction_validation_report.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    reason_counts: Counter[str] = Counter()
    raw_count = 0
    valid_count = 0
    chunk_count = 0
    valid_entity_count = 0
    valid_relationship_count = 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.input.open("r", encoding="utf-8") as source,
        args.output.open("w", encoding="utf-8", newline="\n") as target,
    ):
        for line in source:
            if not line.strip():
                continue
            payload = json.loads(line)
            chunk_count += 1
            valid_extractions = []

            for extraction_dict in payload.get("extractions", []):
                raw_count += 1
                annotated = data_lib.dict_to_annotated_document(
                    {
                        "document_id": payload.get("document_id"),
                        "text": payload.get("text", ""),
                        "extractions": [copy.deepcopy(extraction_dict)],
                    }
                )
                extraction = annotated.extractions[0]
                issues = validate_extraction(extraction)
                if issues:
                    reason_counts.update(issues)
                    continue

                valid_extractions.append(extraction_dict)
                valid_count += 1
                if extraction.extraction_class == "entity":
                    valid_entity_count += 1
                elif extraction.extraction_class == "relationship":
                    valid_relationship_count += 1

            payload["extractions"] = valid_extractions
            metadata = payload.setdefault("metadata", {})
            metadata["valid_extraction_count"] = len(valid_extractions)
            target.write(json.dumps(payload, ensure_ascii=False) + "\n")

    report = {
        "chunk_count": chunk_count,
        "raw_extraction_count": raw_count,
        "valid_extraction_count": valid_count,
        "removed_extraction_count": raw_count - valid_count,
        "valid_entity_count": valid_entity_count,
        "valid_relationship_count": valid_relationship_count,
        "valid_rate_percent": round(valid_count / max(1, raw_count) * 100, 2),
        "removal_reason_counts": dict(sorted(reason_counts.items())),
    }
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Chunks              : {chunk_count}")
    print(f"Raw extractions     : {raw_count}")
    print(f"Valid extractions   : {valid_count}")
    print(f"Removed extractions : {raw_count - valid_count}")
    print(f"Valid entities      : {valid_entity_count}")
    print(f"Valid relationships : {valid_relationship_count}")
    print(f"Output              : {args.output.resolve()}")
    print(f"Report              : {args.report.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
