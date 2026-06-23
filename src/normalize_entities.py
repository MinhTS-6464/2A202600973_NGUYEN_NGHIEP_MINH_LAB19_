"""Normalize, deduplicate, and aggregate LAB19 knowledge-graph triples."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "triples_raw.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "triples_normalized.json"
DEFAULT_ENTITIES = PROJECT_ROOT / "data" / "entity_registry.json"
DEFAULT_REPORT = PROJECT_ROOT / "data" / "normalization_report.json"

FUZZY_TYPES = {
    "COMPANY",
    "ORGANIZATION",
    "PERSON",
    "PRODUCT",
    "TECHNOLOGY",
    "LOCATION",
    "POLICY",
}

# Lowercase normalized alias -> preferred graph label.
MANUAL_ALIASES = {
    "u s": "United States",
    "us": "United States",
    "usa": "United States",
    "united states of america": "United States",
    "u s market": "United States market",
    "the us": "United States",
    "the united states": "United States",
    "uk": "United Kingdom",
    "u k": "United Kingdom",
    "the united kingdom": "United Kingdom",
    "eu": "European Union",
    "the european union": "European Union",
    "ev": "electric vehicle",
    "evs": "electric vehicles",
    "electric cars": "electric vehicles",
    "electric car": "electric vehicle",
    "bev": "battery electric vehicle",
    "bevs": "battery electric vehicles",
    "phev": "plug-in hybrid electric vehicle",
    "phevs": "plug-in hybrid electric vehicles",
    "ice vehicle": "internal combustion engine vehicle",
    "ice vehicles": "internal combustion engine vehicles",
    "nio": "NIO",
    "zeekr": "ZEEKR",
    "gm": "General Motors",
    "general motors company": "General Motors",
    "ree automotive": "REE Automotive",
    "ree": "REE Automotive",
    "tesla inc": "Tesla",
    "tesla motors": "Tesla",
    "ford motor company": "Ford",
    "volkswagen group": "Volkswagen",
    "inflation reduction act of 2022": "Inflation Reduction Act",
    "zero emission vehicle regulations": "ZEV regulations",
    "zero emission vehicle zev regulations": "ZEV regulations",
    "president biden": "Joe Biden",
    "biden": "Joe Biden",
    "president xi": "Xi Jinping",
    "musk": "Elon Musk",
}

COMPANY_SUFFIXES = re.compile(
    r"\b(?:incorporated|inc|corp|corporation|company|co|ltd|limited|plc)\b",
    flags=re.IGNORECASE,
)
LEADING_ARTICLE = re.compile(r"^(?:the|a|an)\s+", flags=re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--entities", type=Path, default=DEFAULT_ENTITIES)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--fuzzy-threshold", type=float, default=0.965)
    return parser.parse_args()


def clean_display_name(value: str) -> str:
    value = unicodedata.normalize("NFKC", str(value))
    value = value.replace("�s", "'s").replace("’s", "'s")
    value = value.replace("\ufffd", "")
    value = re.sub(r"\s+", " ", value).strip()
    return value.strip(" \t\r\n.,;:\"'")


def normalized_key(value: str, entity_type: str) -> str:
    value = clean_display_name(value)
    value = value.replace("&", " and ")
    value = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", value)
    value = value.casefold()
    value = value.replace("’", "'")
    value = re.sub(r"['’]s\b", "", value)
    value = re.sub(r"[^a-z0-9%$€£¥₫]+", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    value = LEADING_ARTICLE.sub("", value)
    if entity_type == "COMPANY":
        value = COMPANY_SUFFIXES.sub(" ", value)
        value = re.sub(r"\s+", " ", value).strip()
    return value


def alias_target(name: str, entity_type: str) -> str | None:
    key = normalized_key(name, entity_type)
    return MANUAL_ALIASES.get(key)


class UnionFind:
    def __init__(self, values: list[str]):
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        root = value
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[value] != value:
            parent = self.parent[value]
            self.parent[value] = root
            value = parent
        return root

    def union(self, first: str, second: str) -> None:
        first_root = self.find(first)
        second_root = self.find(second)
        if first_root != second_root:
            self.parent[second_root] = first_root


def fuzzy_compatible(first: str, second: str, threshold: float) -> bool:
    if not first or not second or first == second:
        return first == second
    # A one-digit change can alter a year, price, model, capacity, or target.
    # Only exact/manual normalization may merge names containing numbers.
    if any(char.isdigit() for char in first + second):
        return False
    shorter, longer = sorted((first, second), key=len)
    if len(shorter) < 4:
        return False
    if len(shorter) / len(longer) < 0.82:
        return False
    if shorter[0] != longer[0]:
        return False
    return SequenceMatcher(None, shorter, longer).ratio() >= threshold


def choose_canonical(
    members: list[str],
    counts: Counter[str],
    entity_type: str,
) -> str:
    manual = [
        alias_target(member, entity_type)
        for member in members
        if alias_target(member, entity_type)
    ]
    if manual:
        return Counter(manual).most_common(1)[0][0]
    return sorted(
        members,
        key=lambda value: (
            -counts[value],
            len(clean_display_name(value)),
            clean_display_name(value).casefold(),
        ),
    )[0]


def build_alias_map(
    endpoint_counts: dict[str, Counter[str]],
    threshold: float,
) -> tuple[dict[tuple[str, str], str], list[dict[str, Any]]]:
    alias_map: dict[tuple[str, str], str] = {}
    registry: list[dict[str, Any]] = []

    for entity_type, counts in endpoint_counts.items():
        names = list(counts)
        key_groups: dict[str, list[str]] = defaultdict(list)
        for name in names:
            manual = alias_target(name, entity_type)
            key = normalized_key(manual or name, entity_type)
            key_groups[key].append(name)

        keys = list(key_groups)
        union_find = UnionFind(keys)

        if entity_type in FUZZY_TYPES:
            buckets: dict[tuple[str, int], list[str]] = defaultdict(list)
            for key in keys:
                if key:
                    buckets[(key[0], len(key) // 4)].append(key)

            compared: set[tuple[str, str]] = set()
            for (first_char, length_bucket), bucket_keys in buckets.items():
                candidates = list(bucket_keys)
                candidates.extend(
                    buckets.get((first_char, length_bucket - 1), [])
                )
                candidates.extend(
                    buckets.get((first_char, length_bucket + 1), [])
                )
                for first in bucket_keys:
                    for second in candidates:
                        pair = tuple(sorted((first, second)))
                        if first == second or pair in compared:
                            continue
                        compared.add(pair)
                        if fuzzy_compatible(first, second, threshold):
                            union_find.union(first, second)

        clusters: dict[str, list[str]] = defaultdict(list)
        for key, group_names in key_groups.items():
            clusters[union_find.find(key)].extend(group_names)

        for members in clusters.values():
            canonical = choose_canonical(members, counts, entity_type)
            canonical = clean_display_name(canonical)
            aliases = sorted(
                {clean_display_name(member) for member in members},
                key=str.casefold,
            )
            mentions = sum(counts[member] for member in members)
            entity_id = (
                f"{entity_type.lower()}:"
                f"{normalized_key(canonical, entity_type).replace(' ', '_')}"
            )
            registry.append(
                {
                    "entity_id": entity_id,
                    "canonical_name": canonical,
                    "entity_type": entity_type,
                    "aliases": aliases,
                    "mention_count": mentions,
                }
            )
            for member in members:
                alias_map[(entity_type, member)] = canonical

    registry.sort(
        key=lambda item: (
            item["entity_type"],
            item["canonical_name"].casefold(),
        )
    )
    return alias_map, registry


def main() -> int:
    args = parse_args()
    triples = json.loads(args.input.read_text(encoding="utf-8"))

    endpoint_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for triple in triples:
        endpoint_counts[triple["subject_type"]][triple["subject"]] += 1
        endpoint_counts[triple["object_type"]][triple["object"]] += 1

    alias_map, registry = build_alias_map(
        endpoint_counts, args.fuzzy_threshold
    )
    registry_lookup = {
        (item["entity_type"], item["canonical_name"]): item["entity_id"]
        for item in registry
    }

    # Aggregate identical normalized edges while preserving all evidence.
    edge_groups: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for triple in triples:
        subject = alias_map[
            (triple["subject_type"], triple["subject"])
        ]
        object_value = alias_map[
            (triple["object_type"], triple["object"])
        ]
        key = (
            triple["subject_type"],
            subject,
            triple["predicate"],
            triple["object_type"],
            object_value,
        )
        evidence = {
            field: triple.get(field)
            for field in (
                "evidence",
                "document_id",
                "chunk_id",
                "chunk_index",
                "title",
                "url",
                "local_start_char",
                "local_end_char",
                "document_start_char",
                "document_end_char",
            )
        }

        if key not in edge_groups:
            edge_groups[key] = {
                "subject_id": registry_lookup[
                    (triple["subject_type"], subject)
                ],
                "subject": subject,
                "subject_type": triple["subject_type"],
                "predicate": triple["predicate"],
                "object_id": registry_lookup[
                    (triple["object_type"], object_value)
                ],
                "object": object_value,
                "object_type": triple["object_type"],
                "evidence": [],
            }

        existing_evidence = edge_groups[key]["evidence"]
        evidence_signature = (
            evidence["chunk_id"],
            evidence["evidence"],
            evidence["local_start_char"],
        )
        if not any(
            (
                item["chunk_id"],
                item["evidence"],
                item["local_start_char"],
            )
            == evidence_signature
            for item in existing_evidence
        ):
            existing_evidence.append(evidence)

    normalized_triples = []
    for index, edge in enumerate(edge_groups.values(), start=1):
        edge["edge_id"] = f"edge_{index:06d}"
        edge["support_count"] = len(edge["evidence"])
        edge["source_documents"] = sorted(
            {
                item["document_id"]
                for item in edge["evidence"]
                if item.get("document_id")
            }
        )
        normalized_triples.append(edge)

    normalized_triples.sort(
        key=lambda item: (
            item["subject"].casefold(),
            item["predicate"],
            item["object"].casefold(),
        )
    )

    args.output.write_text(
        json.dumps(normalized_triples, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    args.entities.write_text(
        json.dumps(registry, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    original_entity_count = sum(len(counts) for counts in endpoint_counts.values())
    alias_merge_count = original_entity_count - len(registry)
    report = {
        "raw_triple_count": len(triples),
        "normalized_edge_count": len(normalized_triples),
        "duplicate_edge_count": len(triples) - len(normalized_triples),
        "raw_typed_entity_count": original_entity_count,
        "canonical_entity_count": len(registry),
        "merged_alias_count": alias_merge_count,
        "fuzzy_threshold": args.fuzzy_threshold,
        "entities_by_type": dict(
            sorted(Counter(item["entity_type"] for item in registry).items())
        ),
        "edges_by_predicate": dict(
            sorted(
                Counter(
                    item["predicate"] for item in normalized_triples
                ).items()
            )
        ),
    }
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Raw triples        : {len(triples)}")
    print(f"Normalized edges   : {len(normalized_triples)}")
    print(f"Raw typed entities : {original_entity_count}")
    print(f"Canonical entities : {len(registry)}")
    print(f"Merged aliases     : {alias_merge_count}")
    print(f"Triples output     : {args.output.resolve()}")
    print(f"Entity registry    : {args.entities.resolve()}")
    print(f"Report             : {args.report.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
