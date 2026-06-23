"""Mirror the normalized LAB19 graph into the dedicated Neo4j container."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Iterable

from dotenv import load_dotenv
from neo4j import GraphDatabase


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENTITIES = PROJECT_ROOT / "data" / "entity_registry.json"
DEFAULT_TRIPLES = PROJECT_ROOT / "data" / "triples_normalized.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entities", type=Path, default=DEFAULT_ENTITIES)
    parser.add_argument("--triples", type=Path, default=DEFAULT_TRIPLES)
    parser.add_argument("--uri", default=None)
    parser.add_argument("--user", default=None)
    parser.add_argument("--password", default=None)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Delete all nodes in this dedicated LAB19 database before import.",
    )
    return parser.parse_args()


def batches(items: list[Any], size: int) -> Iterable[list[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def prepare_nodes(entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "entity_id": item["entity_id"],
            "name": item["canonical_name"],
            "entity_type": item["entity_type"],
            "aliases": item["aliases"],
            "mention_count": int(item["mention_count"]),
        }
        for item in entities
    ]


def prepare_edges(triples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    edges = []
    for item in triples:
        evidence = item["evidence"]
        edges.append(
            {
                "edge_id": item["edge_id"],
                "subject_id": item["subject_id"],
                "object_id": item["object_id"],
                "predicate": item["predicate"],
                "support_count": int(item["support_count"]),
                "source_documents": item["source_documents"],
                "evidence_json": json.dumps(evidence, ensure_ascii=False),
                "evidence_preview": (
                    evidence[0].get("evidence", "")[:500] if evidence else ""
                ),
            }
        )
    return edges


def main() -> int:
    args = parse_args()
    load_dotenv(PROJECT_ROOT / ".env")

    uri = args.uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = args.user or os.getenv("NEO4J_USER", "neo4j")
    password = args.password or os.getenv(
        "NEO4J_PASSWORD", "lab19password"
    )

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    entities = json.loads(args.entities.read_text(encoding="utf-8"))
    triples = json.loads(args.triples.read_text(encoding="utf-8"))
    nodes = prepare_nodes(entities)
    edges = prepare_edges(triples)

    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        driver.verify_connectivity()
        with driver.session() as session:
            if args.clear:
                session.run("MATCH (n) DETACH DELETE n").consume()

            session.run(
                "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS "
                "FOR (e:Entity) REQUIRE e.entity_id IS UNIQUE"
            ).consume()
            session.run(
                "CREATE INDEX entity_name_index IF NOT EXISTS "
                "FOR (e:Entity) ON (e.name)"
            ).consume()

            for batch in batches(nodes, args.batch_size):
                session.run(
                    """
                    UNWIND $rows AS row
                    MERGE (e:Entity {entity_id: row.entity_id})
                    SET e.name = row.name,
                        e.entity_type = row.entity_type,
                        e.aliases = row.aliases,
                        e.mention_count = row.mention_count
                    """,
                    rows=batch,
                ).consume()

            for batch in batches(edges, args.batch_size):
                session.run(
                    """
                    UNWIND $rows AS row
                    MATCH (source:Entity {entity_id: row.subject_id})
                    MATCH (target:Entity {entity_id: row.object_id})
                    MERGE (source)-[r:RELATION {edge_id: row.edge_id}]->(target)
                    SET r.predicate = row.predicate,
                        r.support_count = row.support_count,
                        r.source_documents = row.source_documents,
                        r.evidence_json = row.evidence_json,
                        r.evidence_preview = row.evidence_preview
                    """,
                    rows=batch,
                ).consume()

            counts = session.run(
                """
                MATCH (n:Entity)
                WITH count(n) AS nodes
                MATCH ()-[r:RELATION]->()
                RETURN nodes, count(r) AS edges
                """
            ).single()

        print(f"Neo4j URI : {uri}")
        print(f"Nodes     : {counts['nodes']}")
        print(f"Edges     : {counts['edges']}")
        print("Browser   : http://localhost:7474")
        return 0
    finally:
        driver.close()


if __name__ == "__main__":
    raise SystemExit(main())
