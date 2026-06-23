"""Build and validate the LAB19 NetworkX knowledge graph."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import networkx as nx


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENTITIES = PROJECT_ROOT / "data" / "entity_registry.json"
DEFAULT_TRIPLES = PROJECT_ROOT / "data" / "triples_normalized.json"
DEFAULT_GRAPH = PROJECT_ROOT / "data" / "graph.graphml"
DEFAULT_STATS = PROJECT_ROOT / "data" / "graph_stats.json"
DEFAULT_TOP_NODES = PROJECT_ROOT / "outputs" / "top_entities.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entities", type=Path, default=DEFAULT_ENTITIES)
    parser.add_argument("--triples", type=Path, default=DEFAULT_TRIPLES)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--stats", type=Path, default=DEFAULT_STATS)
    parser.add_argument("--top-nodes", type=Path, default=DEFAULT_TOP_NODES)
    return parser.parse_args()


def graphml_text(value: Any) -> str:
    """Serialize nested/list values because GraphML supports scalar attrs."""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def build_graph(
    entities: list[dict[str, Any]],
    triples: list[dict[str, Any]],
) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph(
        name="LAB19 EV Industry Knowledge Graph",
        description=(
            "Knowledge graph extracted with LangExtract and OpenAI from "
            "the LAB19 electric-vehicle corpus."
        ),
    )

    for entity in entities:
        graph.add_node(
            entity["entity_id"],
            name=entity["canonical_name"],
            entity_type=entity["entity_type"],
            aliases=graphml_text(entity["aliases"]),
            mention_count=int(entity["mention_count"]),
        )

    for triple in triples:
        graph.add_edge(
            triple["subject_id"],
            triple["object_id"],
            key=triple["edge_id"],
            edge_id=triple["edge_id"],
            predicate=triple["predicate"],
            support_count=int(triple["support_count"]),
            source_documents=graphml_text(triple["source_documents"]),
            evidence=graphml_text(triple["evidence"]),
        )

    return graph


def validate_graph(
    graph: nx.MultiDiGraph,
    entities: list[dict[str, Any]],
    triples: list[dict[str, Any]],
) -> None:
    if graph.number_of_nodes() != len(entities):
        raise ValueError("Graph node count does not match entity registry.")
    if graph.number_of_edges() != len(triples):
        raise ValueError("Graph edge count does not match normalized triples.")

    for triple in triples:
        if triple["subject_id"] not in graph:
            raise ValueError(f"Missing subject node: {triple['subject_id']}")
        if triple["object_id"] not in graph:
            raise ValueError(f"Missing object node: {triple['object_id']}")
        if not triple["evidence"]:
            raise ValueError(f"Edge has no evidence: {triple['edge_id']}")


def graph_statistics(graph: nx.MultiDiGraph) -> dict[str, Any]:
    undirected = nx.Graph(graph.to_undirected())
    weak_components = list(nx.weakly_connected_components(graph))
    isolates = list(nx.isolates(graph))

    top_nodes = []
    for node_id, degree in sorted(
        graph.degree,
        key=lambda item: item[1],
        reverse=True,
    )[:50]:
        data = graph.nodes[node_id]
        top_nodes.append(
            {
                "entity_id": node_id,
                "name": data["name"],
                "entity_type": data["entity_type"],
                "degree": int(degree),
                "in_degree": int(graph.in_degree(node_id)),
                "out_degree": int(graph.out_degree(node_id)),
                "mention_count": int(data["mention_count"]),
            }
        )

    return {
        "node_count": graph.number_of_nodes(),
        "edge_count": graph.number_of_edges(),
        "self_loop_count": nx.number_of_selfloops(graph),
        "isolate_count": len(isolates),
        "connected_node_count": graph.number_of_nodes() - len(isolates),
        "weak_component_count": len(weak_components),
        "largest_weak_component_size": (
            max(map(len, weak_components)) if weak_components else 0
        ),
        "density": nx.density(graph),
        "average_degree": (
            sum(dict(graph.degree()).values()) / graph.number_of_nodes()
            if graph.number_of_nodes()
            else 0
        ),
        "node_types": dict(
            sorted(
                Counter(
                    data["entity_type"]
                    for _, data in graph.nodes(data=True)
                ).items()
            )
        ),
        "edge_predicates": dict(
            sorted(
                Counter(
                    data["predicate"]
                    for _, _, data in graph.edges(data=True)
                ).items()
            )
        ),
        "top_nodes_by_degree": top_nodes,
        "largest_component_average_clustering": (
            nx.average_clustering(
                undirected.subgraph(max(weak_components, key=len))
            )
            if weak_components
            else 0
        ),
    }


def write_top_nodes_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "entity_id",
        "name",
        "entity_type",
        "degree",
        "in_degree",
        "out_degree",
        "mention_count",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    entities = json.loads(args.entities.read_text(encoding="utf-8"))
    triples = json.loads(args.triples.read_text(encoding="utf-8"))

    graph = build_graph(entities, triples)
    validate_graph(graph, entities, triples)
    stats = graph_statistics(graph)

    args.graph.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(graph, args.graph, infer_numeric_types=True)
    args.stats.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_top_nodes_csv(args.top_nodes, stats["top_nodes_by_degree"])

    print(f"Nodes                    : {stats['node_count']}")
    print(f"Edges                    : {stats['edge_count']}")
    print(f"Connected nodes          : {stats['connected_node_count']}")
    print(f"Isolates                 : {stats['isolate_count']}")
    print(f"Weak components          : {stats['weak_component_count']}")
    print(
        "Largest weak component   : "
        f"{stats['largest_weak_component_size']}"
    )
    print(f"GraphML                  : {args.graph.resolve()}")
    print(f"Statistics               : {args.stats.resolve()}")
    print(f"Top entities CSV         : {args.top_nodes.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
