"""Create readable PNG visualizations from the LAB19 NetworkX graph."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GRAPH = PROJECT_ROOT / "data" / "graph.graphml"
DEFAULT_OVERVIEW = PROJECT_ROOT / "outputs" / "graph.png"
DEFAULT_EGO = PROJECT_ROOT / "outputs" / "graph_tesla_2hop.png"

TYPE_COLORS = {
    "COMPANY": "#4C78A8",
    "ORGANIZATION": "#9C755F",
    "PERSON": "#EDC948",
    "PRODUCT": "#54A24B",
    "TECHNOLOGY": "#72B7B2",
    "LOCATION": "#F58518",
    "POLICY": "#E45756",
    "FINANCIAL_METRIC": "#B279A2",
    "MARKET_METRIC": "#FF9DA6",
    "MARKET_CONCEPT": "#79706E",
    "DATE": "#8CD17D",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--overview", type=Path, default=DEFAULT_OVERVIEW)
    parser.add_argument("--ego-output", type=Path, default=DEFAULT_EGO)
    parser.add_argument("--center", default="Tesla")
    parser.add_argument("--overview-nodes", type=int, default=36)
    parser.add_argument("--ego-nodes", type=int, default=45)
    return parser.parse_args()


def select_connected_overview(
    graph: nx.MultiDiGraph,
    max_nodes: int,
) -> nx.MultiDiGraph:
    """Select high-degree hubs plus their strongest connected neighbors."""
    ranked = sorted(graph.degree, key=lambda item: item[1], reverse=True)
    selected: set[str] = set()

    for hub, _ in ranked:
        if len(selected) >= max_nodes:
            break
        selected.add(hub)
        neighbors = set(graph.predecessors(hub)) | set(graph.successors(hub))
        neighbors = sorted(
            neighbors,
            key=lambda node: graph.degree(node),
            reverse=True,
        )
        for neighbor in neighbors[:5]:
            if len(selected) >= max_nodes:
                break
            selected.add(neighbor)

    return graph.subgraph(selected).copy()


def find_node_by_name(graph: nx.MultiDiGraph, name: str) -> str:
    exact = [
        node_id
        for node_id, data in graph.nodes(data=True)
        if str(data.get("name", "")).casefold() == name.casefold()
    ]
    if not exact:
        raise ValueError(f"Entity not found in graph: {name}")
    return max(exact, key=lambda node_id: graph.degree(node_id))


def select_ego_graph(
    graph: nx.MultiDiGraph,
    center_name: str,
    max_nodes: int,
) -> tuple[nx.MultiDiGraph, str]:
    center = find_node_by_name(graph, center_name)
    distances = nx.single_source_shortest_path_length(
        graph.to_undirected(),
        center,
        cutoff=2,
    )
    candidates = sorted(
        distances,
        key=lambda node: (
            distances[node],
            -graph.degree(node),
        ),
    )[:max_nodes]
    return graph.subgraph(candidates).copy(), center


def simple_graph(graph: nx.MultiDiGraph) -> nx.DiGraph:
    """Collapse parallel edges only for drawing, preserving edge counts."""
    simple = nx.DiGraph()
    simple.add_nodes_from(graph.nodes(data=True))
    for source, target, data in graph.edges(data=True):
        if simple.has_edge(source, target):
            simple[source][target]["edge_count"] += 1
            simple[source][target]["predicates"].add(data["predicate"])
        else:
            simple.add_edge(
                source,
                target,
                edge_count=1,
                predicates={data["predicate"]},
            )
    return simple


def draw_graph(
    graph: nx.MultiDiGraph,
    output_path: Path,
    title: str,
    *,
    center: str | None = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    drawing_graph = simple_graph(graph)
    position = nx.spring_layout(
        drawing_graph.to_undirected(),
        seed=42,
        k=1.35,
        iterations=250,
        weight=None,
    )

    degrees = dict(drawing_graph.degree())
    node_sizes = [
        450 + min(2600, degrees[node_id] * 95)
        for node_id in drawing_graph.nodes
    ]
    node_colors = [
        TYPE_COLORS.get(
            drawing_graph.nodes[node_id].get("entity_type", ""),
            "#CCCCCC",
        )
        for node_id in drawing_graph.nodes
    ]
    edge_widths = [
        0.7 + min(2.3, data["edge_count"] * 0.45)
        for _, _, data in drawing_graph.edges(data=True)
    ]
    labels = {
        node_id: drawing_graph.nodes[node_id].get("name", node_id)
        for node_id in drawing_graph.nodes
    }

    figure, axis = plt.subplots(figsize=(20, 14))
    nx.draw_networkx_nodes(
        drawing_graph,
        position,
        node_size=node_sizes,
        node_color=node_colors,
        edgecolors=[
            "#111111" if node_id == center else "#FFFFFF"
            for node_id in drawing_graph.nodes
        ],
        linewidths=[
            2.8 if node_id == center else 0.8
            for node_id in drawing_graph.nodes
        ],
        alpha=0.94,
        ax=axis,
    )
    nx.draw_networkx_edges(
        drawing_graph,
        position,
        width=edge_widths,
        alpha=0.28,
        arrows=True,
        arrowsize=13,
        connectionstyle="arc3,rad=0.06",
        ax=axis,
    )
    nx.draw_networkx_labels(
        drawing_graph,
        position,
        labels=labels,
        font_size=8,
        font_weight="medium",
        ax=axis,
    )

    present_types = sorted(
        {
            data.get("entity_type", "")
            for _, data in drawing_graph.nodes(data=True)
        }
    )
    legend = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label=entity_type.replace("_", " ").title(),
            markerfacecolor=TYPE_COLORS.get(entity_type, "#CCCCCC"),
            markersize=10,
        )
        for entity_type in present_types
    ]
    axis.legend(
        handles=legend,
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
        frameon=False,
        title="Entity type",
    )
    axis.set_title(
        f"{title}\n"
        f"{drawing_graph.number_of_nodes()} nodes, "
        f"{graph.number_of_edges()} relationships",
        fontsize=18,
        pad=18,
    )
    axis.axis("off")
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def main() -> int:
    args = parse_args()
    graph = nx.read_graphml(args.graph, force_multigraph=True)

    overview = select_connected_overview(graph, args.overview_nodes)
    draw_graph(
        overview,
        args.overview,
        "LAB19 Knowledge Graph — Important Connected Entities",
    )

    ego, center = select_ego_graph(
        graph,
        args.center,
        args.ego_nodes,
    )
    draw_graph(
        ego,
        args.ego_output,
        f"LAB19 Knowledge Graph — 2-hop Neighborhood of {args.center}",
        center=center,
    )

    print(f"Overview nodes : {overview.number_of_nodes()}")
    print(f"Overview edges : {overview.number_of_edges()}")
    print(f"Ego center     : {args.center} ({center})")
    print(f"Ego nodes      : {ego.number_of_nodes()}")
    print(f"Ego edges      : {ego.number_of_edges()}")
    print(f"Overview image : {args.overview.resolve()}")
    print(f"Ego image      : {args.ego_output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
