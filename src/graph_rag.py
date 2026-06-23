"""Answer questions with entity linking and 2-hop NetworkX retrieval."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import networkx as nx

from rag_common import (
    PROJECT_ROOT,
    answer_with_context_details,
    load_openai_config,
    normalize_text,
    parse_json_attribute,
)


DEFAULT_GRAPH = PROJECT_ROOT / "data" / "graph.graphml"


@dataclass(frozen=True)
class Seed:
    node_id: str
    name: str
    score: float
    matched_alias: str


class GraphRAG:
    def __init__(self, graph_path: Path = DEFAULT_GRAPH):
        self.graph = nx.read_graphml(graph_path, force_multigraph=True)
        self.aliases: dict[str, list[tuple[str, str]]] = {}
        for node_id, data in self.graph.nodes(data=True):
            names = [str(data.get("name", node_id))]
            names.extend(parse_json_attribute(data.get("aliases"), []))
            for alias in set(names):
                key = normalize_text(alias)
                if key:
                    self.aliases.setdefault(key, []).append((node_id, alias))

    def link_entities(
        self,
        question: str,
        *,
        max_seeds: int = 5,
        fuzzy_threshold: float = 0.84,
    ) -> list[Seed]:
        normalized_question = normalize_text(question)
        candidates: dict[str, Seed] = {}

        for normalized_alias, matches in self.aliases.items():
            if len(normalized_alias) < 2:
                continue
            if normalized_alias in normalized_question:
                for node_id, alias in matches:
                    degree_bonus = min(self.graph.degree(node_id), 100) / 1000
                    score = 1.0 + len(normalized_alias) / 100 + degree_bonus
                    current = candidates.get(node_id)
                    seed = Seed(
                        node_id,
                        str(self.graph.nodes[node_id].get("name", node_id)),
                        score,
                        alias,
                    )
                    if current is None or seed.score > current.score:
                        candidates[node_id] = seed

        if not candidates:
            words = normalized_question.split()
            phrases = {
                " ".join(words[start:end])
                for start in range(len(words))
                for end in range(start + 1, min(len(words), start + 5) + 1)
            }
            for normalized_alias, matches in self.aliases.items():
                if len(normalized_alias) < 4:
                    continue
                best = max(
                    (
                        SequenceMatcher(
                            None, normalized_alias, phrase
                        ).ratio()
                        for phrase in phrases
                    ),
                    default=0,
                )
                if best < fuzzy_threshold:
                    continue
                for node_id, alias in matches:
                    score = best + min(self.graph.degree(node_id), 100) / 1000
                    seed = Seed(
                        node_id,
                        str(self.graph.nodes[node_id].get("name", node_id)),
                        score,
                        alias,
                    )
                    current = candidates.get(node_id)
                    if current is None or seed.score > current.score:
                        candidates[node_id] = seed

        ranked = sorted(
            candidates.values(),
            key=lambda seed: seed.score,
            reverse=True,
        )
        unique_names: set[str] = set()
        unique_seeds: list[Seed] = []
        for seed in ranked:
            name_key = normalize_text(seed.name)
            if name_key in unique_names:
                continue
            unique_names.add(name_key)
            unique_seeds.append(seed)
            if len(unique_seeds) >= max_seeds:
                break
        return unique_seeds

    def retrieve(
        self,
        question: str,
        *,
        hops: int = 2,
        max_seeds: int = 5,
        max_nodes: int = 60,
        max_edges: int = 45,
    ) -> dict[str, Any]:
        seeds = self.link_entities(question, max_seeds=max_seeds)
        if not seeds:
            return {"seeds": [], "nodes": [], "facts": [], "context": ""}

        undirected = self.graph.to_undirected()
        distances: dict[str, int] = {}
        for seed in seeds:
            for node_id, distance in nx.single_source_shortest_path_length(
                undirected, seed.node_id, cutoff=hops
            ).items():
                distances[node_id] = min(
                    distances.get(node_id, distance), distance
                )

        ranked_nodes = sorted(
            distances,
            key=lambda node_id: (
                distances[node_id],
                -self.graph.degree(node_id),
            ),
        )[:max_nodes]
        node_set = set(ranked_nodes)

        seed_ids = {seed.node_id for seed in seeds}
        question_terms = {
            term for term in normalize_text(question).split() if len(term) > 2
        }
        edge_candidates = []
        for source, target, key, data in self.graph.edges(
            keys=True, data=True
        ):
            if source not in node_set or target not in node_set:
                continue
            support = int(data.get("support_count", 1))
            distance_score = distances[source] + distances[target]
            lexical_text = normalize_text(
                " ".join(
                    [
                        str(self.graph.nodes[source].get("name", source)),
                        str(data.get("predicate", "")),
                        str(self.graph.nodes[target].get("name", target)),
                    ]
                )
            )
            lexical_overlap = sum(
                term in lexical_text for term in question_terms
            )
            touched_seeds = int(source in seed_ids) + int(target in seed_ids)
            direct_seed_bonus = touched_seeds * 22
            unrelated_direct_penalty = 0
            if touched_seeds == 1:
                seed_node = source if source in seed_ids else target
                other_node = target if source in seed_ids else source
                seed_terms = set(
                    normalize_text(
                        self.graph.nodes[seed_node].get("name", seed_node)
                    ).split()
                )
                other_text = normalize_text(
                    " ".join(
                        [
                            str(
                                self.graph.nodes[other_node].get(
                                    "name", other_node
                                )
                            ),
                            str(data.get("predicate", "")),
                        ]
                    )
                )
                remaining_terms = question_terms - seed_terms
                if not any(term in other_text for term in remaining_terms):
                    unrelated_direct_penalty = 24
            score = (
                support * 3
                + direct_seed_bonus
                + lexical_overlap * 5
                - distance_score * 4
                - unrelated_direct_penalty
            )
            edge_candidates.append((score, source, target, key, data))

        edge_candidates.sort(key=lambda item: item[0], reverse=True)
        facts = []
        context_lines = []
        for _, source, target, key, data in edge_candidates[:max_edges]:
            source_name = self.graph.nodes[source].get("name", source)
            target_name = self.graph.nodes[target].get("name", target)
            predicate = data.get("predicate", "RELATED_TO")
            evidence_records = parse_json_attribute(data.get("evidence"), [])
            citations = []
            excerpts = []
            for evidence in evidence_records[:2]:
                document_id = evidence.get("document_id")
                if document_id:
                    citations.append(document_id)
                text = str(evidence.get("evidence", "")).strip()
                if text:
                    excerpts.append(text)
            citation_text = " ".join(
                f"[{document_id}]" for document_id in dict.fromkeys(citations)
            )
            fact = (
                f"({source_name}) -[{predicate}]-> ({target_name}) "
                f"{citation_text}"
            ).strip()
            facts.append(
                {
                    "edge_id": data.get("edge_id", key),
                    "subject": source_name,
                    "predicate": predicate,
                    "object": target_name,
                    "citations": list(dict.fromkeys(citations)),
                    "evidence": excerpts,
                }
            )
            context_lines.append(fact)
            for excerpt in excerpts:
                context_lines.append(f"Evidence: {excerpt}")

        return {
            "seeds": [
                {
                    "node_id": seed.node_id,
                    "name": seed.name,
                    "score": round(seed.score, 4),
                    "matched_alias": seed.matched_alias,
                }
                for seed in seeds
            ],
            "nodes": ranked_nodes,
            "facts": facts,
            "context": "\n".join(context_lines),
        }

    def answer(self, question: str, **retrieve_kwargs: Any) -> dict[str, Any]:
        retrieval = self.retrieve(question, **retrieve_kwargs)
        if not retrieval["context"]:
            return {
                **retrieval,
                "question": question,
                "answer": (
                    "Không tìm thấy thực thể phù hợp trong knowledge graph."
                ),
            }

        client, model, _ = load_openai_config()
        generation = answer_with_context_details(
            client,
            model,
            question=question,
            context=retrieval["context"],
            system_instruction=(
                "You are the LAB19 GraphRAG answerer. Use only the supplied "
                "knowledge-graph facts and evidence. Connect multiple facts "
                "when useful. Never invent a relationship. If evidence is "
                "insufficient, say so explicitly. Preserve [doc_N] citations."
            ),
        )
        return {
            **retrieval,
            "question": question,
            "model": model,
            "answer": generation["text"],
            "generation_metrics": {
                key: value
                for key, value in generation.items()
                if key != "text"
            },
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--question", required=True)
    parser.add_argument("--hops", type=int, default=2)
    parser.add_argument("--max-edges", type=int, default=45)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--retrieve-only",
        action="store_true",
        help="Print graph retrieval without calling the answer model.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rag = GraphRAG(args.graph)
    if args.retrieve_only:
        result = rag.retrieve(
            args.question, hops=args.hops, max_edges=args.max_edges
        )
        result["question"] = args.question
    else:
        result = rag.answer(
            args.question, hops=args.hops, max_edges=args.max_edges
        )

    print("Seeds:", ", ".join(seed["name"] for seed in result["seeds"]))
    print("Facts:", len(result["facts"]))
    if "answer" in result:
        print("\nAnswer:\n" + result["answer"])
    else:
        print("\nContext:\n" + result["context"][:5000])

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nSaved: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
