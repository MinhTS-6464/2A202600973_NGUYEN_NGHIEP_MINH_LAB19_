"""Benchmark Flat RAG against GraphRAG on 20 LAB19 questions."""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean
from typing import Any

from flat_rag import FlatRAG
from graph_rag import GraphRAG
from rag_common import PROJECT_ROOT, load_openai_config


DEFAULT_BENCHMARK = PROJECT_ROOT / "data" / "benchmark.json"
DEFAULT_JSON = PROJECT_ROOT / "outputs" / "evaluation.json"
DEFAULT_CSV = PROJECT_ROOT / "outputs" / "evaluation.csv"
DEFAULT_SUMMARY = PROJECT_ROOT / "outputs" / "evaluation_summary.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-edges", type=int, default=20)
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def usage_total(result: dict[str, Any]) -> int:
    return int(result.get("generation_metrics", {}).get("total_tokens", 0))


def total_latency(result: dict[str, Any], elapsed: float) -> float:
    return round(elapsed, 3)


def parse_judge_json(text: str) -> dict[str, Any]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def judge_pair(
    question: dict[str, Any],
    graph_result: dict[str, Any],
    flat_result: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    client, model, _ = load_openai_config()
    prompt = {
        "question": question["question"],
        "expected_points": question["expected_points"],
        "graph_answer": graph_result["answer"],
        "graph_source_ids": sorted(
            {
                citation
                for fact in graph_result.get("facts", [])
                for citation in fact.get("citations", [])
            }
        ),
        "flat_answer": flat_result["answer"],
        "flat_source_ids": sorted(
            {
                source["document_id"]
                for source in flat_result.get("sources", [])
            }
        ),
    }
    started = time.perf_counter()
    response = client.responses.create(
        model=model,
        instructions=(
            "Act as a strict RAG evaluator. Score each answer from 0 to 2 "
            "for correctness, completeness, faithfulness, and citation "
            "quality. 0=poor, 1=partial, 2=strong. Judge only against the "
            "provided expected points and source IDs. Return JSON only with "
            "keys graph, flat, winner, rationale. graph and flat must each "
            "contain correctness, completeness, faithfulness, citation, "
            "total. total is the sum out of 8. winner must be graph, flat, "
            "or tie."
        ),
        input=json.dumps(prompt, ensure_ascii=False),
        temperature=0,
    )
    result = parse_judge_json(response.output_text)
    usage = response.usage
    metrics = {
        "model": model,
        "latency_seconds": round(time.perf_counter() - started, 3),
        "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
        "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
    }
    return result, metrics


def run_question(
    item: dict[str, Any],
    graph_rag: GraphRAG,
    flat_rag: FlatRAG,
    *,
    top_k: int,
    max_edges: int,
    run_judge: bool,
) -> dict[str, Any]:
    graph_started = time.perf_counter()
    graph_result = graph_rag.answer(
        item["question"], hops=2, max_edges=max_edges
    )
    graph_elapsed = time.perf_counter() - graph_started

    flat_started = time.perf_counter()
    flat_result = flat_rag.answer(item["question"], top_k=top_k)
    flat_elapsed = time.perf_counter() - flat_started

    judge = None
    judge_metrics = None
    if run_judge:
        judge, judge_metrics = judge_pair(item, graph_result, flat_result)

    return {
        "id": item["id"],
        "category": item["category"],
        "question": item["question"],
        "expected_points": item["expected_points"],
        "graph": {
            "answer": graph_result["answer"],
            "seeds": graph_result.get("seeds", []),
            "fact_count": len(graph_result.get("facts", [])),
            "source_ids": sorted(
                {
                    citation
                    for fact in graph_result.get("facts", [])
                    for citation in fact.get("citations", [])
                }
            ),
            "latency_seconds": total_latency(graph_result, graph_elapsed),
            "input_tokens": int(
                graph_result.get("generation_metrics", {}).get(
                    "input_tokens", 0
                )
            ),
            "output_tokens": int(
                graph_result.get("generation_metrics", {}).get(
                    "output_tokens", 0
                )
            ),
            "total_tokens": usage_total(graph_result),
        },
        "flat": {
            "answer": flat_result["answer"],
            "source_ids": sorted(
                {
                    source["document_id"]
                    for source in flat_result.get("sources", [])
                }
            ),
            "source_chunks": [
                source["chunk_id"]
                for source in flat_result.get("sources", [])
            ],
            "latency_seconds": total_latency(flat_result, flat_elapsed),
            "embedding_tokens": int(
                flat_result.get("search_metrics", {}).get(
                    "embedding_tokens", 0
                )
            ),
            "input_tokens": int(
                flat_result.get("generation_metrics", {}).get(
                    "input_tokens", 0
                )
            ),
            "output_tokens": int(
                flat_result.get("generation_metrics", {}).get(
                    "output_tokens", 0
                )
            ),
            "total_tokens": usage_total(flat_result),
        },
        "judge": judge,
        "judge_metrics": judge_metrics,
    }


def make_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    judged = [row for row in rows if row.get("judge")]
    winners = {"graph": 0, "flat": 0, "tie": 0}
    for row in judged:
        winner = str(row["judge"].get("winner", "tie")).lower()
        winners[winner if winner in winners else "tie"] += 1

    graph_scores = [
        float(row["judge"]["graph"].get("total", 0)) for row in judged
    ]
    flat_scores = [
        float(row["judge"]["flat"].get("total", 0)) for row in judged
    ]
    return {
        "question_count": len(rows),
        "judged_question_count": len(judged),
        "winner_counts": winners,
        "graph_average_score_out_of_8": (
            round(mean(graph_scores), 3) if graph_scores else None
        ),
        "flat_average_score_out_of_8": (
            round(mean(flat_scores), 3) if flat_scores else None
        ),
        "graph_average_latency_seconds": round(
            mean(row["graph"]["latency_seconds"] for row in rows), 3
        ),
        "flat_average_latency_seconds": round(
            mean(row["flat"]["latency_seconds"] for row in rows), 3
        ),
        "graph_total_generation_tokens": sum(
            row["graph"]["total_tokens"] for row in rows
        ),
        "flat_total_generation_tokens": sum(
            row["flat"]["total_tokens"] for row in rows
        ),
        "flat_total_query_embedding_tokens": sum(
            row["flat"]["embedding_tokens"] for row in rows
        ),
        "judge_total_tokens": sum(
            int((row.get("judge_metrics") or {}).get("total_tokens", 0))
            for row in rows
        ),
        "by_category": {
            category: {
                "count": len(category_rows),
                "graph_average_score": (
                    round(
                        mean(
                            float(row["judge"]["graph"].get("total", 0))
                            for row in category_rows
                            if row.get("judge")
                        ),
                        3,
                    )
                    if any(row.get("judge") for row in category_rows)
                    else None
                ),
                "flat_average_score": (
                    round(
                        mean(
                            float(row["judge"]["flat"].get("total", 0))
                            for row in category_rows
                            if row.get("judge")
                        ),
                        3,
                    )
                    if any(row.get("judge") for row in category_rows)
                    else None
                ),
            }
            for category in sorted({row["category"] for row in rows})
            for category_rows in [
                [row for row in rows if row["category"] == category]
            ]
        },
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "category",
        "question",
        "graph_answer",
        "flat_answer",
        "graph_sources",
        "flat_sources",
        "graph_score",
        "flat_score",
        "winner",
        "judge_rationale",
        "graph_latency_seconds",
        "flat_latency_seconds",
        "graph_tokens",
        "flat_tokens",
        "flat_embedding_tokens",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            judge = row.get("judge") or {}
            writer.writerow(
                {
                    "id": row["id"],
                    "category": row["category"],
                    "question": row["question"],
                    "graph_answer": row["graph"]["answer"],
                    "flat_answer": row["flat"]["answer"],
                    "graph_sources": ", ".join(row["graph"]["source_ids"]),
                    "flat_sources": ", ".join(row["flat"]["source_ids"]),
                    "graph_score": (judge.get("graph") or {}).get("total"),
                    "flat_score": (judge.get("flat") or {}).get("total"),
                    "winner": judge.get("winner"),
                    "judge_rationale": judge.get("rationale"),
                    "graph_latency_seconds": row["graph"]["latency_seconds"],
                    "flat_latency_seconds": row["flat"]["latency_seconds"],
                    "graph_tokens": row["graph"]["total_tokens"],
                    "flat_tokens": row["flat"]["total_tokens"],
                    "flat_embedding_tokens": row["flat"]["embedding_tokens"],
                }
            )


def main() -> int:
    args = parse_args()
    if args.workers <= 0:
        raise ValueError("--workers must be positive")

    benchmark = json.loads(args.benchmark.read_text(encoding="utf-8"))
    if args.limit is not None:
        benchmark = benchmark[: args.limit]

    graph_rag = GraphRAG()
    flat_rag = FlatRAG()
    flat_rag.load()
    rows: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                run_question,
                item,
                graph_rag,
                flat_rag,
                top_k=args.top_k,
                max_edges=args.max_edges,
                run_judge=not args.no_judge,
            ): item
            for item in benchmark
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            item = futures[future]
            row = future.result()
            rows.append(row)
            print(
                f"[{completed}/{len(benchmark)}] {item['id']} "
                f"winner={(row.get('judge') or {}).get('winner', 'not-judged')}",
                flush=True,
            )

    order = {item["id"]: index for index, item in enumerate(benchmark)}
    rows.sort(key=lambda row: order[row["id"]])
    summary = make_summary(rows)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_csv(args.output_csv, rows)
    args.summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\nGraph average score: {summary['graph_average_score_out_of_8']}")
    print(f"Flat average score : {summary['flat_average_score_out_of_8']}")
    print(f"Winners            : {summary['winner_counts']}")
    print(f"JSON               : {args.output_json.resolve()}")
    print(f"CSV                : {args.output_csv.resolve()}")
    print(f"Summary            : {args.summary.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
