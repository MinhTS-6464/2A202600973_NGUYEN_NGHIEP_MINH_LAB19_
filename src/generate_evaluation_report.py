"""Generate a concise Markdown report from LAB19 evaluation outputs."""

from __future__ import annotations

import json
from pathlib import Path

from rag_common import PROJECT_ROOT


EVALUATION = PROJECT_ROOT / "outputs" / "evaluation.json"
SUMMARY = PROJECT_ROOT / "outputs" / "evaluation_summary.json"
OUTPUT = PROJECT_ROOT / "outputs" / "evaluation_report.md"


def percent_reduction(baseline: float, value: float) -> float:
    if not baseline:
        return 0.0
    return (baseline - value) / baseline * 100


def main() -> int:
    rows = json.loads(EVALUATION.read_text(encoding="utf-8"))
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))

    graph_token_reduction = percent_reduction(
        summary["flat_total_generation_tokens"],
        summary["graph_total_generation_tokens"],
    )
    graph_latency_reduction = percent_reduction(
        summary["flat_average_latency_seconds"],
        summary["graph_average_latency_seconds"],
    )
    graph_wins = [
        row for row in rows if row["judge"]["winner"] == "graph"
    ]

    lines = [
        "# LAB19 — Flat RAG vs GraphRAG Evaluation",
        "",
        "## Overall results",
        "",
        "| Metric | GraphRAG | Flat RAG |",
        "|---|---:|---:|",
        (
            "| Average judge score (out of 8) | "
            f"{summary['graph_average_score_out_of_8']:.2f} | "
            f"{summary['flat_average_score_out_of_8']:.2f} |"
        ),
        (
            "| Average latency per question | "
            f"{summary['graph_average_latency_seconds']:.3f}s | "
            f"{summary['flat_average_latency_seconds']:.3f}s |"
        ),
        (
            "| Generation tokens (20 questions) | "
            f"{summary['graph_total_generation_tokens']:,} | "
            f"{summary['flat_total_generation_tokens']:,} |"
        ),
        (
            "| Questions won | "
            f"{summary['winner_counts']['graph']} | "
            f"{summary['winner_counts']['flat']} |"
        ),
        "",
        (
            f"GraphRAG used **{graph_token_reduction:.1f}% fewer generation "
            f"tokens** and was **{graph_latency_reduction:.1f}% faster** on "
            "average, but Flat RAG achieved the higher answer-quality score."
        ),
        "",
        "## Results by question category",
        "",
        "| Category | Questions | GraphRAG score | Flat RAG score |",
        "|---|---:|---:|---:|",
    ]

    for category, values in summary["by_category"].items():
        lines.append(
            f"| {category} | {values['count']} | "
            f"{values['graph_average_score']:.2f} | "
            f"{values['flat_average_score']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Cases where GraphRAG performed better",
            "",
        ]
    )
    for row in graph_wins:
        judge = row["judge"]
        lines.extend(
            [
                f"### {row['id']} — {row['question']}",
                "",
                (
                    f"- Score: GraphRAG {judge['graph']['total']}/8; "
                    f"Flat RAG {judge['flat']['total']}/8."
                ),
                f"- Judge assessment: {judge['rationale']}",
                (
                    "- Graph seeds: "
                    + ", ".join(
                        seed["name"] for seed in row["graph"]["seeds"]
                    )
                ),
                (
                    "- Graph sources: "
                    + ", ".join(row["graph"]["source_ids"])
                ),
                "",
            ]
        )

    lines.extend(
        [
            "## Interpretation",
            "",
            "- Flat RAG was strongest for direct factual questions because the "
            "answer often appeared in one or two highly similar passages.",
            "- GraphRAG was strongest when the question required connecting "
            "companies, countries, competition, financial performance, and "
            "investor sentiment across several documents.",
            "- GraphRAG's lower factual score indicates that entity linking "
            "and edge ranking still need improvement. For example, the Tesla "
            "Q1 2024 market-share question retrieved an incorrect graph fact.",
            "- The graph is substantially more token-efficient because it "
            "sends compact facts and evidence rather than multiple full chunks.",
            "- An LLM judge is useful for repeatability but should not replace "
            "manual review. The four GraphRAG wins are candidates for manual "
            "inspection when discussing Flat RAG hallucination or omission.",
            "",
            "## Reproducibility",
            "",
            "```powershell",
            "python src\\evaluate.py --workers 3",
            "```",
            "",
            "Detailed answers and judge rationales are available in "
            "`outputs/evaluation.json`; the spreadsheet-ready table is "
            "`outputs/evaluation.csv`.",
        ]
    )

    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Report: {OUTPUT.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
