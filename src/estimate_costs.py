"""Estimate main-pipeline API costs and preserve measured usage separately."""

from __future__ import annotations

import json
from pathlib import Path

import tiktoken

from extraction_schema import EXAMPLES, PROMPT_DESCRIPTION
from rag_common import PROJECT_ROOT


OUTPUT_JSON = PROJECT_ROOT / "outputs" / "cost_report.json"
OUTPUT_MD = PROJECT_ROOT / "outputs" / "cost_report.md"

# Pricing assumptions used by this lab run. The OpenAI dashboard remains the
# authoritative billing source because provider pricing can change.
GPT4O_MINI_INPUT_PER_M = 0.15
GPT4O_MINI_OUTPUT_PER_M = 0.60
EMBED_SMALL_PER_M = 0.02


def tokens(encoding: tiktoken.Encoding, value: str) -> int:
    return len(encoding.encode(value))


def main() -> int:
    encoding = tiktoken.get_encoding("o200k_base")
    chunks = json.loads(
        (PROJECT_ROOT / "data" / "chunks.json").read_text(encoding="utf-8")
    )
    extractions = [
        json.loads(line)
        for line in (
            PROJECT_ROOT / "data" / "extractions.jsonl"
        ).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    evaluation = json.loads(
        (PROJECT_ROOT / "outputs" / "evaluation.json").read_text(
            encoding="utf-8"
        )
    )
    manifest = json.loads(
        (PROJECT_ROOT / "data" / "extraction_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    index_meta = json.loads(
        (PROJECT_ROOT / "data" / "flat_index_meta.json").read_text(
            encoding="utf-8"
        )
    )

    examples_text = "\n".join(
        example.text
        + "\n"
        + json.dumps(
            [
                {
                    "class": extraction.extraction_class,
                    "text": extraction.extraction_text,
                    "attributes": extraction.attributes,
                }
                for extraction in example.extractions
            ],
            ensure_ascii=False,
        )
        for example in EXAMPLES
    )
    prompt_overhead_tokens = tokens(
        encoding, PROMPT_DESCRIPTION + "\n" + examples_text
    )
    chunk_text_tokens = sum(tokens(encoding, chunk["text"]) for chunk in chunks)
    extraction_input_tokens_estimated = (
        chunk_text_tokens + prompt_overhead_tokens * len(chunks)
    )
    extraction_output_tokens_estimated = sum(
        tokens(
            encoding,
            json.dumps(
                payload.get("extractions", []),
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        )
        for payload in extractions
    )

    embedding_tokens_estimated = chunk_text_tokens
    evaluation_graph_input = sum(
        row["graph"]["input_tokens"] for row in evaluation
    )
    evaluation_graph_output = sum(
        row["graph"]["output_tokens"] for row in evaluation
    )
    evaluation_flat_input = sum(
        row["flat"]["input_tokens"] for row in evaluation
    )
    evaluation_flat_output = sum(
        row["flat"]["output_tokens"] for row in evaluation
    )
    judge_input = sum(
        (row.get("judge_metrics") or {}).get("input_tokens", 0)
        for row in evaluation
    )
    judge_output = sum(
        (row.get("judge_metrics") or {}).get("output_tokens", 0)
        for row in evaluation
    )
    query_embedding_tokens = sum(
        row["flat"]["embedding_tokens"] for row in evaluation
    )

    extraction_cost = (
        extraction_input_tokens_estimated / 1_000_000
        * GPT4O_MINI_INPUT_PER_M
        + extraction_output_tokens_estimated / 1_000_000
        * GPT4O_MINI_OUTPUT_PER_M
    )
    embedding_cost = (
        embedding_tokens_estimated / 1_000_000 * EMBED_SMALL_PER_M
    )
    evaluation_generation_cost = (
        (
            evaluation_graph_input
            + evaluation_flat_input
            + judge_input
        )
        / 1_000_000
        * GPT4O_MINI_INPUT_PER_M
        + (
            evaluation_graph_output
            + evaluation_flat_output
            + judge_output
        )
        / 1_000_000
        * GPT4O_MINI_OUTPUT_PER_M
    )
    query_embedding_cost = (
        query_embedding_tokens / 1_000_000 * EMBED_SMALL_PER_M
    )

    report = {
        "pricing_assumptions_usd_per_1m_tokens": {
            "gpt_4o_mini_input": GPT4O_MINI_INPUT_PER_M,
            "gpt_4o_mini_output": GPT4O_MINI_OUTPUT_PER_M,
            "text_embedding_3_small": EMBED_SMALL_PER_M,
            "checked_on": "2026-06-23",
            "gpt_4o_mini_source": (
                "https://developers.openai.com/api/docs/models/gpt-4o-mini"
            ),
            "embedding_source": (
                "https://developers.openai.com/api/docs/models/"
                "text-embedding-3-small"
            ),
        },
        "extraction_estimate": {
            "method": (
                "tiktoken estimate over each chunk plus repeated prompt/few-shot "
                "overhead and serialized extraction output"
            ),
            "chunk_count": len(chunks),
            "input_tokens_estimated": extraction_input_tokens_estimated,
            "output_tokens_estimated": extraction_output_tokens_estimated,
            "cost_usd_estimated": round(extraction_cost, 4),
            "elapsed_seconds_measured": 3184.3,
        },
        "flat_index_estimate": {
            "embedding_tokens_estimated": embedding_tokens_estimated,
            "cost_usd_estimated": round(embedding_cost, 4),
            "elapsed_seconds_measured": index_meta["build_seconds"],
        },
        "evaluation_measured": {
            "graph_input_tokens": evaluation_graph_input,
            "graph_output_tokens": evaluation_graph_output,
            "flat_input_tokens": evaluation_flat_input,
            "flat_output_tokens": evaluation_flat_output,
            "judge_input_tokens": judge_input,
            "judge_output_tokens": judge_output,
            "query_embedding_tokens": query_embedding_tokens,
            "generation_cost_usd_estimated_from_measured_tokens": round(
                evaluation_generation_cost, 4
            ),
            "query_embedding_cost_usd_estimated": round(
                query_embedding_cost, 6
            ),
        },
        "main_pipeline_estimated_total_usd": round(
            extraction_cost
            + embedding_cost
            + evaluation_generation_cost
            + query_embedding_cost,
            4,
        ),
        "limitations": [
            "LangExtract did not persist provider usage per request, so its token count is estimated.",
            "Pilot runs, smoke tests, retries, and ad-hoc sample queries are not included.",
            "Actual billing depends on the model snapshot, caching, and current provider pricing.",
            "The OpenAI Usage dashboard is the authoritative source for charged cost.",
        ],
        "run_metadata": {
            "model": manifest["model"],
            "completed_chunks": manifest["completed_chunk_count"],
            "valid_extractions": 11953,
            "graph_nodes": 4926,
            "graph_edges": 3713,
        },
    }
    OUTPUT_JSON.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# LAB19 API Cost Report",
        "",
        "Chi phí dưới đây là ước tính cho pipeline chính; OpenAI Usage Dashboard là nguồn billing chính thức.",
        "",
        "| Giai đoạn | Token | Thời gian | Chi phí ước tính |",
        "|---|---:|---:|---:|",
        (
            "| LangExtract toàn corpus | "
            f"{extraction_input_tokens_estimated:,} input + "
            f"{extraction_output_tokens_estimated:,} output | "
            "3,184.3 giây | "
            f"${extraction_cost:.4f} |"
        ),
        (
            "| Flat RAG embedding index | "
            f"{embedding_tokens_estimated:,} embedding | "
            f"{index_meta['build_seconds']:.3f} giây | "
            f"${embedding_cost:.4f} |"
        ),
        (
            "| Benchmark + LLM judge | "
            f"{evaluation_graph_input + evaluation_graph_output + evaluation_flat_input + evaluation_flat_output + judge_input + judge_output:,} generation; "
            f"{query_embedding_tokens:,} embedding | measured per query | "
            f"${evaluation_generation_cost + query_embedding_cost:.4f} |"
        ),
        "",
        f"**Tổng pipeline chính ước tính: ${report['main_pipeline_estimated_total_usd']:.4f}.**",
        "",
        "Không bao gồm pilot, smoke test, sample query và các request thử nghiệm.",
        "",
        "Nguồn giá (kiểm tra ngày 23/06/2026):",
        "- https://developers.openai.com/api/docs/models/gpt-4o-mini",
        "- https://developers.openai.com/api/docs/models/text-embedding-3-small",
    ]
    OUTPUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Cost JSON: {OUTPUT_JSON.resolve()}")
    print(f"Cost MD  : {OUTPUT_MD.resolve()}")
    print(
        "Estimated main-pipeline total: "
        f"${report['main_pipeline_estimated_total_usd']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
