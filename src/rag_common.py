"""Shared OpenAI and graph helpers for GraphRAG and Flat RAG."""

from __future__ import annotations

import json
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_openai_config() -> tuple[OpenAI, str, str]:
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("OPENAI_API_KEY")
    answer_model = os.getenv("OPENAI_MODEL")
    embedding_model = os.getenv(
        "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
    )
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing from .env")
    if not answer_model:
        raise RuntimeError("OPENAI_MODEL is missing from .env")
    return OpenAI(api_key=api_key), answer_model, embedding_model


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    value = value.replace("’", "'")
    value = re.sub(r"[^a-z0-9%$€£¥₫]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def parse_json_attribute(value: Any, default: Any) -> Any:
    if isinstance(value, (list, dict)):
        return value
    if not isinstance(value, str):
        return default
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return default


def answer_with_context(
    client: OpenAI,
    model: str,
    *,
    question: str,
    context: str,
    system_instruction: str,
) -> str:
    return answer_with_context_details(
        client,
        model,
        question=question,
        context=context,
        system_instruction=system_instruction,
    )["text"]


def answer_with_context_details(
    client: OpenAI,
    model: str,
    *,
    question: str,
    context: str,
    system_instruction: str,
) -> dict[str, Any]:
    started = time.perf_counter()
    response = client.responses.create(
        model=model,
        instructions=system_instruction,
        input=(
            f"QUESTION:\n{question}\n\n"
            f"CONTEXT:\n{context}\n\n"
            "Write a concise answer with inline source citations such as "
            "[doc_1]."
        ),
        temperature=0,
    )
    usage = response.usage
    return {
        "text": response.output_text.strip(),
        "latency_seconds": round(time.perf_counter() - started, 3),
        "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
        "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
    }
