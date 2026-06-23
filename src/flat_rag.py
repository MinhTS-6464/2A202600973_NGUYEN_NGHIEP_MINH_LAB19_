"""Build a cached OpenAI vector index and answer Flat RAG questions."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from rag_common import (
    PROJECT_ROOT,
    answer_with_context_details,
    load_openai_config,
)


DEFAULT_CHUNKS = PROJECT_ROOT / "data" / "chunks.json"
DEFAULT_INDEX = PROJECT_ROOT / "data" / "flat_index.npz"
DEFAULT_META = PROJECT_ROOT / "data" / "flat_index_meta.json"


class FlatRAG:
    def __init__(
        self,
        chunks_path: Path = DEFAULT_CHUNKS,
        index_path: Path = DEFAULT_INDEX,
        metadata_path: Path = DEFAULT_META,
    ):
        self.chunks_path = chunks_path
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        self.chunk_by_id = {
            chunk["chunk_id"]: chunk for chunk in self.chunks
        }
        self.vectors: np.ndarray | None = None
        self.chunk_ids: list[str] = []
        self.embedding_model: str | None = None

    def build(self, *, batch_size: int = 64, overwrite: bool = False) -> None:
        if self.index_path.exists() and self.metadata_path.exists() and not overwrite:
            self.load()
            print(f"Existing index loaded: {len(self.chunk_ids)} chunks")
            return
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        client, _, embedding_model = load_openai_config()
        vectors = []
        chunk_ids = []
        started = time.perf_counter()

        for start in range(0, len(self.chunks), batch_size):
            batch = self.chunks[start : start + batch_size]
            texts = [chunk["text"] for chunk in batch]
            response = client.embeddings.create(
                model=embedding_model,
                input=texts,
            )
            ordered = sorted(response.data, key=lambda item: item.index)
            vectors.extend(item.embedding for item in ordered)
            chunk_ids.extend(chunk["chunk_id"] for chunk in batch)
            print(
                f"Embedded {min(start + batch_size, len(self.chunks))}/"
                f"{len(self.chunks)} chunks",
                flush=True,
            )

        matrix = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = matrix / np.maximum(norms, 1e-12)

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.index_path,
            vectors=matrix,
            chunk_ids=np.asarray(chunk_ids),
        )
        metadata = {
            "embedding_model": embedding_model,
            "chunk_count": len(chunk_ids),
            "dimension": int(matrix.shape[1]),
            "build_seconds": round(time.perf_counter() - started, 3),
            "chunks_source": str(self.chunks_path),
        }
        self.metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.vectors = matrix
        self.chunk_ids = chunk_ids
        self.embedding_model = embedding_model

    def load(self) -> None:
        payload = np.load(self.index_path)
        self.vectors = payload["vectors"].astype(np.float32)
        self.chunk_ids = payload["chunk_ids"].astype(str).tolist()
        metadata = json.loads(
            self.metadata_path.read_text(encoding="utf-8")
        )
        self.embedding_model = metadata["embedding_model"]
        if len(self.chunk_ids) != len(self.vectors):
            raise ValueError("Flat index IDs and vectors have different sizes")

    def search_with_metrics(
        self, question: str, *, top_k: int = 5
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if self.vectors is None:
            self.load()
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        client, _, configured_embedding_model = load_openai_config()
        model = self.embedding_model or configured_embedding_model
        started = time.perf_counter()
        response = client.embeddings.create(model=model, input=[question])
        query = np.asarray(response.data[0].embedding, dtype=np.float32)
        query /= max(float(np.linalg.norm(query)), 1e-12)
        similarities = self.vectors @ query
        indices = np.argsort(-similarities)[:top_k]

        results = []
        for index in indices:
            chunk_id = self.chunk_ids[int(index)]
            chunk = self.chunk_by_id[chunk_id]
            results.append(
                {
                    "chunk_id": chunk_id,
                    "document_id": chunk["document_id"],
                    "title": chunk.get("title"),
                    "url": chunk.get("url"),
                    "score": round(float(similarities[index]), 6),
                    "text": chunk["text"],
                }
            )
        usage = getattr(response, "usage", None)
        return results, {
            "embedding_latency_seconds": round(
                time.perf_counter() - started, 3
            ),
            "embedding_tokens": int(
                getattr(usage, "total_tokens", 0) or 0
            ),
        }

    def search(self, question: str, *, top_k: int = 5) -> list[dict[str, Any]]:
        results, _ = self.search_with_metrics(question, top_k=top_k)
        return results

    def answer(self, question: str, *, top_k: int = 5) -> dict[str, Any]:
        hits, search_metrics = self.search_with_metrics(
            question, top_k=top_k
        )
        context = "\n\n".join(
            (
                f"[{hit['document_id']}] {hit['title']}\n"
                f"{hit['text']}"
            )
            for hit in hits
        )
        client, model, _ = load_openai_config()
        generation = answer_with_context_details(
            client,
            model,
            question=question,
            context=context,
            system_instruction=(
                "You are the LAB19 Flat RAG answerer. Use only the retrieved "
                "passages. Do not use outside knowledge. If the passages are "
                "insufficient, say so. Preserve [doc_N] citations."
            ),
        )
        return {
            "question": question,
            "model": model,
            "top_k": top_k,
            "sources": hits,
            "answer": generation["text"],
            "search_metrics": search_metrics,
            "generation_metrics": {
                key: value
                for key, value in generation.items()
                if key != "text"
            },
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_META)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--question", default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rag = FlatRAG(args.chunks, args.index, args.metadata)
    if args.build or not args.index.exists():
        rag.build(batch_size=args.batch_size, overwrite=args.overwrite)

    if not args.question:
        print(f"Index: {args.index.resolve()}")
        return 0

    result = rag.answer(args.question, top_k=args.top_k)
    print(
        "Sources:",
        ", ".join(
            f"{source['chunk_id']} ({source['score']:.3f})"
            for source in result["sources"]
        ),
    )
    print("\nAnswer:\n" + result["answer"])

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
