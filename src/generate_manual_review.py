"""Create a concise assisted-review worksheet for 20 benchmark questions."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from rag_common import PROJECT_ROOT


OUTPUT_CSV = PROJECT_ROOT / "outputs" / "manual_review.csv"
OUTPUT_MD = PROJECT_ROOT / "outputs" / "manual_review.md"


def label(score: float) -> str:
    if score >= 8:
        return "Đạt"
    if score >= 6:
        return "Đạt một phần"
    if score >= 4:
        return "Yếu/thiếu ý"
    return "Sai hoặc không đủ"


def main() -> int:
    rows = json.loads(
        (PROJECT_ROOT / "outputs" / "evaluation.json").read_text(
            encoding="utf-8"
        )
    )
    fieldnames = [
        "id",
        "category",
        "question",
        "graph_manual_status",
        "flat_manual_status",
        "manual_note",
        "needs_follow_up",
    ]
    output_rows = []
    for row in rows:
        judge = row["judge"]
        graph_score = float(judge["graph"]["total"])
        flat_score = float(judge["flat"]["total"])
        note = judge["rationale"]
        follow_up = (
            "Có"
            if graph_score < 6 or flat_score < 6
            else "Không"
        )
        output_rows.append(
            {
                "id": row["id"],
                "category": row["category"],
                "question": row["question"],
                "graph_manual_status": label(graph_score),
                "flat_manual_status": label(flat_score),
                "manual_note": note,
                "needs_follow_up": follow_up,
            }
        )

    with OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    follow_ups = [row for row in output_rows if row["needs_follow_up"] == "Có"]
    lines = [
        "# Assisted Review Checklist",
        "",
        "Checklist này tổng hợp expected points, câu trả lời, citation và nhận xét LLM judge.",
        "Cần xác nhận thủ công các dòng được đánh dấu follow-up trước khi kết luận học thuật.",
        "",
        f"- Tổng số câu: {len(output_rows)}",
        f"- Câu cần xem lại ít nhất một hệ thống: {len(follow_ups)}",
        "- Lỗi đáng chú ý: GraphRAG trả sai câu q02 về thị phần Tesla Q1 2024.",
        "- Các case GraphRAG nổi bật: q07, q13, q18, q19.",
        "",
        "## Các câu cần follow-up",
        "",
    ]
    for row in follow_ups:
        lines.extend(
            [
                f"### {row['id']} — {row['question']}",
                "",
                f"- GraphRAG: {row['graph_manual_status']}",
                f"- Flat RAG: {row['flat_manual_status']}",
                f"- Ghi chú: {row['manual_note']}",
                "",
            ]
        )
    OUTPUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Review CSV: {OUTPUT_CSV.resolve()}")
    print(f"Review MD : {OUTPUT_MD.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
