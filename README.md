# LAB19 Submission Package

## Deliverables

- `LAB19_GraphRAG_Report.docx`: báo cáo cuối.
- `graphrag_lab_completed.ipynb`: notebook trình diễn đã execute, không có cell lỗi.
- `outputs/graph.png`: knowledge graph overview.
- `outputs/graph_tesla_2hop.png`: graph 2-hop quanh Tesla.
- `outputs/evaluation.csv`: bảng benchmark 20 câu.
- `outputs/evaluation_report.md`: phân tích Flat RAG và GraphRAG.
- `outputs/cost_report.md`: token, thời gian và chi phí API ước tính.
- `outputs/manual_review.csv`: worksheet kiểm tra 20 câu.
- `data/graph.graphml`: NetworkX knowledge graph.
- `src/`: mã nguồn pipeline.

## Reproduce

```powershell
.\.venv\Scripts\Activate.ps1
python src\build_networkx.py
python src\visualize_graph.py
python src\evaluate.py --workers 3
jupyter lab graphrag_lab_completed.ipynb
```

## Neo4j

```powershell
docker compose -f docker-compose.neo4j.yml up -d
python src\push_neo4j.py
```

Browser: `http://localhost:7474`

Default lab credentials: `neo4j / lab19password`.

## Important notes

- `doc_50` và `doc_60` là byte PDF hỏng, không phải văn bản sạch, nên được loại trước extraction.
- GraphRAG trả sai câu benchmark `q02`; đây là hạn chế retrieval đã được ghi trong báo cáo.
- Chi phí API là ước tính cho pipeline chính; OpenAI Usage Dashboard là nguồn billing chính thức.
- Không đóng gói `.env` hoặc API key.
