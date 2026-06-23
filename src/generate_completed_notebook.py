"""Create a clean teacher-notebook-compatible demo from completed artifacts."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "graphrag_lab_completed.ipynb"


def main() -> int:
    notebook = nbf.v4.new_notebook()
    notebook.metadata["kernelspec"] = {
        "display_name": "Python LAB19",
        "language": "python",
        "name": "lab19",
    }
    notebook.metadata["language_info"] = {"name": "python", "version": "3.12"}

    cells = [
        nbf.v4.new_markdown_cell(
            "# LAB DAY 19 — GraphRAG với Tech/EV Corpus\n\n"
            "**Notebook trình diễn hoàn chỉnh** dựa trên notebook cô giáo cung cấp. "
            "Các bước tốn phí (LangExtract toàn corpus và embedding index) đã được "
            "chạy bằng script có checkpoint; notebook này đọc lại artefact để trình bày, "
            "truy vấn và đánh giá mà không tự gọi API khi mở."
        ),
        nbf.v4.new_markdown_cell(
            "## 0. Kiến trúc\n\n"
            "`70 TXT → cleaning → 589 chunks → LangExtract → triples → dedup → "
            "NetworkX/Neo4j → GraphRAG 2-hop`\n\n"
            "Flat RAG dùng cùng 589 chunks và OpenAI embeddings để so sánh công bằng."
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import json\n"
            "import pandas as pd\n"
            "import networkx as nx\n"
            "from IPython.display import Image, display\n\n"
            "ROOT = Path.cwd()\n"
            "DATA = ROOT / 'data'\n"
            "OUTPUTS = ROOT / 'outputs'\n"
            "assert (DATA / 'graph.graphml').exists(), 'Run build_networkx.py first'\n"
            "print('Workspace:', ROOT)"
        ),
        nbf.v4.new_markdown_cell("## 1. Kết quả indexing và extraction"),
        nbf.v4.new_code_cell(
            "chunk_report = json.loads((DATA / 'chunking_report.json').read_text(encoding='utf-8'))\n"
            "manifest = json.loads((DATA / 'extraction_manifest.json').read_text(encoding='utf-8'))\n"
            "validation = json.loads((DATA / 'extraction_validation_report.json').read_text(encoding='utf-8'))\n"
            "normalization = json.loads((DATA / 'normalization_report.json').read_text(encoding='utf-8'))\n\n"
            "pd.DataFrame([\n"
            "    ('Tài liệu đầu vào', chunk_report['source_document_count']),\n"
            "    ('Tài liệu văn bản hợp lệ', chunk_report['processed_document_count']),\n"
            "    ('Chunks', chunk_report['chunk_count']),\n"
            "    ('Extraction thô', manifest['extraction_count']),\n"
            "    ('Extraction hợp lệ', validation['valid_extraction_count']),\n"
            "    ('Entity canonical', normalization['canonical_entity_count']),\n"
            "    ('Cạnh normalized', normalization['normalized_edge_count']),\n"
            "], columns=['Chỉ số', 'Giá trị'])"
        ),
        nbf.v4.new_markdown_cell(
            "**Lưu ý dữ liệu:** `doc_50` và `doc_60` chứa byte PDF hỏng "
            "(replacement/control-character ratio > 40%), nên được ghi nhận trong "
            "`chunking_report.json` và không gửi vào LLM."
        ),
        nbf.v4.new_markdown_cell("## 2. Load NetworkX MultiDiGraph"),
        nbf.v4.new_code_cell(
            "G = nx.read_graphml(DATA / 'graph.graphml', force_multigraph=True)\n"
            "print(type(G).__name__)\n"
            "print('Nodes:', G.number_of_nodes())\n"
            "print('Edges:', G.number_of_edges())\n"
            "assert G.number_of_nodes() == 4926\n"
            "assert G.number_of_edges() == 3713"
        ),
        nbf.v4.new_code_cell(
            "stats = json.loads((DATA / 'graph_stats.json').read_text(encoding='utf-8'))\n"
            "pd.DataFrame(stats['top_nodes_by_degree'][:15])"
        ),
        nbf.v4.new_markdown_cell("## 3. Trực quan hóa knowledge graph"),
        nbf.v4.new_code_cell(
            "display(Image(filename=str(OUTPUTS / 'graph.png'), width=1000))\n"
            "display(Image(filename=str(OUTPUTS / 'graph_tesla_2hop.png'), width=1000))"
        ),
        nbf.v4.new_markdown_cell("## 4. Duyệt graph 2-hop"),
        nbf.v4.new_code_cell(
            "def find_node(name):\n"
            "    matches = [n for n, d in G.nodes(data=True) if d.get('name', '').casefold() == name.casefold()]\n"
            "    return max(matches, key=G.degree) if matches else None\n\n"
            "def two_hop(name, limit=30):\n"
            "    source = find_node(name)\n"
            "    if source is None:\n"
            "        return pd.DataFrame()\n"
            "    distances = nx.single_source_shortest_path_length(G.to_undirected(), source, cutoff=2)\n"
            "    rows = []\n"
            "    for u, v, key, data in G.edges(keys=True, data=True):\n"
            "        if u in distances and v in distances:\n"
            "            rows.append({\n"
            "                'subject': G.nodes[u].get('name'),\n"
            "                'predicate': data.get('predicate'),\n"
            "                'object': G.nodes[v].get('name'),\n"
            "                'support': data.get('support_count'),\n"
            "            })\n"
            "    return pd.DataFrame(rows).head(limit)\n\n"
            "two_hop('Tesla')"
        ),
        nbf.v4.new_markdown_cell(
            "## 5. GraphRAG retrieval\n\n"
            "Cell dưới đây chỉ retrieval, không gọi API và không phát sinh chi phí."
        ),
        nbf.v4.new_code_cell(
            "import sys\n"
            "sys.path.insert(0, str(ROOT / 'src'))\n"
            "from graph_rag import GraphRAG\n\n"
            "graph_rag = GraphRAG()\n"
            "question = 'How are China, BYD, and Tesla connected through competition and EV market growth?'\n"
            "retrieval = graph_rag.retrieve(question, hops=2, max_edges=15)\n"
            "print('Seeds:', [seed['name'] for seed in retrieval['seeds']])\n"
            "pd.DataFrame(retrieval['facts'])"
        ),
        nbf.v4.new_markdown_cell(
            "### Tùy chọn gọi OpenAI\n\n"
            "Bỏ comment nếu muốn sinh câu trả lời mới. Cell này **phát sinh chi phí API**."
        ),
        nbf.v4.new_code_cell(
            "# result = graph_rag.answer(question, hops=2, max_edges=15)\n"
            "# print(result['answer'])"
        ),
        nbf.v4.new_markdown_cell("## 6. Flat RAG retrieval từ cached vector index"),
        nbf.v4.new_code_cell(
            "from flat_rag import FlatRAG\n\n"
            "flat_rag = FlatRAG()\n"
            "flat_rag.load()\n"
            "# search() gọi embedding API cho câu hỏi; dùng kết quả mẫu đã lưu để demo offline.\n"
            "flat_sample = json.loads((OUTPUTS / 'flat_rag_sample.json').read_text(encoding='utf-8'))\n"
            "pd.DataFrame(flat_sample['sources'])[['chunk_id', 'document_id', 'score', 'title']]"
        ),
        nbf.v4.new_markdown_cell("## 7. Flat RAG vs GraphRAG — 20 câu benchmark"),
        nbf.v4.new_code_cell(
            "evaluation = pd.read_csv(OUTPUTS / 'evaluation.csv')\n"
            "summary = json.loads((OUTPUTS / 'evaluation_summary.json').read_text(encoding='utf-8'))\n"
            "display(pd.DataFrame([\n"
            "    ('GraphRAG score / 8', summary['graph_average_score_out_of_8']),\n"
            "    ('Flat RAG score / 8', summary['flat_average_score_out_of_8']),\n"
            "    ('GraphRAG average latency', summary['graph_average_latency_seconds']),\n"
            "    ('Flat RAG average latency', summary['flat_average_latency_seconds']),\n"
            "    ('GraphRAG wins', summary['winner_counts']['graph']),\n"
            "    ('Flat RAG wins', summary['winner_counts']['flat']),\n"
            "], columns=['Metric', 'Value']))\n"
            "evaluation[['id', 'category', 'graph_score', 'flat_score', 'winner']]"
        ),
        nbf.v4.new_code_cell(
            "evaluation[evaluation['winner'] == 'graph'][\n"
            "    ['id', 'question', 'graph_score', 'flat_score', 'judge_rationale']\n"
            "]"
        ),
        nbf.v4.new_markdown_cell(
            "## 8. Neo4j\n\n"
            "Neo4j chạy bằng Docker tại `http://localhost:7474`.\n\n"
            "```cypher\n"
            "MATCH path = (tesla:Entity {name: 'Tesla'})-[*1..2]-(neighbor:Entity)\n"
            "RETURN path LIMIT 100;\n"
            "```\n\n"
            "Graph đã import: **4.926 nodes, 3.713 relationships**."
        ),
        nbf.v4.new_markdown_cell(
            "## 9. Kết luận\n\n"
            "- Flat RAG mạnh hơn ở câu factual trực tiếp.\n"
            "- GraphRAG thắng các câu nối nhiều thực thể như Tesla–BYD–China và investor sentiment.\n"
            "- GraphRAG dùng ít hơn 63,3% generation token và nhanh hơn 27,8% trong benchmark.\n"
            "- GraphRAG chưa tự động tốt hơn mọi truy vấn; entity linking và edge ranking là hai điểm cần cải thiện."
        ),
    ]
    notebook["cells"] = cells
    nbf.write(notebook, OUTPUT)
    print(f"Notebook: {OUTPUT.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
