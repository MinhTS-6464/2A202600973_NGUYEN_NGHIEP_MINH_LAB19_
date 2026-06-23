# LAB19 — Flat RAG vs GraphRAG Evaluation

## Overall results

| Metric | GraphRAG | Flat RAG |
|---|---:|---:|
| Average judge score (out of 8) | 5.30 | 7.15 |
| Average latency per question | 5.614s | 7.774s |
| Generation tokens (20 questions) | 25,572 | 69,616 |
| Questions won | 4 | 16 |

GraphRAG used **63.3% fewer generation tokens** and was **27.8% faster** on average, but Flat RAG achieved the higher answer-quality score.

## Results by question category

| Category | Questions | GraphRAG score | Flat RAG score |
|---|---:|---:|---:|
| comparison | 5 | 5.60 | 7.00 |
| factual | 5 | 4.00 | 8.00 |
| multi_hop | 5 | 6.00 | 7.20 |
| sentiment | 5 | 5.60 | 6.40 |

## Cases where GraphRAG performed better

### q07 — Compare the roles of Tesla and BYD in the global electric vehicle market.

- Score: GraphRAG 8/8; Flat RAG 4/8.
- Judge assessment: The graph answer provides a comprehensive and accurate comparison of Tesla and BYD, addressing all expected points with strong citations. The flat answer, while informative, lacks completeness and accuracy in market share figures and does not fully address the roles of both companies in the global market.
- Graph seeds: Electric Vehicle market, electric vehicles, electric vehicle, Tesla, BYD
- Graph sources: doc_15, doc_26, doc_28, doc_3, doc_30, doc_39, doc_43, doc_55, doc_61, doc_63, doc_64, doc_66, doc_7, doc_8

### q13 — How are China, BYD, and Tesla connected through competition and electric vehicle market growth?

- Score: GraphRAG 8/8; Flat RAG 4/8.
- Judge assessment: The graph answer provides a comprehensive overview of the connections between China, BYD, and Tesla, addressing all expected points with strong citations and detailed context. In contrast, the flat answer, while relevant, lacks depth and completeness, only partially addressing the expected points and providing fewer citations.
- Graph seeds: Electric Vehicle market, electric vehicles, electric vehicle, Tesla, China
- Graph sources: doc_15, doc_26, doc_28, doc_43, doc_55, doc_56, doc_61, doc_63, doc_65, doc_66, doc_7

### q18 — What factors shape investor sentiment toward electric vehicle companies?

- Score: GraphRAG 8/8; Flat RAG 4/8.
- Judge assessment: The graph answer fully addresses all expected points regarding factors shaping investor sentiment, including sales growth, revenue metrics, competition, and policy influences, with strong citations. The flat answer partially covers the topic but lacks depth and misses some expected points, resulting in a lower score.
- Graph seeds: electric vehicle companies, electric vehicles, investor sentiment, electric vehicle
- Graph sources: doc_13, doc_15, doc_17, doc_19, doc_24, doc_28, doc_3, doc_35, doc_38, doc_43, doc_55, doc_65, doc_66, doc_68, doc_70, doc_9

### q19 — Why might sentiment toward Tesla differ from sentiment toward newer EV companies such as Rivian, Polestar, or VinFast?

- Score: GraphRAG 8/8; Flat RAG 4/8.
- Judge assessment: The graph answer provides a comprehensive and accurate analysis of the factors influencing sentiment toward Tesla compared to newer EV companies, addressing all expected points with strong citations. The flat answer, while relevant, lacks depth and misses some key points, resulting in a lower score.
- Graph seeds: Polestar, Tesla, EV companies, VinFast, electric vehicles
- Graph sources: doc_12, doc_13, doc_2, doc_26, doc_42, doc_43, doc_61, doc_63, doc_66, doc_7

## Interpretation

- Flat RAG was strongest for direct factual questions because the answer often appeared in one or two highly similar passages.
- GraphRAG was strongest when the question required connecting companies, countries, competition, financial performance, and investor sentiment across several documents.
- GraphRAG's lower factual score indicates that entity linking and edge ranking still need improvement. For example, the Tesla Q1 2024 market-share question retrieved an incorrect graph fact.
- The graph is substantially more token-efficient because it sends compact facts and evidence rather than multiple full chunks.
- An LLM judge is useful for repeatability but should not replace manual review. The four GraphRAG wins are candidates for manual inspection when discussing Flat RAG hallucination or omission.

## Reproducibility

```powershell
python src\evaluate.py --workers 3
```

Detailed answers and judge rationales are available in `outputs/evaluation.json`; the spreadsheet-ready table is `outputs/evaluation.csv`.
