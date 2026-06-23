# LAB19 API Cost Report

Chi phí dưới đây là ước tính cho pipeline chính; OpenAI Usage Dashboard là nguồn billing chính thức.

| Giai đoạn | Token | Thời gian | Chi phí ước tính |
|---|---:|---:|---:|
| LangExtract toàn corpus | 1,403,641 input + 1,001,038 output | 3,184.3 giây | $0.8112 |
| Flat RAG embedding index | 338,729 embedding | 17.374 giây | $0.0068 |
| Benchmark + LLM judge | 114,073 generation; 344 embedding | measured per query | $0.0230 |

**Tổng pipeline chính ước tính: $0.8409.**

Không bao gồm pilot, smoke test, sample query và các request thử nghiệm.

Nguồn giá (kiểm tra ngày 23/06/2026):
- https://developers.openai.com/api/docs/models/gpt-4o-mini
- https://developers.openai.com/api/docs/models/text-embedding-3-small
