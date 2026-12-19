# Standardized Publication Benchmark Report (`qwen3.5:4b` | Embedder: `all-minilm`)

## 0. Unified Comparison: Normal Baseline vs. Joint MCP (Ours)
| Suite | Normal Baseline | Ours (Joint MCP + Top-5 Gate) | Token / Schema Impact |
| :--- | :--- | :--- | :--- |
| LoCoMo Retrieval (1536 q) | `vector_only`: 45.51% R@5 (MRR 0.3165) | `hybrid_rrf`: 56.45% R@5 (MRR 0.432) | Top-5 slice |
| BFCL Global Tool Discovery (666 tools) | `vector_only`: 94.5% R@5 (MRR 0.8317) | `hybrid_pruner`: 94.5% R@5 (MRR 0.8656) | -99.2% catalog |

## 1. LoCoMo Multi-Session Retrieval (Standard IR Metrics)
| Retriever | Queries | Recall@1 | Recall@3 | Recall@5 | MRR@10 | NDCG@5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `vector_only` | 1536 | 21.09% | 37.96% | 45.51% | 0.3165 | 0.3082 |
| `bm25_fts5` | 1536 | 28.58% | 43.75% | 50.0% | 0.3772 | 0.3721 |
| `hybrid_rrf` | 1536 | 33.72% | 49.48% | 56.45% | 0.432 | 0.4258 |

## 2. BFCL v3 Global-Catalog Tool Retrieval (666 Unique Tools, 200 Queries)
| Pruner | Recall@1 | Recall@3 | Recall@5 | MRR@10 | NDCG@5 | Schema Token Cut |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25_overlap` | 59.0% | 74.5% | 76.5% | 0.6749 | 0.6912 | 99.2% |
| `vector_only` | 74.5% | 91.5% | 94.5% | 0.8317 | 0.8584 | 99.2% |
| `hybrid_pruner` | 80.5% | 91.5% | 94.5% | 0.8656 | 0.8832 | 99.2% |
