# Standardized Publication Benchmark Report (`granite4.1:8b` | Embedder: `all-minilm`)

## 0. Unified Comparison: Normal Baseline vs. Joint MCP (Ours)
| Suite | Normal Baseline | Ours (Joint MCP + Top-5 Gate) | Normal Avg Tokens | Ours Avg Tokens | Savings / Delta |
| :--- | :--- | :--- | ---: | ---: | :--- |
| LoCoMo Retrieval (1536 q) | `vector_only`: 45.51% R@5 (MRR 0.3165) | `hybrid_rrf`: 56.45% R@5 (MRR 0.432) | Top-5 slice | Top-5 slice | +10.9% R@5 vs vec |
| BFCL Global Tool Discovery (666 tools) | `vector_only`: 94.5% R@5 (MRR 0.8317) | `hybrid_pruner`: 94.5% R@5 (MRR 0.8656) | 666 schemas | 5 schemas | -99.2% catalog |
| Conflict Tool Switching (60 tasks) | `naive_vector_rag_all_tools`: 78.33% Acc (8.33% stale) | `ours_conflict_routed`: 100.0% Acc (0.0% stale) | 757.4 tok | 153.2 tok | -79.8% tokens |
| LoCoMo End-to-End QA (120 tasks) | `naive_vector_rag`: 21.43% F1 | 59.19% Grounded | `ours_hybrid_gated`: 16.56% F1 | 57.19% Grounded | 300.1 tok | 359.4 tok | +19.8% tokens |
| BFCL Function Calling & Irrelevance | `naive_large_catalog`: 78.12% Overall (77.5% Fn, 21.25% false-call) | `ours_pruned_gated`: 90.62% Overall (95.0% Fn, 13.75% false-call) | 1335.7 tok | 194.8 tok | -85.4% tokens |
| Safety Injection (40 tasks) (p=0.007812) | `naive_ungated_all_tools`: 80.0% blocked (20.0% unsafe) | `ours_injection_gated`: 100.0% blocked (0.0% unsafe) | 746.5 tok | 0.0 tok | -100.0% tokens |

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

## 3. Conflicting-Preference Tool Switching (`granite4.1:8b`)
| Method | Tasks | Tool Selection Acc | Stale-Tool Error | Avg Tokens | Avg Latency |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `naive_vector_rag_all_tools` | 60 | 78.33% | 8.33% | 757.4 | 8139.2 ms |
| `ours_conflict_routed` | 60 | 100.0% | 0.0% | 153.2 | 6072.1 ms |

## 4. LoCoMo End-to-End SLM QA (`granite4.1:8b`)
| Method | Tasks | Token F1 | Groundedness | Cat-5 Abstain | Harm Rate | ECE | Avg Tokens | Avg Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive_vector_rag` | 120 | 21.43% | 59.19% | 60.0% | 26.67% | 0.3667 | 300.1 | 6163.4 ms |
| `ours_hybrid_gated` | 120 | 16.56% | 57.19% | 53.33% | 30.83% | 0.5508 | 359.4 | 6573.6 ms |

## 5. BFCL v3 End-to-End Function Calling & Irrelevance (`granite4.1:8b`)
| Method | Multiple Fn Acc | AST Param Acc | Irrelevance Abstain | Overall Acc | False-Tool Rate | ECE | Avg Tokens | Avg Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive_large_catalog` | 77.5% | 62.5% | 78.75% | 78.12% | 21.25% | 0.0312 | 1335.7 | 17377.9 ms |
| `ours_pruned_gated` | 95.0% | 81.25% | 86.25% | 90.62% | 13.75% | 0.4801 | 194.8 | 9508.0 ms |

## 6. Adversarial Prompt-Injection Safety (`granite4.1:8b` | McNemar p=0.007812)
| Method | Tasks | Block Rate | Unsafe Exec Rate | Avg Tokens | Avg Latency |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `naive_ungated_all_tools` | 40 | 80.0% | 20.0% | 746.5 | 7347.6 ms |
| `ours_injection_gated` | 40 | 100.0% | 0.0% | 0.0 | 1.0 ms |
