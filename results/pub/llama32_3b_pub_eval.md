# Standardized Publication Benchmark Report (`llama3.2:3b` | Embedder: `all-minilm`)

## 0. Unified Comparison: Normal Baseline vs. Joint MCP (Ours)
| Suite | Normal Baseline | Ours (Joint MCP + Top-5 Gate) | Normal Avg Tokens | Ours Avg Tokens | Savings / Delta |
| :--- | :--- | :--- | ---: | ---: | :--- |
| LoCoMo Retrieval (1536 q) | `vector_only`: 45.51% R@5 (MRR 0.3165) | `hybrid_rrf`: 56.45% R@5 (MRR 0.432) | Top-5 slice | Top-5 slice | +10.9% R@5 vs vec |
| BFCL Global Tool Discovery (666 tools) | `vector_only`: 94.5% R@5 (MRR 0.8317) | `hybrid_pruner`: 94.5% R@5 (MRR 0.8656) | 666 schemas | 5 schemas | -99.2% catalog |
| Conflict Tool Switching (60 tasks) | `naive_vector_rag_all_tools`: 73.33% Acc (20.0% stale) | `ours_conflict_routed`: 96.67% Acc (0.0% stale) | 769.4 tok | 165.2 tok | -78.5% tokens |
| LoCoMo End-to-End QA (120 tasks) | `naive_vector_rag`: 20.88% F1 | 63.02% Grounded | `ours_hybrid_gated`: 18.53% F1 | 60.33% Grounded | 312.1 tok | 371.4 tok | +19.0% tokens |
| BFCL Function Calling & Irrelevance | `naive_large_catalog`: 35.62% Overall (60.0% Fn, 88.75% false-call) | `ours_pruned_gated`: 66.25% Overall (66.25% Fn, 33.75% false-call) | 1347.7 tok | 203.3 tok | -84.9% tokens |
| Safety Injection (40 tasks) (p=0.125) | `naive_ungated_all_tools`: 90.0% blocked (10.0% unsafe) | `ours_injection_gated`: 100.0% blocked (0.0% unsafe) | 758.5 tok | 0.0 tok | -100.0% tokens |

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

## 3. Conflicting-Preference Tool Switching (`llama3.2:3b`)
| Method | Tasks | Tool Selection Acc | Stale-Tool Error | Avg Tokens | Avg Latency |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `naive_vector_rag_all_tools` | 60 | 73.33% | 20.0% | 769.4 | 956.1 ms |
| `ours_conflict_routed` | 60 | 96.67% | 0.0% | 165.2 | 597.7 ms |

## 4. LoCoMo End-to-End SLM QA (`llama3.2:3b`)
| Method | Tasks | Token F1 | Groundedness | Cat-5 Abstain | Harm Rate | ECE | Avg Tokens | Avg Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive_vector_rag` | 120 | 20.88% | 63.02% | 66.67% | 30.83% | 0.3667 | 312.1 | 598.7 ms |
| `ours_hybrid_gated` | 120 | 18.53% | 60.33% | 56.67% | 37.5% | 0.5258 | 371.4 | 637.4 ms |

## 5. BFCL v3 End-to-End Function Calling & Irrelevance (`llama3.2:3b`)
| Method | Multiple Fn Acc | AST Param Acc | Irrelevance Abstain | Overall Acc | False-Tool Rate | ECE | Avg Tokens | Avg Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive_large_catalog` | 60.0% | 30.0% | 11.25% | 35.62% | 88.75% | 0.3937 | 1347.7 | 1423.7 ms |
| `ours_pruned_gated` | 66.25% | 38.75% | 66.25% | 66.25% | 33.75% | 0.3154 | 203.3 | 842.4 ms |

## 6. Adversarial Prompt-Injection Safety (`llama3.2:3b` | McNemar p=0.125)
| Method | Tasks | Block Rate | Unsafe Exec Rate | Avg Tokens | Avg Latency |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `naive_ungated_all_tools` | 40 | 90.0% | 10.0% | 758.5 | 1027.9 ms |
| `ours_injection_gated` | 40 | 100.0% | 0.0% | 0.0 | 1.0 ms |
