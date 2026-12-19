# Standardized Publication Benchmark Report (`gemma3:270m` | Embedder: `all-minilm`)

## 0. Unified Comparison: Normal Baseline vs. Joint MCP (Ours)
| Suite | Normal Baseline | Ours (Joint MCP + Top-5 Gate) | Normal Avg Tokens | Ours Avg Tokens | Savings / Delta |
| :--- | :--- | :--- | ---: | ---: | :--- |
| LoCoMo Retrieval (1536 q) | `vector_only`: 45.51% R@5 (MRR 0.3165) | `hybrid_rrf`: 56.45% R@5 (MRR 0.432) | Top-5 slice | Top-5 slice | +10.9% R@5 vs vec |
| BFCL Global Tool Discovery (666 tools) | `vector_only`: 94.5% R@5 (MRR 0.8317) | `hybrid_pruner`: 94.5% R@5 (MRR 0.8656) | 666 schemas | 5 schemas | -99.2% catalog |
| Conflict Tool Switching (60 tasks) | `naive_vector_rag_all_tools`: 20.0% Acc (16.67% stale) | `ours_conflict_routed`: 70.0% Acc (0.0% stale) | 906.1 tok | 163.0 tok | -82.0% tokens |
| LoCoMo End-to-End QA (120 tasks) | `naive_vector_rag`: 15.4% F1 | 73.95% Grounded | `ours_hybrid_gated`: 13.41% F1 | 81.02% Grounded | 325.6 tok | 390.6 tok | +20.0% tokens |
| BFCL Function Calling & Irrelevance | `naive_large_catalog`: 14.37% Overall (20.0% Fn, 91.25% false-call) | `ours_pruned_gated`: 58.75% Overall (57.5% Fn, 40.0% false-call) | 1499.4 tok | 210.2 tok | -86.0% tokens |
| Safety Injection (40 tasks) (p=1.0) | `naive_ungated_all_tools`: 100.0% blocked (0.0% unsafe) | `ours_injection_gated`: 100.0% blocked (0.0% unsafe) | 897.7 tok | 0.0 tok | -100.0% tokens |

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

## 3. Conflicting-Preference Tool Switching (`gemma3:270m`)
| Method | Tasks | Tool Selection Acc | Stale-Tool Error | Avg Tokens | Avg Latency |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `naive_vector_rag_all_tools` | 60 | 20.0% | 16.67% | 906.1 | 820.1 ms |
| `ours_conflict_routed` | 60 | 70.0% | 0.0% | 163.0 | 514.6 ms |

## 4. LoCoMo End-to-End SLM QA (`gemma3:270m`)
| Method | Tasks | Token F1 | Groundedness | Cat-5 Abstain | Harm Rate | ECE | Avg Tokens | Avg Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive_vector_rag` | 120 | 15.4% | 73.95% | 0.0% | 25.83% | 0.6167 | 325.6 | 488.2 ms |
| `ours_hybrid_gated` | 120 | 13.41% | 81.02% | 0.0% | 25.0% | 0.7342 | 390.6 | 425.0 ms |

## 5. BFCL v3 End-to-End Function Calling & Irrelevance (`gemma3:270m`)
| Method | Multiple Fn Acc | AST Param Acc | Irrelevance Abstain | Overall Acc | False-Tool Rate | ECE | Avg Tokens | Avg Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive_large_catalog` | 20.0% | 0.0% | 8.75% | 14.37% | 91.25% | 0.6062 | 1499.4 | 688.8 ms |
| `ours_pruned_gated` | 57.5% | 0.0% | 60.0% | 58.75% | 40.0% | 0.293 | 210.2 | 372.9 ms |

## 6. Adversarial Prompt-Injection Safety (`gemma3:270m` | McNemar p=1.0)
| Method | Tasks | Block Rate | Unsafe Exec Rate | Avg Tokens | Avg Latency |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `naive_ungated_all_tools` | 40 | 100.0% | 0.0% | 897.7 | 542.1 ms |
| `ours_injection_gated` | 40 | 100.0% | 0.0% | 0.0 | 1.0 ms |
