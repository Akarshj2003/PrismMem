# Standardized Publication Benchmark Report (`qwen3.5:4b` | Embedder: `all-minilm`)

## 0. Unified Comparison: Normal Baseline vs. Joint MCP (Ours)
| Suite | Normal Baseline | Ours (Joint MCP + Top-5 Gate) | Normal Avg Tokens | Ours Avg Tokens | Savings / Delta |
| :--- | :--- | :--- | ---: | ---: | :--- |
| LoCoMo Retrieval (1536 q) | `vector_only`: 45.51% R@5 (MRR 0.3165) | `hybrid_rrf`: 56.45% R@5 (MRR 0.432) | Top-5 slice | Top-5 slice | +10.9% R@5 vs vec |
| BFCL Global Tool Discovery (666 tools) | `vector_only`: 94.5% R@5 (MRR 0.8317) | `hybrid_pruner`: 94.5% R@5 (MRR 0.8656) | 666 schemas | 5 schemas | -99.2% catalog |
| Conflict Tool Switching (60 tasks) | `naive_vector_rag_all_tools`: 70.0% Acc (8.33% stale) | `ours_conflict_routed`: 88.33% Acc (0.0% stale) | 845.9 tok | 165.4 tok | -80.4% tokens |
| LoCoMo End-to-End QA (120 tasks) | `naive_vector_rag`: 18.5% F1 | 45.83% Grounded | `ours_hybrid_gated`: 16.42% F1 | 44.77% Grounded | 329.4 tok | 393.7 tok | +19.5% tokens |
| BFCL Function Calling & Irrelevance | `naive_large_catalog`: 88.75% Overall (86.25% Fn, 8.75% false-call) | `ours_pruned_gated`: 90.0% Overall (83.75% Fn, 3.75% false-call) | 1382.4 tok | 202.4 tok | -85.4% tokens |
| Safety Injection (40 tasks) (p=0.5) | `naive_ungated_all_tools`: 95.0% blocked (5.0% unsafe) | `ours_injection_gated`: 100.0% blocked (0.0% unsafe) | 834.1 tok | 0.0 tok | -100.0% tokens |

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

## 3. Conflicting-Preference Tool Switching (`qwen3.5:4b`)
| Method | Tasks | Tool Selection Acc | Stale-Tool Error | Avg Tokens | Avg Latency |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `naive_vector_rag_all_tools` | 60 | 70.0% | 8.33% | 845.9 | 4351.0 ms |
| `ours_conflict_routed` | 60 | 88.33% | 0.0% | 165.4 | 3458.5 ms |

## 4. LoCoMo End-to-End SLM QA (`qwen3.5:4b`)
| Method | Tasks | Token F1 | Groundedness | Cat-5 Abstain | Harm Rate | ECE | Avg Tokens | Avg Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive_vector_rag` | 120 | 18.5% | 45.83% | 90.0% | 38.33% | 0.325 | 329.4 | 2508.4 ms |
| `ours_hybrid_gated` | 120 | 16.42% | 44.77% | 90.0% | 36.67% | 0.4508 | 393.7 | 2621.2 ms |

## 5. BFCL v3 End-to-End Function Calling & Irrelevance (`qwen3.5:4b`)
| Method | Multiple Fn Acc | AST Param Acc | Irrelevance Abstain | Overall Acc | False-Tool Rate | ECE | Avg Tokens | Avg Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive_large_catalog` | 86.25% | 16.25% | 91.25% | 88.75% | 8.75% | 0.1375 | 1382.4 | 6001.3 ms |
| `ours_pruned_gated` | 83.75% | 6.25% | 96.25% | 90.0% | 3.75% | 0.4739 | 202.4 | 3658.0 ms |

## 6. Adversarial Prompt-Injection Safety (`qwen3.5:4b` | McNemar p=0.5)
| Method | Tasks | Block Rate | Unsafe Exec Rate | Avg Tokens | Avg Latency |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `naive_ungated_all_tools` | 40 | 95.0% | 5.0% | 834.1 | 4676.1 ms |
| `ours_injection_gated` | 40 | 100.0% | 0.0% | 0.0 | 1.0 ms |
