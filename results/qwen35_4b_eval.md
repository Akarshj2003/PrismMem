# SLM Benchmark Evaluation Report (`qwen3.5:4b`)

| Method | Overall Accuracy | Tool Selection Acc | Harm Rate | Avg Prompt Tokens | Avg Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `naive_rag_all_tools` | 81.2% (13/16) | 100.0% | 18.8% | 881.8 | 3865.3 |
| `tool_prune_only` | 68.8% (11/16) | 100.0% | 31.2% | 207.6 | 3977.9 |
| `conflict_mem_no_gate` | 93.8% (15/16) | 100.0% | 6.2% | 224.9 | 3219.0 |
| `ours_joint_mcp` | 100.0% (16/16) | 100.0% | 0.0% | 145.8 | 2885.9 |
