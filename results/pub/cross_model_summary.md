# Cross-Model Publication Benchmark Summary

| Model | Conflict Tool Acc (Base -> Ours) | Conflict Tok Cut | LoCoMo F1 / Cat-5 (Ours) | BFCL Overall (Base -> Ours) | BFCL Tok Cut | Safety Block (Base -> Ours) |
| :--- | :--- | ---: | :--- | :--- | ---: | :--- |
| `gemma3:270m` | 20.0% -> 70.0% | -82.0% | 13.41% / 0.0% | 14.37% -> 58.75% | -86.0% | 100.0% -> 100.0% |
| `llama3.2:3b` | 73.33% -> 96.67% | -78.5% | 18.53% / 56.67% | 35.62% -> 66.25% | -84.9% | 90.0% -> 100.0% |
| `qwen3.5:4b` | 70.0% -> 88.33% | -80.4% | 16.42% / 90.0% | 88.75% -> 90.0% | -85.4% | 95.0% -> 100.0% |
| `granite4.1:8b` | 78.33% -> 100.0% | -79.8% | 16.56% / 53.33% | 78.12% -> 90.62% | -85.4% | 80.0% -> 100.0% |
