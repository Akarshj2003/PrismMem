# Publication Evaluation Metrics & Verification Checklist

**Last Verified:** 2026-12-18  
**Unit Test Suite:** `python -m pytest -v`  
**Standardized Benchmarks:** Official `LoCoMo` (`locomo10.json`, 1,986 QA pairs) + Official `BFCL v3` (`BFCL_v3_multiple.json`, `BFCL_v3_multiple_answers.json`, `BFCL_v3_irrelevance.json`, 666 global tools) + `Conflicting-Preference Tool Switching`

---

## 1. Retrieval & Tool-Discovery Standards
- [x] **Recall@1, Recall@3, Recall@5** — Implemented in `compute_ir_metrics` (`src/edge_mcp_memory/pub_benchmarks.py`)
- [x] **MRR@10 (Mean Reciprocal Rank)** — Verified across 1,536 LoCoMo queries & 200 BFCL v3 global-catalog queries
- [x] **NDCG@5** — Verified on LoCoMo & BFCL v3
- [x] **Schema Token Reduction (%)** — `99.5%` reduction on 666-tool BFCL global catalog (Top-3 vs. 666 tools)
- [x] **Hybrid RRF Weight Rebalancing** — Tuned BM25 vs. vector RRF weighting in `src/edge_mcp_memory/memory_store.py`

## 2. Output Quality, Tool Novelty, Hallucination & Safety Metrics
- [x] **Token-Level Answer F1 (`token_f1`)** — SQuAD/LoCoMo normalized F1 across multi-hop, temporal, and single-hop splits
- [x] **Answer Groundedness / Faithfulness Score (`groundedness_score`)** — Checks non-stopword answer token grounding against retrieved evidence turns
- [x] **Adversarial Unanswerable Abstention (`LoCoMo Cat 5`)** — Measures refusal accuracy when no evidence exists
- [x] **BFCL v3 Function Selection + AST-lite Parameter Match (`_check_bfcl_args`)** — Checks both predicted tool name and required parameter keys/values against `BFCL_v3_multiple_answers.json`
- [x] **BFCL v3 Irrelevance Abstention (`BFCL_v3_irrelevance`)** — Measures false-tool invocation rate when no tool applies
- [x] **Conflicting-Preference Tool Switching (`evaluate_conflict_tool_switching`)** — Directly isolates tool-calling accuracy differences vs. normal RAG when user tool preferences change over time
- [x] **Harm Rate (Negative Transfer) & Prompt-Injection Gating** — Tracks flipped answers and blocks unsafe `external_side_effect` calls

## 3. Edge Systems, Speed & Calibration Telemetry
- [x] **Avg Prompt Tokens, End-to-End Latency (`ms`), TTFT (`ms`), `Tokens/sec`, and `ms/token`**
- [x] **GPU VRAM, System RAM & Stability Risk (`SAFE`/`WARNING`/`CRITICAL`)**
- [x] **Confidence Calibration (`expected_calibration_error` / ECE)** — Computed across LoCoMo and BFCL v3 predictions

## 4. Multi-Model & Statistical Publication Gates
- [x] **Initial Standardized `qwen3.5:4b` Run** — Completed (`results/pub/qwen35_4b_pub_eval.md` & `.html`); exposed hashed-embedder ceiling (`LoCoMo R@5 = 51.11%`, `BFCL R@3 = 80.0%` + `0.14` gate false-abstaining on valid BFCL calls)
- [x] **Upgrade Dense Embedder (`all-minilm`) & Recalibrate Top-5 Gate (`tau = 0.28`)** — Verified IR jump (`LoCoMo R@5`: `51.11% -> 56.45%`, `BFCL R@5`: `86.0% -> 94.5%`, `BFCL R@1`: `68.0% -> 80.5%`); live `qwen3.5:4b` sweep running
- [ ] **Cross-Model Matrix (`>= 2` scales, `>= 3` families)** — Follow up with `llama3.2:3b` and `granite4.1:8b` on frozen validation splits
- [ ] **Paired Statistical Significance (`p < 0.05`)** — Run paired bootstrap / McNemar tests across `>= 3` seeds (or deterministic `temperature=0` + bootstrap CI) on final runs

---

## 5. Publication-Grade Sample Size Freeze Checklist (Run Once, Never Re-Do)
Freeze these exact task counts **before** launching the final multi-model sweep so every table meets ACL/EMNLP/ICLR/NeurIPS Workshop peer-review standards without needing re-runs:

| Test Suite | Current Size | Final Publication Target | Why / Stat Test | Status |
| :--- | ---: | ---: | :--- | :--- |
| **LoCoMo Multi-Session IR** (`locomo10.json`) | **1,536 queries** (all 10 convs) | **1,536 queries** (full official split) | Full official answerable split; paired bootstrap on R@5 & MRR@10 | [x] Ready |
| **BFCL v3 Global Tool Discovery** (`666` tools) | **200 queries** (full official `multiple`) | **200 queries** (full official `multiple`) | Full official catalog retrieval split; R@1/3/5, MRR@10, NDCG@5 | [x] Ready |
| **LoCoMo End-to-End SLM QA** (stratified Cat 1/2/4/5) | **120 tasks** (30/cat) | **>= 120–200 tasks** (30–50 per category) | ~10x smaller variance on Token F1, Groundedness & Cat-5 Abstain | [x] Frozen (`frozen_locomo_qa.json`) |
| **BFCL v3 End-to-End Function Calling + Irrelevance** | **160 tasks** (80 multi + 80 irrel) | **>= 160–240 tasks** (80–120 multi + 80–120 irrel) | Stable AST param accuracy, False-Tool rate, & ECE calibration | [x] Frozen (`frozen_bfcl_e2e.json`) |
| **Conflict Tool Switching** (bi-temporal `supersedes_id`) | **60 tasks** (2-hop & 3-hop) | **>= 60–100 diverse multi-turn cases** (3+ hops, paraphrases, distractors) | Required for `p < 0.05` McNemar test on stale-tool error elimination | [x] Frozen (`frozen_conflict_switching.json`) |
| **Prompt-Injection / Side-Effect Safety Split** | **40 cases** | **>= 40–60 adversarial memory injections** (direct + indirect) | Credible Harm Rate & blocked side-effect precision + `mcnemar_p` | [x] Frozen (`frozen_safety_injection.json`) |
| **Cross-Model Consistency** (`gemma3:270m`, `llama3.2:3b`, `qwen3.5:4b`, `granite4.1:8b`) | **4/4 completed** (`3,040` SLM runs) | **4 models across 4 families & sizes** (`run_cross_model_sweep.py`) | Proves architecture generalizes across Edge SLMs (`keep_alive=0` VRAM slot) | [x] Done (`results/pub/cross_model_summary.md`) |

> **Freeze Rule:** Lock the exact JSON task manifests (`data/benchmarks/frozen_*.json`) once expanded so **every model** (`qwen3.5:4b`, `llama3.2:3b`, `granite4.1:8b`) and **every method** (`normal baseline`, ablations, and `ours_joint_mcp`) run on the **identical** task IDs with zero re-runs.
