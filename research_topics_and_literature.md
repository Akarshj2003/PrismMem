# Research Paper Planning: AI Agent Memory & Small-Model RAG

**Workspace:** `d:\stu\fun speck`  
**Saved:** 2026-12-18  
**Focus Area:** Making AI agent memory and Retrieval-Augmented Generation (RAG) work reliably and efficiently with Small Language Models (SLMs, ~1.5B–8B parameters).

---

## 1. Candidate Publishable Paper Topics

### Option 1: Selective & Abstaining Memory/RAG Gating for Small Language Models
- **Core Problem:** Retrieving a seemingly relevant memory or RAG chunk does not guarantee better answers; on small models (1.5B–7B), stale, off-topic, or slightly mismatched context frequently misleads reasoning and increases hallucination/harm.
- **Proposed Direction:** A lightweight uncertainty/risk gate (e.g., retrieval score margin, small NLI/cross-encoder contradiction detector, or calibrated first-token log-probability margin) that decides per query whether to inject memory, retrieve more, or abstain.
- **Candidate Benchmarks:** LoCoMo, LongMemEval-S, multi-hop RAG (HotpotQA, MuSiQue).
- **Key Metrics:** Accuracy / F1 / Macro EM, Harm Rate (cases where memory hurts vs. no-memory), Abstention Precision, Inference Token Cost & Latency.
- **Target Venues:** ACL / EMNLP / ICLR / NeurIPS workshops (Efficient Reasoning, Agentic Memory), IEEE conferences, *Knowledge-Based Systems*.

### Option 2: Zero-LLM-Write, Conflict-Safe Episodic Memory Graphs for SLMs
- **Core Problem:** Asking a 2B–4B model to summarize or rewrite memory at write time drops constraints and mixes up temporary exceptions vs. permanent updates. Even recent deterministic zero-LLM-write systems still struggle sharply on multi-hop conflict resolution (e.g., LongMemOS reports 91.00% CR-SH vs. 10.00% CR-MH on MemoryAgentBench).
- **Proposed Direction:** A deterministic / lightweight-NLP write path (immutable raw log + entity/time/supersedes graph + small NLI conflict linker) paired with a conflict-resolved, compact context packer designed specifically so 3B–7B SLMs never see contradictory evidence.
- **Candidate Benchmarks:** LongMemEval-S/M, LoCoMo, MemoryAgentBench (specifically temporal & conflict-resolution splits).
- **Key Metrics:** Single-hop & Multi-hop Conflict Resolution Accuracy, Update Accuracy, Memory Footprint (MB), Write & Read Latency.
- **Target Venues:** *Information Processing & Management*, *Expert Systems with Applications*, IEEE/ACM edge-AI or agent venues.

### Option 3: Query-Adaptive Memory Compression & Representation Routing for Small-Context Agents
- **Core Problem:** No single memory view (raw text vs. consolidated summary vs. relational graph) dominates across all query types, and small models degrade quickly as prompt length grows.
- **Proposed Direction:** A budget-aware memory router/formatter tailored for SLMs under strict token caps (e.g., 256 / 512 / 1024 tokens), dynamically selecting between exact raw snippets (entities/numbers), compressed timelines (temporal queries), and compact relational triplets (multi-hop queries).
- **Candidate Benchmarks:** LoCoMo, LongMemEval-S, PerLTQA.
- **Key Metrics:** Accuracy / F1 vs. Token Budget curves (Pareto frontier), 3B+Router vs. naive 7B–8B RAG baselines, Latency.
- **Target Venues:** *Transactions on Machine Learning Research (TMLR)*, *IEEE Access*, NLP/Agentic AI conferences.

---

## 2. Recent Reference Papers (arXiv, Dec 2026)

Retrieved via `literature-search-arxiv`:

1. **VERGE-Mem: Counterfactual Policy Learning for Action-Conditioned Memory Intervention** (Dec 2026)
   - Authors: Wenzhe Huang, Jiabao Dou, Canran Xiao
   - URL: https://arxiv.org/pdf/2612.27839v1
   - Notes: Reframes memory reuse as action-conditioned intervention (when to probe/intervene vs. act unassisted); reports +4.6 percentage points average improvement with 37.0% fewer inference tokens on ALFWorld, WebShop, ScienceWorld, and Search-Augmented QA.

2. **T$^2$-Cache: Selective Procedural Memory Intervention for Search Agents** (Dec 2026)
   - Authors: Yuming Zhuang, Chuyu Fang, Yiqi Tong, Yiming Zhu, Wei Guo, Fuzhen Zhuang
   - URL: https://arxiv.org/pdf/2612.24730v1
   - Notes: Scores top-5 retrieved procedures for expected gain vs. downside risk and either inserts at most one safe procedure or abstains; raises Macro EM over no-memory Search-R1 from 25.1% to 32.0% (3B) and 32.5% to 38.1% (7B).

3. **GuardMem: A Risk-Aware Gated Long-Term Memory System for IoT Edge Agents** (Dec 2026)
   - Authors: Pengfeng Song, Yanan Gao
   - URL: https://arxiv.org/pdf/2612.12439v1
   - Notes: Studies 1.5B–3.8B quantized SLMs on edge hardware; uses raw-log pointers, bi-temporal state table, causal mention frequency, and calibrated first-token log-probability margins; evaluated on LongMemEval-S. Code/datasets linked in paper: https://github.com/sungkites/GuardMem

4. **Different Strokes for Different Folks: Memory Transformation Routing for LLM Agents (MemRx)** (Dec 2026)
   - Authors: Zhenyu Lei, Jundong Li
   - URL: https://arxiv.org/pdf/2612.10320v1
   - Notes: Shows raw vs. consolidated vs. relational memory views help different queries; introduces Probe-Conditioned Routing (PCR) and Dual-Level Utility Supervision (DUS) on LoCoMo and PerLTQA.

5. **LongMemOS: Zero-LLM-Write Deterministic Long-Term Memory for Enterprise AI Agents** (Dec 2026)
   - Authors: Yi Wang
   - URL: https://arxiv.org/pdf/2612.04831v1
   - Notes: Zero-LLM, zero-embedding write path with append-only store, supersedes chains, and lightweight graph index; evaluated on LongMemEval-S/M, LoCoMo, BEAM, PersonaMem-v2, and MemoryAgentBench (highlights 91.00% CR-SH vs. 10.00% CR-MH). Audit kit linked in paper: https://github.com/LongmemOS/longmemos-benchmarks

---

## 3. Next Steps When Resuming
1. Choose one of the 3 options (or a hybrid).
2. Confirm available compute (CPU / Google Colab T4 / local GPU VRAM).
3. Download 2–3 baseline paper PDFs to inspect exact prompts, dataset splits, and baselines.
4. Design the minimal reproducible prototype and paper outline (LaTeX or Markdown).
