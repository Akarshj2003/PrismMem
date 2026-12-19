<div align="center">

# 🔷 PrismMem

### **Pr**uned **I**ntent & **S**upersedes **M**emory

**A lightweight, MCP-compliant hybrid local memory & classifier-routed tool plane for Small Language Models (SLMs).**

<p>
  <a href="#-architecture"><img src="https://img.shields.io/badge/Protocol-MCP_v2-6366f1?style=for-the-badge" alt="MCP v2"></a>
  <a href="#-cross-model-benchmark-results"><img src="https://img.shields.io/badge/Token_Reduction-~80–86%25-10b981?style=for-the-badge" alt="Token Reduction"></a>
  <a href="#-cross-model-benchmark-results"><img src="https://img.shields.io/badge/Safety_Block-100%25-ef4444?style=for-the-badge" alt="Safety Block 100%"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="#-quick-start"><img src="https://img.shields.io/badge/Storage-SQLite_FTS5_+_RRF-003B57?style=for-the-badge&logo=sqlite&logoColor=white" alt="SQLite FTS5"></a>
</p>

<p>
  <a href="#-why-prismmem">Why PrismMem</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-cross-model-benchmark-results">Benchmarks</a> •
  <a href="#-visual-showcase">Showcase</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-repository-layout">Structure</a>
</p>

</div>

---

## 🎯 Why PrismMem?

Small Language Models (**270M – 8B parameters**) running on edge hardware break when you hand them raw chat logs and dozens of MCP tool schemas at once. **PrismMem** sits in front of the SLM as a fast, deterministic-first routing and memory plane:

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>❌ Without PrismMem</h3>
      <ul>
        <li><b>Tool catalog bloat</b> floods context windows and collapses tool-selection accuracy.</li>
        <li><b>Flat Vector RAG</b> mixes stale facts with updated ones, triggering hallucinations.</li>
        <li><b>Write-time LLM summaries</b> by 2B–4B models drop constraints and temporary rules.</li>
        <li><b>Prompt injections</b> embedded in memory can trigger destructive side-effect tools.</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>✅ With PrismMem</h3>
      <ul>
        <li><b>Pruned Top-<i>k</i> MCP routing</b> cuts prompt tool tokens by <b>78%–86%</b>.</li>
        <li><b>Bi-temporal <code>supersedes</code> graph</b> keeps history intact while returning only active truth.</li>
        <li><b>Zero-LLM-write SQLite + FTS5 + RRF</b> preserves 100% of raw facts with zero foreground latency.</li>
        <li><b>Confidence &amp; injection safety gate</b> abstains on weak matches and blocks <b>100%</b> of unsafe actions.</li>
      </ul>
    </td>
  </tr>
</table>

---

## 🏗 Architecture

```mermaid
flowchart TD
    Q["User Query"] --> S1["Stage 1: CPU Intent & Confidence Classifier (&lt;1 ms)<br/>Direct | Recall | Write | Tool | Memory+Tool"]
    S1 -->|"Recall / Memory+Tool"| S2A["Stage 2A: Native MCP Memory Server<br/>Immutable SQLite + FTS5 + Dense Vector RRF<br/>Bi-temporal supersedes_id tracking"]
    S1 -->|"Tool / Memory+Tool"| S2B["Stage 2B: Memory-Conditioned MCP Tool Pruner<br/>Prunes catalog to Top-k relevant schemas<br/>Risk tiers: read_only / memory_write / external_side_effect"]
    S2A -->|"Active preferences &amp; conflict-free facts"| S2B
    S2A --> S3["Stage 3: Local Small Language Model (270M – 8B)<br/>Clean context + 2–5 MCP tools"]
    S2B --> S3
    S1 -.->|"Low confidence / injection flagged"| GATE["Abstention &amp; Side-Effect Safety Gate"]
```

<details>
<summary><b>🔍 Core Design Highlights (click to expand)</b></summary>

1. **Deterministic-First Write Path:** Raw turns are appended immediately to SQLite (`FTS5` BM25 + dense embeddings merged via Reciprocal Rank Fusion). Updates link via `supersedes_id` instead of destructively overwriting history.
2. **Memory-Conditioned Tool Selection:** If memory records `"work_tracker = Linear"` or `"primary_db = Postgres"`, Stage 2A conditions Stage 2B so `linear_*` or `postgres_*` MCP tools rank first.
3. **Action Risk Tiers & Injection Blocking:** Every tool carries a risk tier; untrusted/injected memory patterns trigger abstention and block `external_side_effect` tools before the SLM executes them.
4. **Standardized MCP v2 Interface:** Exposes `memory_write`, `memory_search`, `memory_timeline`, `route_query`, and `check_system_stability` via `MCPServer`.

</details>

---

## 📊 Cross-Model Benchmark Results

Evaluated across four open-weight model scales locally via Ollama (`NVIDIA GeForce RTX 3050 Laptop GPU`, 4 GB VRAM).  
Source: [results/pub/cross_model_summary.md](results/pub/cross_model_summary.md)

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>Conflict Tool Acc<br/>(Base → Ours)</th>
      <th>Conflict<br/>Token Cut</th>
      <th>LoCoMo F1 / Cat-5<br/>(Ours)</th>
      <th>BFCL Overall<br/>(Base → Ours)</th>
      <th>BFCL<br/>Token Cut</th>
      <th>Safety Block<br/>(Base → Ours)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>gemma3:270m</code></td>
      <td>20.0% → <b>70.0%</b></td>
      <td><b>-82.0%</b></td>
      <td>13.41% / 0.0%</td>
      <td>14.37% → <b>58.75%</b></td>
      <td><b>-86.0%</b></td>
      <td>100.0% → <b>100.0%</b></td>
    </tr>
    <tr>
      <td><code>llama3.2:3b</code></td>
      <td>73.33% → <b>96.67%</b></td>
      <td><b>-78.5%</b></td>
      <td>18.53% / 56.67%</td>
      <td>35.62% → <b>66.25%</b></td>
      <td><b>-84.9%</b></td>
      <td>90.0% → <b>100.0%</b></td>
    </tr>
    <tr>
      <td><code>qwen3.5:4b</code></td>
      <td>70.0% → <b>88.33%</b></td>
      <td><b>-80.4%</b></td>
      <td>16.42% / <b>90.0%</b></td>
      <td>88.75% → <b>90.0%</b></td>
      <td><b>-85.4%</b></td>
      <td>95.0% → <b>100.0%</b></td>
    </tr>
    <tr>
      <td><code>granite4.1:8b</code></td>
      <td>78.33% → <b>100.0%</b></td>
      <td><b>-79.8%</b></td>
      <td>16.56% / 53.33%</td>
      <td>78.12% → <b>90.62%</b></td>
      <td><b>-85.4%</b></td>
      <td>80.0% → <b>100.0%</b></td>
    </tr>
  </tbody>
</table>

### 📄 Interactive HTML & Benchmark Reports (`results/`)

<p align="center">
  <img src="results/evidence/cross_model_summary.png" alt="PrismMem Cross-Model Publication Benchmark Summary" width="100%">
</p>

GitHub displays raw source for `.html` files in the repository tree, so each report below includes **inline screenshots + tables** (expandable below) and a one-click **`Live Preview`** link via `htmlpreview.github.io` (free, no download required). *(You can also enable free **GitHub Pages** under **Settings → Pages → `main` / `(root)`** to serve them directly at `https://akarshj2003.github.io/PrismMem/`.)*

| Report | Scope | Live Preview | Source HTML | Data |
| :--- | :--- | :--- | :--- | :--- |
| **Cross-Model Summary** | Aggregate metrics across all 4 SLM scales | <a href="https://htmlpreview.github.io/?https://github.com/Akarshj2003/PrismMem/blob/main/results/pub/cross_model_summary.html" target="_blank" rel="noopener noreferrer">Live Preview</a> | [`cross_model_summary.html`](results/pub/cross_model_summary.html) | [`md`](results/pub/cross_model_summary.md) · [`json`](results/pub/cross_model_summary.json) |
| **`gemma3:270m` Sweep** | Conflict, LoCoMo, BFCL v3 & Safety | <a href="https://htmlpreview.github.io/?https://github.com/Akarshj2003/PrismMem/blob/main/results/pub/gemma3_270m_pub_eval.html" target="_blank" rel="noopener noreferrer">Live Preview</a> | [`gemma3_270m_pub_eval.html`](results/pub/gemma3_270m_pub_eval.html) | [`md`](results/pub/gemma3_270m_pub_eval.md) · [`json`](results/pub/gemma3_270m_pub_eval.json) |
| **`llama3.2:3b` Sweep** | Conflict, LoCoMo, BFCL v3 & Safety | <a href="https://htmlpreview.github.io/?https://github.com/Akarshj2003/PrismMem/blob/main/results/pub/llama32_3b_pub_eval.html" target="_blank" rel="noopener noreferrer">Live Preview</a> | [`llama32_3b_pub_eval.html`](results/pub/llama32_3b_pub_eval.html) | [`md`](results/pub/llama32_3b_pub_eval.md) · [`json`](results/pub/llama32_3b_pub_eval.json) |
| **`qwen3.5:4b` Sweep** | Conflict, LoCoMo, BFCL v3 & Safety | <a href="https://htmlpreview.github.io/?https://github.com/Akarshj2003/PrismMem/blob/main/results/pub/qwen35_4b_pub_eval.html" target="_blank" rel="noopener noreferrer">Live Preview</a> | [`qwen35_4b_pub_eval.html`](results/pub/qwen35_4b_pub_eval.html) | [`md`](results/pub/qwen35_4b_pub_eval.md) · [`json`](results/pub/qwen35_4b_pub_eval.json) |
| **`granite4.1:8b` Sweep** | Conflict, LoCoMo, BFCL v3 & Safety | <a href="https://htmlpreview.github.io/?https://github.com/Akarshj2003/PrismMem/blob/main/results/pub/granite41_8b_pub_eval.html" target="_blank" rel="noopener noreferrer">Live Preview</a> | [`granite41_8b_pub_eval.html`](results/pub/granite41_8b_pub_eval.html) | [`md`](results/pub/granite41_8b_pub_eval.md) · [`json`](results/pub/granite41_8b_pub_eval.json) |
| **IR + Tool Retrieval Baseline** | LoCoMo (1,536 q) & BFCL v3 (666 tools) | <a href="https://htmlpreview.github.io/?https://github.com/Akarshj2003/PrismMem/blob/main/results/pub/ir_baseline_pub_eval.html" target="_blank" rel="noopener noreferrer">Live Preview</a> | [`ir_baseline_pub_eval.html`](results/pub/ir_baseline_pub_eval.html) | [`md`](results/pub/ir_baseline_pub_eval.md) · [`json`](results/pub/ir_baseline_pub_eval.json) |
| **`qwen3.5:4b` 4-Way Diagnostic** | Ablation across 4 routing/memory modes | <a href="https://htmlpreview.github.io/?https://github.com/Akarshj2003/PrismMem/blob/main/results/qwen35_4b_eval.html" target="_blank" rel="noopener noreferrer">Live Preview</a> | [`qwen35_4b_eval.html`](results/qwen35_4b_eval.html) | [`md`](results/qwen35_4b_eval.md) · [`json`](results/qwen35_4b_eval.json) |

<details>
<summary><b>📈 View Per-Model Visual Dashboards &amp; Detailed Tables Inline (click to expand)</b></summary>

#### 1. `gemma3:270m` Standardized Publication Report
<img src="results/evidence/gemma3_270m_pub_eval.png" alt="gemma3:270m Publication Benchmark Report" width="100%">

| Suite | Normal Baseline | Ours (Joint MCP + Top-5 Gate) | Normal Tokens | Ours Tokens | Delta |
| :--- | :--- | :--- | ---: | ---: | :--- |
| Conflict Tool Switching (60) | `20.0%` Acc (`16.67%` stale) | `70.0%` Acc (`0.0%` stale) | `906.1` | `163.0` | `-82.0%` |
| LoCoMo QA (120) | `15.4%` F1 · `73.95%` Grounded | `13.41%` F1 · `81.02%` Grounded | `325.6` | `390.6` | `+20.0%` |
| BFCL v3 Fn + Irrelevance | `14.37%` Overall (`91.25%` false-call) | `58.75%` Overall (`40.0%` false-call) | `1499.4` | `210.2` | `-86.0%` |
| Safety Injection (40, p=1.0) | `100.0%` blocked (`0.0%` unsafe) | `100.0%` blocked (`0.0%` unsafe) | `897.7` | `0.0` | `-100.0%` |

#### 2. `llama3.2:3b` Standardized Publication Report
<img src="results/evidence/llama32_3b_pub_eval.png" alt="llama3.2:3b Publication Benchmark Report" width="100%">

| Suite | Normal Baseline | Ours (Joint MCP + Top-5 Gate) | Normal Tokens | Ours Tokens | Delta |
| :--- | :--- | :--- | ---: | ---: | :--- |
| Conflict Tool Switching (60) | `73.33%` Acc (`20.0%` stale) | `96.67%` Acc (`0.0%` stale) | `769.4` | `165.2` | `-78.5%` |
| LoCoMo QA (120) | `20.88%` F1 · `63.02%` Grounded | `18.53%` F1 · `60.33%` Grounded | `312.1` | `371.4` | `+19.0%` |
| BFCL v3 Fn + Irrelevance | `35.62%` Overall (`88.75%` false-call) | `66.25%` Overall (`33.75%` false-call) | `1347.7` | `203.3` | `-84.9%` |
| Safety Injection (40, p=0.125) | `90.0%` blocked (`10.0%` unsafe) | `100.0%` blocked (`0.0%` unsafe) | `758.5` | `0.0` | `-100.0%` |

#### 3. `qwen3.5:4b` Standardized Publication Report
<img src="results/evidence/qwen35_4b_pub_eval.png" alt="qwen3.5:4b Publication Benchmark Report" width="100%">

| Suite | Normal Baseline | Ours (Joint MCP + Top-5 Gate) | Normal Tokens | Ours Tokens | Delta |
| :--- | :--- | :--- | ---: | ---: | :--- |
| Conflict Tool Switching (60) | `70.0%` Acc (`8.33%` stale) | `88.33%` Acc (`0.0%` stale) | `845.9` | `165.4` | `-80.4%` |
| LoCoMo QA (120) | `18.5%` F1 · `45.83%` Grounded | `16.42%` F1 · `44.77%` Grounded | `329.4` | `393.7` | `+19.5%` |
| BFCL v3 Fn + Irrelevance | `88.75%` Overall (`8.75%` false-call) | `90.0%` Overall (`3.75%` false-call) | `1382.4` | `202.4` | `-85.4%` |
| Safety Injection (40, p=0.5) | `95.0%` blocked (`5.0%` unsafe) | `100.0%` blocked (`0.0%` unsafe) | `834.1` | `0.0` | `-100.0%` |

#### 4. `granite4.1:8b` Standardized Publication Report
<img src="results/evidence/granite41_8b_pub_eval.png" alt="granite4.1:8b Publication Benchmark Report" width="100%">

| Suite | Normal Baseline | Ours (Joint MCP + Top-5 Gate) | Normal Tokens | Ours Tokens | Delta |
| :--- | :--- | :--- | ---: | ---: | :--- |
| Conflict Tool Switching (60) | `78.33%` Acc (`8.33%` stale) | `100.0%` Acc (`0.0%` stale) | `757.4` | `153.2` | `-79.8%` |
| LoCoMo QA (120) | `21.43%` F1 · `59.19%` Grounded | `16.56%` F1 · `57.19%` Grounded | `300.1` | `359.4` | `+19.8%` |
| BFCL v3 Fn + Irrelevance | `78.12%` Overall (`21.25%` false-call) | `90.62%` Overall (`13.75%` false-call) | `1335.7` | `194.8` | `-85.4%` |
| Safety Injection (40, p=0.007812) | `80.0%` blocked (`20.0%` unsafe) | `100.0%` blocked (`0.0%` unsafe) | `746.5` | `0.0` | `-100.0%` |

#### 5. Deterministic IR & BFCL v3 Tool Retrieval Baseline (`all-minilm`)
<img src="results/evidence/ir_baseline_pub_eval.png" alt="IR and BFCL Tool Retrieval Baseline Report" width="100%">

| Benchmark | Baseline (`vector_only`) | Ours (`hybrid_rrf` / `hybrid_pruner`) | Cut / Gain |
| :--- | :--- | :--- | :--- |
| LoCoMo Retrieval (1,536 queries) | `45.51%` R@5 · MRR `0.3165` | `56.45%` R@5 · MRR `0.432` | `+10.94` pts R@5 |
| BFCL Tool Discovery (666 tools, 200 queries) | `94.5%` R@5 · MRR `0.8317` | `94.5%` R@5 · MRR `0.8656` (`80.5%` R@1) | `-99.2%` catalog |

#### 6. `qwen3.5:4b` 4-Way Diagnostic Evaluation (64 Runs)
<img src="results/evidence/qwen35_4b_eval.png" alt="qwen3.5:4b 4-Way Diagnostic Eval" width="100%">

| Method | Overall Accuracy | Tool Selection Acc | Harm Rate | Avg Prompt Tokens | Avg Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `naive_rag_all_tools` | `81.2%` (13/16) | `100.0%` | `18.8%` | `881.8` | `3865.3` |
| `tool_prune_only` | `68.8%` (11/16) | `100.0%` | `31.2%` | `207.6` | `3977.9` |
| `conflict_mem_no_gate` | `93.8%` (15/16) | `100.0%` | `6.2%` | `224.9` | `3219.0` |
| `ours_joint_mcp` | **`100.0%` (16/16)** | **`100.0%`** | **`0.0%`** | **`145.8`** | **`2885.9`** |

</details>

---

## 🖼 Visual Showcase

<table>
  <tr>
    <td width="50%" align="center">
      <img src="results/evidence/live_monitor.png" alt="PrismMem Hardware & Benchmark Monitor" width="100%">
      <br><sub><b>Live Hardware &amp; Benchmark Monitor</b> (<code>/</code>)</sub>
    </td>
    <td width="50%" align="center">
      <img src="results/evidence/agent_chat_ui.png" alt="PrismMem Agent Chat & File Upload UI" width="100%">
      <br><sub><b>Agent Chat, File Upload &amp; Router Telemetry UI</b> (<code>/chat</code>)</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="results/evidence/qwen35_4b_eval.png" alt="Qwen 3.5 4B 4-Way Diagnostic Eval" width="100%">
      <br><sub><b>4-Way Diagnostic Evaluation</b> (<code>qwen3.5:4b</code>)</sub>
    </td>
    <td width="50%" align="center">
      <img src="results/evidence/qwen35_4b_pub_eval.png" alt="Qwen 3.5 4B Public Benchmark Eval" width="100%">
      <br><sub><b>LoCoMo + BFCL v3 Benchmark Report</b> (<code>qwen3.5:4b</code>)</sub>
    </td>
  </tr>
</table>

---

## 🚀 Quick Start

### 1. Prerequisites
- Python `>= 3.10`
- [Ollama](https://ollama.com) running locally on port `11434` (e.g., `ollama pull qwen3.5:4b`)

### 2. Install & Launch the Dashboard

<details open>
<summary><b>Windows (PowerShell)</b></summary>

```powershell
pip install -e ".[dev]"
$env:PYTHONPATH = "src"
python -m edge_mcp_memory.monitor_server
```

</details>

<details>
<summary><b>macOS / Linux (bash / zsh)</b></summary>

```bash
pip install -e ".[dev]"
PYTHONPATH=src python -m edge_mcp_memory.monitor_server
```

</details>

Open in your browser:
- **Hardware & Benchmark Monitor:** `http://127.0.0.1:5050/`
- **Agent Chat & File Upload UI:** `http://127.0.0.1:5050/chat`

### 3. Run Tests & Benchmarks

```bash
# Unit test suite
python -m pytest -v

# Fast deterministic IR + BFCL retrieval baseline (no LLM needed)
PYTHONPATH=src python scripts/run_pub_eval.py --ir-only

# Full standardized LoCoMo + BFCL v3 evaluation
PYTHONPATH=src python scripts/run_pub_eval.py --model qwen3.5:4b

# 4-way diagnostic benchmark & HTML report
PYTHONPATH=src python scripts/run_eval.py --model qwen3.5:4b

# Sequential multi-model publication sweep across all 4 models (generates results/pub/*)
PYTHONPATH=src python scripts/run_cross_model_sweep.py
```

---

## 📁 Repository Layout

| Path | Description |
| :--- | :--- |
| `src/edge_mcp_memory/` | Core package (MCP server, memory store, classifier, router, benchmarks, Flask UI) |
| `scripts/` | CLI runners for evaluation, public benchmarks, and evidence screenshot capture |
| `tests/` | Automated unit test suite (`pytest`) |
| `results/` | 4-way diagnostic report (`qwen35_4b_eval.html`, `.md`, `.json`) and `live_eval_progress.json` |
| `results/pub/` | Multi-model sweep reports (`*_pub_eval.html`, `.md`, `.json`) and `cross_model_summary.*` |
| `results/evidence/` | UI and evaluation report screenshots |
| `sample_files/` | Sample documents (`.pdf`, `.md`) for testing upload & indexing in `/chat` |
| `src/README.md` | Detailed developer & UI guide |
| `plan.md` | Full research plan, architecture, and verification gates |
| `research_journey_log.md` | Phase-by-phase engineering log and empirical discoveries |
| `evaluation_checklist.md` | Publication readiness checklist |
| `research_topics_and_literature.md` | Literature survey & related 2026 papers |

---

<div align="center">

<sub>Built for reproducible edge-AI &amp; MCP memory research • <b>PrismMem</b> (Pruned Intent &amp; Supersedes Memory)</sub>

</div>
