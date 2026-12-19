# Edge MCP Memory & Router — Developer & User Guide (`src/`)

**Repository Root (current working directory):** `.`  
**Source Package:** `./src/edge_mcp_memory`  
**Local Web UIs (once started):**
- **Hardware & Benchmark Monitor:** `http://127.0.0.1:5050/`
- **Agent Chat & File Upload UI:** `http://127.0.0.1:5050/chat`

---

## 1. Repository Layout

| Relative Path | What It Does |
| :--- | :--- |
| `src/edge_mcp_memory/monitor_server.py` | Flask backend serving `/` (telemetry + live benchmark SSE) and `/chat` (streaming chat, model load/unload, file upload) |
| `src/edge_mcp_memory/templates/monitor.html` | Real-time Chart.js hardware monitor + live benchmark scoreboard |
| `src/edge_mcp_memory/templates/chat.html` | Interactive chat UI with Markdown rendering, live token streaming, `Load Model`, and `Clear Memory & Unload` |
| `src/edge_mcp_memory/memory_store.py` | Append-only SQLite FTS5 + vector RRF store with bi-temporal `supersedes_id` conflict tracking |
| `src/edge_mcp_memory/classifier.py` | CPU-only TF-IDF + Softmax intent classifier (`<1 ms`) |
| `src/edge_mcp_memory/router.py` | Two-stage router, memory-conditioned MCP tool pruner, abstention gate, and side-effect guard |
| `src/edge_mcp_memory/doc_ingest.py` | Parses `.pdf`, `.md`, `.txt`, `.json`, `.csv` uploads into overlapping memory chunks |
| `src/edge_mcp_memory/mcp_server.py` | `MCPServer` (`mcp` v2) exposing `memory_write`, `memory_search`, `memory_timeline`, `route_query`, `check_system_stability` |
| `src/edge_mcp_memory/system_metrics.py` | CPU, RAM, `nvidia-smi` GPU/VRAM/process collector, Windows per-PID VRAM mapper, and crash-risk analyzer |
| `src/edge_mcp_memory/benchmark.py` | 4-way diagnostic benchmark + HTML report generator |
| `src/edge_mcp_memory/pub_benchmarks.py` | Standardized **LoCoMo** IR/QA (`Recall@K`, `MRR@10`, `NDCG@5`, `Token F1`) and **BFCL v3** (`multiple` + `irrelevance`) evaluator |

---

## 2. How to Start the Dashboard & Chat UI

From the **repository root** (your current directory after cloning), run the Flask server as a Python module (do **not** execute `monitor_server.py` directly as a file because it uses package-relative imports):

**Windows (PowerShell):**
```powershell
$env:PYTHONPATH = "src"
python -m edge_mcp_memory.monitor_server
```

**macOS / Linux (`bash` / `zsh`):**
```bash
PYTHONPATH=src python -m edge_mcp_memory.monitor_server
```

*(Alternatively, install the package in editable mode once via `pip install -e .` from the current directory, then run `python -m edge_mcp_memory.monitor_server`.)*

Then open your browser and visit:
- **Hardware Monitor:** `http://127.0.0.1:5050/`
- **Chat & Upload UI:** `http://127.0.0.1:5050/chat`

*(Ensure [Ollama](https://ollama.com) is running locally on port `11434` with your chosen open-weight model pulled, e.g., `ollama pull qwen3.5:4b`.)*

---

## 3. How to Use the Chat & Upload UI (`/chat`)

1. **Pre-load your model:** Pick a model (`qwen3.5:4b` fits comfortably on 4 GB VRAM) and click **Load Model**. Wait for the green `Loaded:` badge so your first message streams without cold-load delay.
2. **Upload a file:** Choose a `.pdf`, `.md`, `.txt`, `.json`, or `.csv` file (sample files are included under `sample_files/`, e.g., `sample_files/GuardMem_2612.12439v1.pdf` and `sample_files/sample_edge_notes.md`) and click **Upload & Index**.
3. **Chat & inspect routing telemetry:** Send a prompt or click one of the quick-test chips. Tokens stream live in Markdown, followed by exact timing stats (`Total Time`, `TTFT`, `Tokens/sec`, `ms/token`, `Prompt Tokens`) and the **Last Turn Router Telemetry** panel (Intent, Confidence, Memory Hits, and Pruned MCP Tools).
4. **Reset cleanly:** Click **Clear Memory & Unload** to wipe local chat memories in SQLite and unload the active model from Ollama VRAM.

---

## 4. Running Tests & Benchmarks (From Repository Root)

**Windows (PowerShell):**
```powershell
# 1. Run full unit test suite (13 tests)
python -m pytest -v

# 2. Run fast deterministic IR + Global BFCL retrieval baseline (no LLM needed)
$env:PYTHONPATH = "src"; python scripts/run_pub_eval.py --ir-only

# 3. Run full standardized LoCoMo + BFCL v3 evaluation on a local Ollama model
$env:PYTHONPATH = "src"; python scripts/run_pub_eval.py --model qwen3.5:4b

# 4. Run the 4-way diagnostic benchmark & generate HTML showcase
$env:PYTHONPATH = "src"; python scripts/run_eval.py --model qwen3.5:4b

# 5. Capture PNG evidence screenshots into results/evidence/
python scripts/capture_evidence.py
```

**macOS / Linux (`bash` / `zsh`):**
```bash
python -m pytest -v
PYTHONPATH=src python scripts/run_pub_eval.py --ir-only
PYTHONPATH=src python scripts/run_pub_eval.py --model qwen3.5:4b
PYTHONPATH=src python scripts/run_eval.py --model qwen3.5:4b
```

---

## 5. Companion Planning & Research Docs
- [plan.md](../plan.md) — Architecture, testing protocol, and Go/No-Go publication thresholds
- [evaluation_checklist.md](../evaluation_checklist.md) — Verification checklist of implemented vs. remaining publication metrics
- [research_journey_log.md](../research_journey_log.md) — Phase-by-phase log of challenges, fixes, and empirical findings
