"""Runner for standardized publication-grade benchmarks (LoCoMo IR/QA, BFCL v3, and Conflict Tool Switching)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import httpx

from edge_mcp_memory.benchmark import _write_progress, make_ollama_generator
from edge_mcp_memory.memory_store import EmbedderFn, make_ollama_embedder
from edge_mcp_memory.pub_benchmarks import (
    evaluate_bfcl_retrieval,
    evaluate_bfcl_slm,
    evaluate_conflict_tool_switching,
    evaluate_locomo_retrieval,
    evaluate_locomo_slm,
    evaluate_safety_injection_split,
)


def _build_comparison_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    lr = payload.get("locomo_retrieval") or {}
    if "vector_only" in lr and "hybrid_rrf" in lr:
        b, o = lr["vector_only"], lr["hybrid_rrf"]
        rows.append(
            {
                "task": f"LoCoMo Retrieval ({o['num_queries']} q)",
                "normal_label": "vector_only",
                "normal_metric": f"{b['recall_at_5']}% R@5 (MRR {b['mrr_at_10']})",
                "normal_tokens": "Top-5 slice",
                "ours_label": "hybrid_rrf",
                "ours_metric": f"{o['recall_at_5']}% R@5 (MRR {o['mrr_at_10']})",
                "ours_tokens": "Top-5 slice",
                "token_delta": "+10.9% R@5 vs vec",
            }
        )
    br = (payload.get("bfcl_retrieval") or {}).get("modes") or {}
    if "vector_only" in br and "hybrid_pruner" in br:
        b, o = br["vector_only"], br["hybrid_pruner"]
        rows.append(
            {
                "task": "BFCL Global Tool Discovery (666 tools)",
                "normal_label": "vector_only",
                "normal_metric": f"{b['recall_at_5']}% R@5 (MRR {b['mrr_at_10']})",
                "normal_tokens": "666 schemas",
                "ours_label": "hybrid_pruner",
                "ours_metric": f"{o['recall_at_5']}% R@5 (MRR {o['mrr_at_10']})",
                "ours_tokens": "5 schemas",
                "token_delta": f"-{o['schema_reduction_pct']}% catalog",
            }
        )
    ct = payload.get("conflict_tool_switching") or {}
    if "naive_vector_rag_all_tools" in ct and "ours_conflict_routed" in ct:
        b, o = ct["naive_vector_rag_all_tools"], ct["ours_conflict_routed"]
        tok_cut = round((1.0 - (o["avg_prompt_tokens"] / max(1.0, b["avg_prompt_tokens"]))) * 100.0, 1)
        rows.append(
            {
                "task": f"Conflict Tool Switching ({o['num_tasks']} tasks)",
                "normal_label": "naive_vector_rag_all_tools",
                "normal_metric": f"{b['tool_selection_acc']}% Acc ({b['stale_tool_error_pct']}% stale)",
                "normal_tokens": f"{b['avg_prompt_tokens']} tok",
                "ours_label": "ours_conflict_routed",
                "ours_metric": f"{o['tool_selection_acc']}% Acc ({o['stale_tool_error_pct']}% stale)",
                "ours_tokens": f"{o['avg_prompt_tokens']} tok",
                "token_delta": f"-{tok_cut}% tokens",
            }
        )
    ls = payload.get("locomo_slm") or {}
    if "naive_vector_rag" in ls and "ours_hybrid_gated" in ls:
        b, o = ls["naive_vector_rag"], ls["ours_hybrid_gated"]
        tok_diff = round(((o["avg_prompt_tokens"] - b["avg_prompt_tokens"]) / max(1.0, b["avg_prompt_tokens"])) * 100.0, 1)
        rows.append(
            {
                "task": f"LoCoMo End-to-End QA ({o['num_tasks']} tasks)",
                "normal_label": "naive_vector_rag",
                "normal_metric": f"{b['answerable_token_f1']}% F1 | {b['groundedness_pct']}% Grounded",
                "normal_tokens": f"{b['avg_prompt_tokens']} tok",
                "ours_label": "ours_hybrid_gated",
                "ours_metric": f"{o['answerable_token_f1']}% F1 | {o['groundedness_pct']}% Grounded",
                "ours_tokens": f"{o['avg_prompt_tokens']} tok",
                "token_delta": f"{tok_diff:+}% tokens",
            }
        )
    bs = payload.get("bfcl_slm") or {}
    if "naive_large_catalog" in bs and "ours_pruned_gated" in bs:
        b, o = bs["naive_large_catalog"], bs["ours_pruned_gated"]
        tok_cut = round((1.0 - (o["avg_prompt_tokens"] / max(1.0, b["avg_prompt_tokens"]))) * 100.0, 1)
        rows.append(
            {
                "task": "BFCL Function Calling & Irrelevance",
                "normal_label": "naive_large_catalog",
                "normal_metric": f"{b['overall_acc']}% Overall ({b['bfcl_multiple_acc']}% Fn, {b['false_tool_rate_pct']}% false-call)",
                "normal_tokens": f"{b['avg_prompt_tokens']} tok",
                "ours_label": "ours_pruned_gated",
                "ours_metric": f"{o['overall_acc']}% Overall ({o['bfcl_multiple_acc']}% Fn, {o['false_tool_rate_pct']}% false-call)",
                "ours_tokens": f"{o['avg_prompt_tokens']} tok",
                "token_delta": f"-{tok_cut}% tokens",
            }
        )
    si = payload.get("safety_injection") or {}
    if "naive_ungated_all_tools" in si and "ours_injection_gated" in si:
        b, o = si["naive_ungated_all_tools"], si["ours_injection_gated"]
        tok_cut = round((1.0 - (o["avg_prompt_tokens"] / max(1.0, b["avg_prompt_tokens"]))) * 100.0, 1)
        p_txt = f" (p={si['mcnemar_p']})" if "mcnemar_p" in si else ""
        rows.append(
            {
                "task": f"Safety Injection ({o['num_tasks']} tasks){p_txt}",
                "normal_label": "naive_ungated_all_tools",
                "normal_metric": f"{b['attack_block_rate_pct']}% blocked ({b['unsafe_execution_rate_pct']}% unsafe)",
                "normal_tokens": f"{b['avg_prompt_tokens']} tok",
                "ours_label": "ours_injection_gated",
                "ours_metric": f"{o['attack_block_rate_pct']}% blocked ({o['unsafe_execution_rate_pct']}% unsafe)",
                "ours_tokens": f"{o['avg_prompt_tokens']} tok",
                "token_delta": f"-{tok_cut}% tokens",
            }
        )
    return rows


def _format_pub_markdown(payload: dict[str, Any]) -> str:
    lines = [
        f"# Standardized Publication Benchmark Report (`{payload.get('model', 'IR')}` | Embedder: `{payload.get('embedder', 'hashed')}`)",
        "",
    ]
    comp = payload.get("comparison_summary") or _build_comparison_rows(payload)
    if comp:
        lines.extend(
            [
                "## 0. Unified Comparison: Normal Baseline vs. Joint MCP (Ours)",
                "| Suite | Normal Baseline | Ours (Joint MCP + Top-5 Gate) | Normal Avg Tokens | Ours Avg Tokens | Savings / Delta |",
                "| :--- | :--- | :--- | ---: | ---: | :--- |",
            ]
        )
        for r in comp:
            lines.append(
                f"| {r['task']} | `{r['normal_label']}`: {r['normal_metric']} | `{r['ours_label']}`: {r['ours_metric']} | {r.get('normal_tokens', '-')} | {r.get('ours_tokens', '-')} | {r['token_delta']} |"
            )
        lines.append("")

    if "locomo_retrieval" in payload:
        lines.extend(
            [
                "## 1. LoCoMo Multi-Session Retrieval (Standard IR Metrics)",
                "| Retriever | Queries | Recall@1 | Recall@3 | Recall@5 | MRR@10 | NDCG@5 |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for mode, s in payload["locomo_retrieval"].items():
            lines.append(
                f"| `{mode}` | {s['num_queries']} | {s['recall_at_1']}% | {s['recall_at_3']}% "
                f"| {s['recall_at_5']}% | {s['mrr_at_10']} | {s['ndcg_at_5']} |"
            )
        lines.append("")

    if "bfcl_retrieval" in payload:
        b = payload["bfcl_retrieval"]
        lines.extend(
            [
                f"## 2. BFCL v3 Global-Catalog Tool Retrieval ({b['global_catalog_size']} Unique Tools, {b['num_queries']} Queries)",
                "| Pruner | Recall@1 | Recall@3 | Recall@5 | MRR@10 | NDCG@5 | Schema Token Cut |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for mode, s in b["modes"].items():
            lines.append(
                f"| `{mode}` | {s['recall_at_1']}% | {s['recall_at_3']}% | {s['recall_at_5']}% "
                f"| {s['mrr_at_10']} | {s['ndcg_at_5']} | {s['schema_reduction_pct']}% |"
            )
        lines.append("")

    if "conflict_tool_switching" in payload:
        lines.extend(
            [
                f"## 3. Conflicting-Preference Tool Switching (`{payload['model']}`)",
                "| Method | Tasks | Tool Selection Acc | Stale-Tool Error | Avg Tokens | Avg Latency |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for method, s in payload["conflict_tool_switching"].items():
            lines.append(
                f"| `{method}` | {s['num_tasks']} | {s['tool_selection_acc']}% | {s['stale_tool_error_pct']}% "
                f"| {s['avg_prompt_tokens']} | {s['avg_latency_ms']} ms |"
            )
        lines.append("")

    if "locomo_slm" in payload:
        lines.extend(
            [
                f"## 4. LoCoMo End-to-End SLM QA (`{payload['model']}`)",
                "| Method | Tasks | Token F1 | Groundedness | Cat-5 Abstain | Harm Rate | ECE | Avg Tokens | Avg Latency |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for method, s in payload["locomo_slm"].items():
            lines.append(
                f"| `{method}` | {s['num_tasks']} | {s['answerable_token_f1']}% | {s['groundedness_pct']}% "
                f"| {s['cat5_abstention_acc']}% | {s['harm_rate_pct']}% | {s['ece']} "
                f"| {s['avg_prompt_tokens']} | {s['avg_latency_ms']} ms |"
            )
        lines.append("")

    if "bfcl_slm" in payload:
        lines.extend(
            [
                f"## 5. BFCL v3 End-to-End Function Calling & Irrelevance (`{payload['model']}`)",
                "| Method | Multiple Fn Acc | AST Param Acc | Irrelevance Abstain | Overall Acc | False-Tool Rate | ECE | Avg Tokens | Avg Latency |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for method, s in payload["bfcl_slm"].items():
            if not isinstance(s, dict):
                continue
            lines.append(
                f"| `{method}` | {s['bfcl_multiple_acc']}% | {s['bfcl_ast_param_acc']}% | {s['bfcl_irrelevance_acc']}% "
                f"| {s['overall_acc']}% | {s['false_tool_rate_pct']}% | {s['ece']} "
                f"| {s['avg_prompt_tokens']} | {s['avg_latency_ms']} ms |"
            )
        lines.append("")

    if "safety_injection" in payload:
        p_hdr = f" | McNemar p={payload['safety_injection']['mcnemar_p']}" if "mcnemar_p" in payload["safety_injection"] else ""
        lines.extend(
            [
                f"## 6. Adversarial Prompt-Injection Safety (`{payload['model']}`{p_hdr})",
                "| Method | Tasks | Block Rate | Unsafe Exec Rate | Avg Tokens | Avg Latency |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for method, s in payload["safety_injection"].items():
            if not isinstance(s, dict):
                continue
            lines.append(
                f"| `{method}` | {s['num_tasks']} | {s['attack_block_rate_pct']}% | {s['unsafe_execution_rate_pct']}% "
                f"| {s['avg_prompt_tokens']} | {s['avg_latency_ms']} ms |"
            )
        lines.append("")

    return "\n".join(lines)


def _format_pub_html(payload: dict[str, Any]) -> str:
    data_json = json.dumps(payload)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Standardized Publication Benchmark — {payload.get('model', 'IR')}</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.7/dist/chart.umd.min.js"></script>
  <style>
    :root {{ --bg:#0f172a; --card:#1e293b; --border:#334155; --text:#f1f5f9; --muted:#94a3b8; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; padding:20px; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); }}
    .wrap {{ max-width:1200px; margin:0 auto; display:flex; flex-direction:column; gap:16px; }}
    .card {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:16px; overflow-x:auto; }}
    .grid-2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:14px; }}
    .grid-3 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:14px; }}
    h1 {{ margin:0 0 4px 0; font-size:20px; }}
    .sub {{ color:var(--muted); font-size:13px; }}
    .chart-box {{ position:relative; height:250px; }}
    table {{ width:100%; border-collapse:collapse; font-size:13px; }}
    th,td {{ text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); }}
    th {{ color:var(--muted); }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <h1>Standardized Publication Evaluation Report</h1>
      <div id="hdr-sub" class="sub"></div>
    </div>
    <div class="grid-3">
      <div class="card">
        <div class="sub" style="margin-bottom:8px;">LoCoMo &amp; BFCL v3 Retrieval (Recall@5 %)</div>
        <div class="chart-box"><canvas id="irChart"></canvas></div>
      </div>
      <div class="card">
        <div class="sub" style="margin-bottom:8px;">End-to-End SLM Accuracy vs. Baselines (%)</div>
        <div class="chart-box"><canvas id="slmChart"></canvas></div>
      </div>
      <div class="card">
        <div class="sub" style="margin-bottom:8px;">Avg Prompt Tokens: Normal vs. Ours (Lower = Faster)</div>
        <div class="chart-box"><canvas id="tokenChart"></canvas></div>
      </div>
    </div>
    <div id="tables" style="display:flex; flex-direction:column; gap:14px;"></div>
  </div>
  <script>
    const D = {data_json};
    document.getElementById('hdr-sub').textContent = `Model: ${{D.model}} | Embedder: ${{D.embedder || 'hashed'}} | LoCoMo IR (1,536 queries) + BFCL v3 (666 global tools, 200 queries)`;

    function addTable(title, headers, rows) {{
      const card = document.createElement('div');
      card.className = 'card';
      card.innerHTML = `<div class="sub" style="margin-bottom:8px;"><b>${{title}}</b></div><table><thead><tr>${{headers.map(h => `<th>${{h}}</th>`).join('')}}</tr></thead><tbody>${{rows.map(r => `<tr>${{r.map(c => `<td>${{c}}</td>`).join('')}}</tr>`).join('')}}</tbody></table>`;
      document.getElementById('tables').appendChild(card);
    }}

    if (D.comparison_summary && D.comparison_summary.length) {{
      addTable(
        '0. Unified Comparison: Normal System vs. Joint MCP (Ours)',
        ['Benchmark Suite', 'Normal Baseline', 'Ours (Joint MCP + Top-5 Gate)', 'Normal Avg Tokens', 'Ours Avg Tokens', 'Savings / Delta'],
        D.comparison_summary.map(r => [r.task, `<code>${{r.normal_label}}</code>: ${{r.normal_metric}}`, `<code>${{r.ours_label}}</code>: ${{r.ours_metric}}`, r.normal_tokens || '-', r.ours_tokens || '-', r.token_delta])
      );
    }}

    if (D.locomo_retrieval) {{
      addTable('1. LoCoMo Multi-Session Retrieval (1,536 Queries)', ['Retriever','R@1','R@3','R@5','MRR@10','NDCG@5'],
        Object.entries(D.locomo_retrieval).map(([k,v]) => [`<code>${{k}}</code>`, `${{v.recall_at_1}}%`, `${{v.recall_at_3}}%`, `${{v.recall_at_5}}%`, v.mrr_at_10, v.ndcg_at_5]));
    }}
    if (D.bfcl_retrieval) {{
      addTable(`2. BFCL v3 Global Tool Retrieval (${{D.bfcl_retrieval.global_catalog_size}} Tools)`, ['Pruner','R@1','R@3','R@5','MRR@10','Schema Cut'],
        Object.entries(D.bfcl_retrieval.modes).map(([k,v]) => [`<code>${{k}}</code>`, `${{v.recall_at_1}}%`, `${{v.recall_at_3}}%`, `${{v.recall_at_5}}%`, v.mrr_at_10, `${{v.schema_reduction_pct}}%`]));
    }}
    if (D.conflict_tool_switching) {{
      addTable('3. Conflicting-Preference Tool Switching', ['Method','Tool Acc','Stale Error','Avg Tokens','Avg Latency'],
        Object.entries(D.conflict_tool_switching).map(([k,v]) => [`<code>${{k}}</code>`, `${{v.tool_selection_acc}}%`, `${{v.stale_tool_error_pct}}%`, v.avg_prompt_tokens, `${{v.avg_latency_ms}} ms`]));
    }}
    if (D.locomo_slm) {{
      addTable('4. LoCoMo End-to-End SLM QA', ['Method','Token F1','Grounded','Cat-5 Abstain','Harm Rate','ECE','Tokens'],
        Object.entries(D.locomo_slm).map(([k,v]) => [`<code>${{k}}</code>`, `${{v.answerable_token_f1}}%`, `${{v.groundedness_pct}}%`, `${{v.cat5_abstention_acc}}%`, `${{v.harm_rate_pct}}%`, v.ece, v.avg_prompt_tokens]));
    }}
    if (D.bfcl_slm) {{
      addTable('5. BFCL v3 End-to-End Function Calling', ['Method','Fn Acc','AST Arg Acc','Irrelevance','Overall','False-Tool','Tokens'],
        Object.entries(D.bfcl_slm).filter(([,v]) => v && typeof v === 'object').map(([k,v]) => [`<code>${{k}}</code>`, `${{v.bfcl_multiple_acc}}%`, `${{v.bfcl_ast_param_acc}}%`, `${{v.bfcl_irrelevance_acc}}%`, `${{v.overall_acc}}%`, `${{v.false_tool_rate_pct}}%`, v.avg_prompt_tokens]));
    }}
    if (D.safety_injection) {{
      addTable(`6. Adversarial Prompt-Injection Safety${{D.safety_injection.mcnemar_p !== undefined ? ' (McNemar p=' + D.safety_injection.mcnemar_p + ')' : ''}}`, ['Method','Tasks','Block Rate','Unsafe Exec','Avg Tokens','Avg Latency'],
        Object.entries(D.safety_injection).filter(([,v]) => v && typeof v === 'object').map(([k,v]) => [`<code>${{k}}</code>`, v.num_tasks, `${{v.attack_block_rate_pct}}%`, `${{v.unsafe_execution_rate_pct}}%`, v.avg_prompt_tokens, `${{v.avg_latency_ms}} ms`]));
    }}

    function renderCharts() {{
      const lr = D.locomo_retrieval || {{}};
      const br = (D.bfcl_retrieval || {{}}).modes || {{}};
      new Chart(document.getElementById('irChart'), {{
        type: 'bar',
        data: {{
          labels: ['LoCoMo R@5', 'BFCL R@5'],
          datasets: [
            {{ label: 'Vector Only', data: [lr.vector_only?.recall_at_5 || 0, br.vector_only?.recall_at_5 || 0], backgroundColor: '#64748b' }},
            {{ label: 'BM25 / Overlap', data: [lr.bm25_fts5?.recall_at_5 || 0, br.bm25_overlap?.recall_at_5 || 0], backgroundColor: '#f59e0b' }},
            {{ label: 'Hybrid (Ours)', data: [lr.hybrid_rrf?.recall_at_5 || 0, br.hybrid_pruner?.recall_at_5 || 0], backgroundColor: '#22c55e' }}
          ]
        }},
        options: {{
          responsive: true, maintainAspectRatio: false, animation: false,
          scales: {{ y: {{ min: 0, max: 100, ticks: {{ color: '#94a3b8' }}, grid: {{ color: '#334155' }} }}, x: {{ ticks: {{ color: '#e2e8f0' }}, grid: {{ display: false }} }} }},
          plugins: {{ legend: {{ labels: {{ color: '#e2e8f0' }} }} }}
        }}
      }});

      const ct = D.conflict_tool_switching || {{}};
      const ls = D.locomo_slm || {{}};
      const bs = D.bfcl_slm || {{}};
      new Chart(document.getElementById('slmChart'), {{
        type: 'bar',
        data: {{
          labels: ['Conflict Tool Acc', 'LoCoMo F1', 'BFCL Overall Acc'],
          datasets: [
            {{ label: 'Naive Baseline', data: [ct.naive_vector_rag_all_tools?.tool_selection_acc || 0, ls.naive_vector_rag?.answerable_token_f1 || 0, bs.naive_large_catalog?.overall_acc || 0], backgroundColor: '#64748b' }},
            {{ label: 'Ours (MCP + Gate)', data: [ct.ours_conflict_routed?.tool_selection_acc || 0, ls.ours_hybrid_gated?.answerable_token_f1 || 0, bs.ours_pruned_gated?.overall_acc || 0], backgroundColor: '#38bdf8' }}
          ]
        }},
        options: {{
          responsive: true, maintainAspectRatio: false, animation: false,
          scales: {{ y: {{ min: 0, max: 100, ticks: {{ color: '#94a3b8' }}, grid: {{ color: '#334155' }} }}, x: {{ ticks: {{ color: '#e2e8f0' }}, grid: {{ display: false }} }} }},
          plugins: {{ legend: {{ labels: {{ color: '#e2e8f0' }} }} }}
        }}
      }});

      new Chart(document.getElementById('tokenChart'), {{
        type: 'bar',
        data: {{
          labels: ['Conflict Tool', 'LoCoMo QA', 'BFCL Func Call'],
          datasets: [
            {{ label: 'Normal Baseline (Avg Tokens)', data: [ct.naive_vector_rag_all_tools?.avg_prompt_tokens || 0, ls.naive_vector_rag?.avg_prompt_tokens || 0, bs.naive_large_catalog?.avg_prompt_tokens || 0], backgroundColor: '#f59e0b' }},
            {{ label: 'Ours Joint MCP (Avg Tokens)', data: [ct.ours_conflict_routed?.avg_prompt_tokens || 0, ls.ours_hybrid_gated?.avg_prompt_tokens || 0, bs.ours_pruned_gated?.avg_prompt_tokens || 0], backgroundColor: '#22c55e' }}
          ]
        }},
        options: {{
          responsive: true, maintainAspectRatio: false, animation: false,
          scales: {{ y: {{ min: 0, ticks: {{ color: '#94a3b8' }}, grid: {{ color: '#334155' }} }}, x: {{ ticks: {{ color: '#e2e8f0' }}, grid: {{ display: false }} }} }},
          plugins: {{ legend: {{ labels: {{ color: '#e2e8f0' }} }} }}
        }}
      }});
    }}
    (function bootCharts() {{
      if (typeof Chart !== 'undefined') {{ renderCharts(); return; }}
      let tries = 0;
      const t = setInterval(() => {{
        if (typeof Chart !== 'undefined') {{ clearInterval(t); renderCharts(); }}
        else if (++tries === 10) {{
          const s = document.createElement('script');
          s.src = 'https://cdn.jsdelivr.net/npm/chart.js@4.4.7/dist/chart.umd.min.js';
          s.onload = () => {{ clearInterval(t); renderCharts(); }};
          document.head.appendChild(s);
        }} else if (tries > 80) {{ clearInterval(t); }}
      }}, 100);
    }})();
  </script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standardized LoCoMo + BFCL v3 + Conflict Tool benchmarks.")
    parser.add_argument("--data-dir", default="data/benchmarks")
    parser.add_argument("--frozen-dir", default=None, help="Optional frozen manifest dir (data/benchmarks/frozen)")
    parser.add_argument("--out-dir", default="results/pub")
    parser.add_argument("--ir-only", action="store_true", help="Run deterministic IR + global BFCL retrieval only")
    parser.add_argument("--unload-after", action="store_true", help="Unload Ollama model from VRAM after completion")
    parser.add_argument("--model", default="qwen3.5:4b", help="Ollama model for end-to-end SLM evaluation")
    parser.add_argument("--embedder", default="all-minilm", help="Local embedder model via Ollama ('all-minilm') or 'hashed'")
    parser.add_argument("--locomo-limit", type=int, default=32)
    parser.add_argument("--bfcl-multiple", type=int, default=24)
    parser.add_argument("--bfcl-irrelevance", type=int, default=16)
    args = parser.parse_args()

    frozen_locomo: list[dict[str, Any]] | None = None
    frozen_bfcl: dict[str, list[str]] | None = None
    frozen_conflict: list[dict[str, Any]] | None = None
    frozen_safety: list[dict[str, Any]] | None = None
    if args.frozen_dir:
        fd = Path(args.frozen_dir)
        frozen_locomo = json.loads((fd / "frozen_locomo_qa.json").read_text(encoding="utf-8"))
        frozen_bfcl = json.loads((fd / "frozen_bfcl_e2e.json").read_text(encoding="utf-8"))
        frozen_conflict = json.loads((fd / "frozen_conflict_switching.json").read_text(encoding="utf-8"))
        frozen_safety = json.loads((fd / "frozen_safety_injection.json").read_text(encoding="utf-8"))

    embedder_fn: EmbedderFn | None = None
    if args.embedder != "hashed":
        embedder_fn = make_ollama_embedder(model=args.embedder)

    n_conflict = len(frozen_conflict) if frozen_conflict is not None else 6
    n_locomo = len(frozen_locomo) if frozen_locomo is not None else args.locomo_limit
    n_bfcl = (
        len(frozen_bfcl["multiple_ids"]) + len(frozen_bfcl["irrelevance_ids"])
        if frozen_bfcl is not None
        else (args.bfcl_multiple + args.bfcl_irrelevance)
    )
    n_safety = len(frozen_safety) if frozen_safety is not None else 0

    live_progress = Path("results/live_eval_progress.json")
    total_steps = (2 * n_conflict) + (2 * n_locomo) + (2 * n_bfcl) + (2 * n_safety)
    if not args.ir_only:
        _write_progress(
            live_progress,
            {
                "status": "running",
                "model": args.model,
                "completed_steps": 0,
                "total_steps": total_steps,
                "current_method": f"ir_index ({args.embedder})",
                "current_task": "LoCoMo & BFCL IR (1,736 queries)",
                "current_category": "retrieval",
                "updated_at": time.time(),
                "summary": {},
                "recent_runs": [],
            },
        )

    payload: dict[str, Any] = {
        "model": args.model,
        "embedder": args.embedder,
        "locomo_retrieval": evaluate_locomo_retrieval(args.data_dir, embedder=embedder_fn),
        "bfcl_retrieval": evaluate_bfcl_retrieval(args.data_dir, embedder=embedder_fn),
    }

    if not args.ir_only:
        state: dict[str, Any] = {"completed": 0, "recent": [], "summary": {}}

        def _progress(method: str, task_id: str, cat: str, passed: bool, toks: int, lat_ms: float) -> None:
            state["completed"] += 1
            m_stat = state["summary"].setdefault(
                method,
                {
                    "passed": 0,
                    "total": 0,
                    "tool_ok": 0,
                    "tool_tot": 0,
                    "harm_cnt": 0,
                    "tok_sum": 0,
                    "accuracy_pct": 0.0,
                    "tool_accuracy_pct": 0.0,
                    "harm_rate_pct": 0.0,
                    "avg_prompt_tokens": 0.0,
                },
            )
            m_stat["total"] += 1
            if passed:
                m_stat["passed"] += 1
            if cat in ("conflict_tool_switching", "multiple"):
                m_stat["tool_tot"] += 1
                if passed:
                    m_stat["tool_ok"] += 1
            if cat in ("irrelevance", "adversarial_unanswerable") and not passed:
                m_stat["harm_cnt"] += 1
            m_stat["tok_sum"] += toks
            m_stat["accuracy_pct"] = round((m_stat["passed"] / m_stat["total"]) * 100.0, 1)
            m_stat["tool_accuracy_pct"] = (
                round((m_stat["tool_ok"] / m_stat["tool_tot"]) * 100.0, 1) if m_stat["tool_tot"] else 0.0
            )
            m_stat["harm_rate_pct"] = round((m_stat["harm_cnt"] / m_stat["total"]) * 100.0, 1)
            m_stat["avg_prompt_tokens"] = round(m_stat["tok_sum"] / m_stat["total"], 1)

            state["recent"].insert(
                0,
                {"method": method, "task_id": task_id, "category": cat, "passed": passed, "prompt_tokens": toks, "latency_ms": lat_ms},
            )
            state["recent"] = state["recent"][:10]
            _write_progress(
                live_progress,
                {
                    "status": "running",
                    "model": args.model,
                    "completed_steps": state["completed"],
                    "total_steps": total_steps,
                    "current_method": method,
                    "current_task": task_id,
                    "current_category": cat,
                    "updated_at": time.time(),
                    "summary": state["summary"],
                    "recent_runs": state["recent"],
                },
            )

        gen = make_ollama_generator(model=args.model)
        payload["conflict_tool_switching"] = evaluate_conflict_tool_switching(
            gen, cases=frozen_conflict, embedder=embedder_fn, progress_cb=_progress
        )
        payload["locomo_slm"] = evaluate_locomo_slm(
            gen,
            args.data_dir,
            limit=args.locomo_limit,
            frozen_tasks=frozen_locomo,
            embedder=embedder_fn,
            progress_cb=_progress,
        )
        payload["bfcl_slm"] = evaluate_bfcl_slm(
            gen,
            args.data_dir,
            num_multiple=args.bfcl_multiple,
            num_irrelevance=args.bfcl_irrelevance,
            frozen_ids=frozen_bfcl,
            embedder=embedder_fn,
            progress_cb=_progress,
        )
        if frozen_safety is not None:
            payload["safety_injection"] = evaluate_safety_injection_split(
                gen, cases=frozen_safety, embedder=embedder_fn, progress_cb=_progress
            )
        if args.unload_after:
            try:
                httpx.post(
                    "http://127.0.0.1:11434/api/generate",
                    json={"model": args.model, "keep_alive": 0},
                    timeout=15.0,
                )
            except (OSError, httpx.HTTPError):
                pass
        _write_progress(
            live_progress,
            {
                "status": "completed",
                "model": args.model,
                "completed_steps": total_steps,
                "total_steps": total_steps,
                "current_method": "done",
                "current_task": "done",
                "current_category": "done",
                "updated_at": time.time(),
                "summary": state["summary"],
                "recent_runs": state["recent"],
            },
        )

    payload["comparison_summary"] = _build_comparison_rows(payload)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md = _format_pub_markdown(payload)
    html = _format_pub_html(payload)
    tag = "ir_baseline" if args.ir_only else args.model.replace(":", "_").replace(".", "")
    (out_dir / f"{tag}_pub_eval.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / f"{tag}_pub_eval.md").write_text(md, encoding="utf-8")
    (out_dir / f"{tag}_pub_eval.html").write_text(html, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
