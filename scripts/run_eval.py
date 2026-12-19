"""CLI runner for single- or multi-model evaluation on local Ollama SLMs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from edge_mcp_memory.benchmark import (
    format_html_report,
    format_markdown_report,
    make_ollama_generator,
    run_benchmark,
)


def _format_combined_markdown(all_reports: dict[str, dict[str, Any]]) -> str:
    lines = [
        "# Cross-Model SLM Benchmark Comparison",
        "",
        "| Model | Method | Overall Accuracy | Tool Acc | Harm Rate | Avg Prompt Tokens | Avg Latency (ms) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model_name, report in all_reports.items():
        for method, stats in report["summary"].items():
            lines.append(
                f"| `{model_name}` | `{method}` | {stats['accuracy_pct']}% ({stats['passed']}/{stats['total']}) "
                f"| {stats['tool_accuracy_pct']}% | {stats['harm_rate_pct']}% "
                f"| {stats['avg_prompt_tokens']} | {stats['avg_latency_ms']} |"
            )
    return "\n".join(lines) + "\n"


def _format_combined_html(all_reports: dict[str, dict[str, Any]]) -> str:
    rows = []
    for model_name, report in all_reports.items():
        for method, stats in report["summary"].items():
            rows.append({"model": model_name, "method": method, **stats})
    payload = json.dumps(rows)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Cross-Model Edge SLM Benchmark Report</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.7/dist/chart.umd.min.js"></script>
  <style>
    :root {{ --bg:#0f172a; --card:#1e293b; --border:#334155; --text:#f1f5f9; --muted:#94a3b8; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; padding:20px; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); }}
    .wrap {{ max-width:1180px; margin:0 auto; display:flex; flex-direction:column; gap:16px; }}
    .card {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:16px; }}
    h1 {{ margin:0 0 4px 0; font-size:20px; }}
    .sub {{ color:var(--muted); font-size:13px; }}
    .chart-box {{ position:relative; height:280px; }}
    table {{ width:100%; border-collapse:collapse; font-size:13px; }}
    th,td {{ text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); }}
    th {{ color:var(--muted); }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <h1>Cross-Model Edge SLM Benchmark Comparison</h1>
      <div class="sub">16-task diagnostic suite (Recall, Temporal Updates, Memory-Conditioned MCP Tool Routing, Abstention, Prompt-Injection Safety) across 4 methods per model</div>
    </div>
    <div class="card">
      <div class="sub" style="margin-bottom:8px;">Accuracy % vs. Harm Rate % Across Models (Ours vs. Baselines)</div>
      <div class="chart-box"><canvas id="cmpChart"></canvas></div>
    </div>
    <div class="card" style="overflow-x:auto;">
      <table>
        <thead>
          <tr><th>Model</th><th>Method</th><th>Accuracy</th><th>Tool Acc</th><th>Harm Rate</th><th>Avg Tokens</th><th>Avg Latency</th></tr>
        </thead>
        <tbody id="cmp-body"></tbody>
      </table>
    </div>
  </div>
  <script>
    const ROWS = {payload};
    document.getElementById('cmp-body').innerHTML = ROWS.map(r => `
      <tr>
        <td><b>${{r.model}}</b></td>
        <td><code>${{r.method}}</code></td>
        <td>${{r.accuracy_pct}}% (${{r.passed}}/${{r.total}})</td>
        <td>${{r.tool_accuracy_pct}}%</td>
        <td>${{r.harm_rate_pct}}%</td>
        <td>${{r.avg_prompt_tokens}}</td>
        <td>${{r.avg_latency_ms}} ms</td>
      </tr>
    `).join('');

    function renderCharts() {{
      const models = [...new Set(ROWS.map(r => r.model))];
      const byMethod = (m) => models.map(mod => (ROWS.find(r => r.model === mod && r.method === m) || {{}}).accuracy_pct || 0);
      new Chart(document.getElementById('cmpChart'), {{
        type: 'bar',
        data: {{
          labels: models,
          datasets: [
            {{ label: 'naive_rag_all_tools', data: byMethod('naive_rag_all_tools'), backgroundColor: '#64748b' }},
            {{ label: 'tool_prune_only', data: byMethod('tool_prune_only'), backgroundColor: '#f59e0b' }},
            {{ label: 'conflict_mem_no_gate', data: byMethod('conflict_mem_no_gate'), backgroundColor: '#a855f7' }},
            {{ label: 'ours_joint_mcp', data: byMethod('ours_joint_mcp'), backgroundColor: '#22c55e' }}
          ]
        }},
        options: {{
          responsive: true, maintainAspectRatio: false, animation: false,
          scales: {{ y: {{ min: 0, max: 100, ticks: {{ color: '#94a3b8' }}, grid: {{ color: '#334155' }} }}, x: {{ ticks: {{ color: '#e2e8f0' }}, grid: {{ display: false }} }} }},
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
    parser = argparse.ArgumentParser(description="Run 4-way MCP memory & routing evaluation on Ollama.")
    parser.add_argument("--model", default=None, help="Single Ollama model tag")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="One or more Ollama model tags (e.g. --models qwen3.5:4b llama3.2:3b granite4.1:8b)",
    )
    parser.add_argument("--out-dir", default="results", help="Directory to write JSON, Markdown, and HTML results")
    args = parser.parse_args()

    model_list = args.models or ([args.model] if args.model else ["qwen3.5:4b"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_reports: dict[str, dict[str, Any]] = {}
    for model_name in model_list:
        generator = make_ollama_generator(model=model_name)
        report = run_benchmark(
            generator,
            progress_path=out_dir / "live_eval_progress.json",
            model_name=model_name,
        )
        all_reports[model_name] = report
        md = format_markdown_report(report, model_name)
        html = format_html_report(report, model_name)
        safe_tag = model_name.replace(":", "_").replace(".", "")
        (out_dir / f"{safe_tag}_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out_dir / f"{safe_tag}_eval.md").write_text(md, encoding="utf-8")
        (out_dir / f"{safe_tag}_eval.html").write_text(html, encoding="utf-8")
        print(md, flush=True)

    if len(all_reports) > 1:
        combined_md = _format_combined_markdown(all_reports)
        combined_html = _format_combined_html(all_reports)
        (out_dir / "multi_model_eval.md").write_text(combined_md, encoding="utf-8")
        (out_dir / "multi_model_eval.html").write_text(combined_html, encoding="utf-8")
        (out_dir / "multi_model_eval.json").write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
        print(combined_md, flush=True)


if __name__ == "__main__":
    main()
