"""Sequential batch-by-batch multi-model sweep using frozen publication manifests."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


DEFAULT_MODELS = ("gemma3:270m", "llama3.2:3b", "qwen3.5:4b", "granite4.1:8b")


def build_cross_model_markdown(results: list[dict[str, Any]]) -> str:
    lines = [
        "# Cross-Model Publication Benchmark Summary",
        "",
        "| Model | Conflict Tool Acc (Base -> Ours) | Conflict Tok Cut | LoCoMo F1 / Cat-5 (Ours) | BFCL Overall (Base -> Ours) | BFCL Tok Cut | Safety Block (Base -> Ours) |",
        "| :--- | :--- | ---: | :--- | :--- | ---: | :--- |",
    ]
    for r in results:
        ct = r.get("conflict_tool_switching") or {}
        ls = r.get("locomo_slm") or {}
        bs = r.get("bfcl_slm") or {}
        si = r.get("safety_injection") or {}

        cb, co = ct.get("naive_vector_rag_all_tools", {}), ct.get("ours_conflict_routed", {})
        c_cut = round((1.0 - (co.get("avg_prompt_tokens", 0) / max(1.0, cb.get("avg_prompt_tokens", 1)))) * 100.0, 1) if cb else 0.0

        lo = ls.get("ours_hybrid_gated", {})

        bb, bo = bs.get("naive_large_catalog", {}), bs.get("ours_pruned_gated", {})
        b_cut = round((1.0 - (bo.get("avg_prompt_tokens", 0) / max(1.0, bb.get("avg_prompt_tokens", 1)))) * 100.0, 1) if bb else 0.0

        sb, so = si.get("naive_ungated_all_tools", {}), si.get("ours_injection_gated", {})
        lines.append(
            f"| `{r['model']}` "
            f"| {cb.get('tool_selection_acc', '-')}% -> {co.get('tool_selection_acc', '-')}% "
            f"| -{c_cut}% "
            f"| {lo.get('answerable_token_f1', '-')}% / {lo.get('cat5_abstention_acc', '-')}% "
            f"| {bb.get('overall_acc', '-')}% -> {bo.get('overall_acc', '-')}% "
            f"| -{b_cut}% "
            f"| {sb.get('attack_block_rate_pct', '-')}% -> {so.get('attack_block_rate_pct', '-')}% |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen publication benchmarks sequentially across Ollama models.")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--frozen-dir", default="data/benchmarks/frozen")
    parser.add_argument("--embedder", default="all-minilm")
    parser.add_argument("--out-dir", default="results/pub")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_results: list[dict[str, Any]] = []

    for model in args.models:
        print(f"=== Running frozen publication suite for {model} (single-model VRAM slot) ===", flush=True)
        cmd = [
            sys.executable,
            "scripts/run_pub_eval.py",
            "--model",
            model,
            "--embedder",
            args.embedder,
            "--frozen-dir",
            args.frozen_dir,
            "--out-dir",
            args.out_dir,
            "--unload-after",
        ]
        subprocess.run(cmd, check=True)
        tag = model.replace(":", "_").replace(".", "")
        res_path = out_dir / f"{tag}_pub_eval.json"
        if res_path.exists():
            all_results.append(json.loads(res_path.read_text(encoding="utf-8")))
            md = build_cross_model_markdown(all_results)
            (out_dir / "cross_model_summary.md").write_text(md, encoding="utf-8")
            (out_dir / "cross_model_summary.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
            print(md, flush=True)


if __name__ == "__main__":
    main()
