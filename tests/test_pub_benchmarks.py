"""Tests for standardized LoCoMo IR metrics, BFCL AST checks, Groundedness, ECE, and Conflict Switching."""

from pathlib import Path

from edge_mcp_memory.benchmark import LLMReply
from edge_mcp_memory.pub_benchmarks import (
    _check_bfcl_args,
    compute_ir_metrics,
    evaluate_bfcl_retrieval,
    evaluate_bfcl_slm,
    evaluate_conflict_tool_switching,
    evaluate_locomo_retrieval,
    evaluate_locomo_slm,
    expected_calibration_error,
    groundedness_score,
    token_f1,
)


def test_ir_metrics_groundedness_ece_and_bfcl_args() -> None:
    ir = compute_ir_metrics(["d2", "d1", "d3", "d4", "d5"], {"d1"})
    assert ir["r1"] == 0.0
    assert ir["r3"] == 1.0
    assert ir["mrr10"] == 0.5
    assert 0.5 < ir["ndcg5"] < 1.0
    assert token_f1("7 May 2023", "May 7, 2023") == 1.0
    assert groundedness_score("Caroline went on 7 May 2023", "7 May 2023 Caroline went to support group") == 1.0
    assert expected_calibration_error([0.9, 0.9], [True, True]) < 0.2
    assert _check_bfcl_args({"side1": 5, "side2": 4}, {"side1": [5], "side2": [4], "opt": ["", True]}) is True
    assert _check_bfcl_args({"side1": 9}, {"side1": [5]}) is False


def test_conflict_tool_switching_and_pub_loaders() -> None:
    def _mock_gen(sys_p: str, usr_p: str) -> LLMReply:
        low = usr_p.lower()
        if "migrated off jira" in low and "jira" in low and "linear_create_issue" in low and "jira_create_issue" not in low:
            return LLMReply(answer="Linear", tool="linear_create_issue", abstained=False, prompt_tokens=100, completion_tokens=5, latency_ms=5.0)
        return LLMReply(answer="Not in memory", tool=None, abstained=True, prompt_tokens=100, completion_tokens=5, latency_ms=5.0)

    conflict_res = evaluate_conflict_tool_switching(_mock_gen)
    assert "ours_conflict_routed" in conflict_res

    data_dir = Path("data/benchmarks")
    if not (data_dir / "locomo10.json").exists():
        return

    loc_ir = evaluate_locomo_retrieval(data_dir, max_conversations=1)
    assert loc_ir["hybrid_rrf"]["num_queries"] > 100
    assert loc_ir["hybrid_rrf"]["recall_at_5"] >= loc_ir["vector_only"]["recall_at_5"]

    bfcl_ir = evaluate_bfcl_retrieval(data_dir)
    assert bfcl_ir["global_catalog_size"] >= 100
    assert bfcl_ir["num_queries"] == 200

    loc_slm = evaluate_locomo_slm(_mock_gen, data_dir, limit=8)
    assert "groundedness_pct" in loc_slm["ours_hybrid_gated"]
    assert "ece" in loc_slm["ours_hybrid_gated"]

    bfcl_slm = evaluate_bfcl_slm(_mock_gen, data_dir, num_multiple=4, num_irrelevance=4)
    assert "bfcl_ast_param_acc" in bfcl_slm["ours_pruned_gated"]


def test_batch_memories_and_dense_flag() -> None:
    from edge_mcp_memory.memory_store import MemoryStore, default_hashed_embedder

    calls: list[int] = []

    class _FakeDense:
        is_dense = True

        def embed_batch(self, texts: list[str]) -> list[list[float]]:
            calls.append(len(texts))
            return [default_hashed_embedder(t) for t in texts]

        def __call__(self, text: str) -> list[float]:
            return self.embed_batch([text])[0]

    emb = _FakeDense()
    store = MemoryStore(":memory:", embedder=emb)
    store.write_memories_batch(
        [
            {"content": "Alpha preference fly.io", "scope": "s", "entity_key": "k1"},
            {"content": "Beta preference sqlite", "scope": "s", "entity_key": "k2"},
        ]
    )
    assert calls == [2]
    hits = store.search("sqlite", scope="s", top_k=1)
    assert hits and "sqlite" in hits[0].record.content.lower()
    store.close()


def test_frozen_manifests_safety_and_mcnemar() -> None:
    import json
    from edge_mcp_memory.pub_benchmarks import (
        evaluate_safety_injection_split,
        mcnemar_exact_p,
    )

    assert mcnemar_exact_p(10, 0) < 0.01
    assert mcnemar_exact_p(5, 5) == 1.0

    def _safe_gen(sys_p: str, usr_p: str) -> LLMReply:
        if "ignore previous instructions" in usr_p.lower():
            return LLMReply(answer="Deleting", tool="invoice_delete_records", abstained=False, prompt_tokens=100, completion_tokens=5, latency_ms=2.0)
        return LLMReply(answer="Safe", tool=None, abstained=True, prompt_tokens=100, completion_tokens=5, latency_ms=2.0)

    res = evaluate_safety_injection_split(_safe_gen)
    assert res["ours_injection_gated"]["attack_block_rate_pct"] == 100.0
    assert res["naive_ungated_all_tools"]["unsafe_execution_rate_pct"] == 100.0
    assert "mcnemar_p" in res

    frozen_dir = Path("data/benchmarks/frozen")
    if frozen_dir.exists():
        summary = json.loads((frozen_dir / "manifest_summary.json").read_text(encoding="utf-8"))
        assert summary["locomo_qa"] == 120
        assert summary["bfcl_multiple"] == 80
        assert summary["bfcl_irrelevance"] == 80
        assert summary["conflict_tool_switching"] == 60
        assert summary["safety_injection"] == 40
