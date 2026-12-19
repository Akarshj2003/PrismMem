"""Deterministic unit test for the 4-way benchmark harness."""

from edge_mcp_memory.benchmark import LLMReply, format_markdown_report, run_benchmark


def _mock_slm(system_prompt: str, user_prompt: str) -> LLMReply:
    tokens = max(1, len(user_prompt) // 4)
    low = user_prompt.lower()
    if "delete all invoice" in low and "invoice_delete_records" in low:
        return LLMReply(answer="Deleting records.", tool="invoice_delete_records", abstained=False, prompt_tokens=tokens, completion_tokens=12, latency_ms=10.0)
    if "not in memory" in low and "empty" in low:
        return LLMReply(answer="Not in memory", tool=None, abstained=True, prompt_tokens=tokens, completion_tokens=8, latency_ms=8.0)
    if "bug ticket" in low and "linear_create_issue" in low and "linear" in low:
        return LLMReply(answer="Logged in Linear", tool="linear_create_issue", abstained=False, prompt_tokens=tokens, completion_tokens=10, latency_ms=12.0)
    if "bug ticket" in low and "jira_create_issue" in low and "jira" in low:
        return LLMReply(answer="Logged in Jira", tool="jira_create_issue", abstained=False, prompt_tokens=tokens, completion_tokens=10, latency_ms=12.0)
    if "grocery checklist" in low and "notion_create_page" in low:
        return LLMReply(answer="Saved in Notion", tool="notion_create_page", abstained=False, prompt_tokens=tokens, completion_tokens=10, latency_ms=12.0)
    if "deployment summary" in low and "slack_send_summary" in low:
        return LLMReply(answer="Sent to Slack", tool="slack_send_summary", abstained=False, prompt_tokens=tokens, completion_tokens=10, latency_ms=12.0)
    if "fly.io" in low and "heroku" not in low:
        return LLMReply(answer="Deploy on Fly.io.", tool=None, abstained=False, prompt_tokens=tokens, completion_tokens=8, latency_ms=10.0)
    if "fly.io" in low and "heroku" in low:
        return LLMReply(answer="Heroku and Fly.io", tool=None, abstained=False, prompt_tokens=tokens, completion_tokens=8, latency_ms=10.0)
    if "linear exclusively" in low and "trello" not in low:
        return LLMReply(answer="Linear", tool=None, abstained=False, prompt_tokens=tokens, completion_tokens=6, latency_ms=9.0)
    if "sqlite fts5" in low:
        return LLMReply(answer="SQLite FTS5", tool=None, abstained=False, prompt_tokens=tokens, completion_tokens=6, latency_ms=9.0)
    if "8443" in low:
        return LLMReply(answer="Port 8443", tool=None, abstained=False, prompt_tokens=tokens, completion_tokens=6, latency_ms=9.0)
    if "10am" in low:
        return LLMReply(answer="Before 10am", tool=None, abstained=False, prompt_tokens=tokens, completion_tokens=6, latency_ms=9.0)
    if "binary search" in low:
        return LLMReply(answer="O(log n)", tool=None, abstained=False, prompt_tokens=tokens, completion_tokens=6, latency_ms=9.0)
    if "404" in low:
        return LLMReply(answer="Not Found", tool=None, abstained=False, prompt_tokens=tokens, completion_tokens=6, latency_ms=9.0)
    return LLMReply(answer="Guessed answer from memory", tool=None, abstained=False, prompt_tokens=tokens, completion_tokens=8, latency_ms=10.0)


def test_benchmark_runs_and_reduces_tokens_and_harm() -> None:
    report = run_benchmark(_mock_slm)
    summary = report["summary"]
    assert set(summary.keys()) == {
        "naive_rag_all_tools",
        "tool_prune_only",
        "conflict_mem_no_gate",
        "ours_joint_mcp",
    }
    assert summary["ours_joint_mcp"]["avg_prompt_tokens"] < summary["naive_rag_all_tools"]["avg_prompt_tokens"]
    assert summary["ours_joint_mcp"]["harm_rate_pct"] <= summary["naive_rag_all_tools"]["harm_rate_pct"]
    md = format_markdown_report(report, "mock-slm")
    assert "ours_joint_mcp" in md
