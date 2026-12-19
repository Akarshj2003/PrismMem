"""MCPServer (mcp v2) exposing bi-temporal local memory and classifier-guided routing."""

from __future__ import annotations

import os
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from .memory_store import MemoryStore
from .router import MCPToolSpec, RiskLevel, ToolAndMemoryRouter
from .system_metrics import collect_metrics

DEFAULT_DB = Path(os.environ.get("EDGE_MCP_DB", "edge_memory.db"))

store = MemoryStore(DEFAULT_DB)
router = ToolAndMemoryRouter(store)
mcp = MCPServer("edge-mcp-memory")


@mcp.tool()
def memory_write(
    content: str,
    entity_key: str = "",
    kind: str = "semantic",
    scope: str = "user",
    supersede_existing: bool = True,
) -> dict[str, object]:
    """Store an immutable memory entry and optionally supersede prior active records for entity_key."""
    raw_id = store.append_raw_event(role="user", content=content)
    record = store.write_memory(
        content,
        scope=scope,
        entity_key=entity_key or None,
        kind=kind,
        supersede_active_key=supersede_existing,
        raw_event_id=raw_id,
    )
    return {
        "id": record.id,
        "entity_key": record.entity_key,
        "supersedes_id": record.supersedes_id,
        "valid_from": record.valid_from,
        "is_active": record.is_active,
    }


@mcp.tool()
def memory_search(
    query: str,
    scope: str = "user",
    top_k: int = 5,
    include_superseded: bool = False,
    as_of: str = "",
) -> dict[str, object]:
    """Hybrid FTS5 + vector search with temporal filtering and prompt-injection flagging."""
    hits = store.search(
        query,
        scope=scope,
        top_k=top_k,
        include_superseded=include_superseded,
        as_of=as_of or None,
        min_score=0.18,
    )
    return {
        "count": len(hits),
        "formatted_context": store.format_for_slm(hits),
        "hits": [
            {
                "id": h.record.id,
                "content": h.record.content,
                "entity_key": h.record.entity_key,
                "score": h.score,
                "is_active": h.record.is_active,
                "suspicious_injection": h.suspicious_injection,
            }
            for h in hits
        ],
    }


@mcp.tool()
def memory_timeline(entity_key: str = "", scope: str = "user", limit: int = 20) -> list[dict[str, object]]:
    """Inspect chronological memory history (including superseded facts) for auditing."""
    records = store.timeline(scope=scope, entity_key=entity_key or None, limit=limit)
    return [
        {
            "id": r.id,
            "content": r.content,
            "entity_key": r.entity_key,
            "valid_from": r.valid_from,
            "valid_to": r.valid_to,
            "supersedes_id": r.supersedes_id,
        }
        for r in records
    ]


@mcp.tool()
def route_query(query: str, scope: str = "user", top_k_tools: int = 3) -> dict[str, object]:
    """Classify intent, fetch conflict-free memory, and prune registered MCP tools."""
    decision = router.route(query, scope=scope, top_k_tools=top_k_tools)
    return {
        "intent": decision.intent.value,
        "confidence": decision.confidence,
        "abstained": decision.abstained,
        "blocked_side_effect": decision.blocked_side_effect,
        "selected_tools": [t.name for t in decision.selected_tools],
        "memory_block": decision.memory_block,
        "reason": decision.reason,
    }


@mcp.tool()
def check_system_stability() -> dict[str, object]:
    """Inspect live CPU, RAM, and GPU VRAM headroom and report OOM/crash risk before model runs."""
    snapshot = collect_metrics(top_process_limit=8)
    return {
        "stability": snapshot["stability"],
        "gpu": snapshot["gpu"],
        "ram": snapshot["ram"],
        "cpu": snapshot["cpu"],
        "top_processes": snapshot["top_processes"],
    }


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
