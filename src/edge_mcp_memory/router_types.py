"""Shared enums and dataclasses for MCP memory and tool routing."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

from .memory_store import MemorySearchResult


class IntentClass(str, Enum):
    DIRECT = "direct"
    MEMORY_RECALL = "memory_recall"
    MEMORY_WRITE = "memory_write"
    EXTERNAL_TOOL = "external_tool"
    MEMORY_AND_TOOL = "memory_and_tool"


class RiskLevel(str, Enum):
    READ_ONLY = "read_only"
    MEMORY_WRITE = "memory_write"
    EXTERNAL_SIDE_EFFECT = "external_side_effect"


@dataclass(slots=True)
class MCPToolSpec:
    name: str
    description: str
    risk_level: RiskLevel = RiskLevel.READ_ONLY
    tags: tuple[str, ...] = ()
    schema: dict[str, object] = field(default_factory=dict)

    def enriched_text(self) -> str:
        """Normalize name + tags + description to mitigate vague MCP tool descriptions."""
        split_name = re.sub(r"[_\-.]+", " ", self.name)
        tag_str = " ".join(self.tags)
        return f"{split_name}. {tag_str}. {self.description}".strip()


@dataclass(slots=True)
class RouteDecision:
    intent: IntentClass
    confidence: float
    abstained: bool
    blocked_side_effect: bool
    memory_hits: list[MemorySearchResult]
    selected_tools: list[MCPToolSpec]
    memory_block: str
    reason: str
