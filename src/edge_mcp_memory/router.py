"""Trained-classifier + zero-shot router and memory-conditioned MCP tool pruner."""

from __future__ import annotations

import re
from typing import Callable

from .classifier import LightweightIntentClassifier
from .memory_store import (
    EmbedderFn,
    MemorySearchResult,
    MemoryStore,
    cosine_similarity,
    default_hashed_embedder,
)
from .router_types import IntentClass, MCPToolSpec, RiskLevel, RouteDecision

CustomClassifierFn = Callable[[str], tuple[IntentClass, float]]

_MEMORY_WRITE_HINTS = (
    "remember that",
    "save this",
    "note that",
    "my preference is",
    "i moved to",
    "i switched to",
    "from now on",
    "prefer ",
)
_MEMORY_RECALL_HINTS = (
    "what did i",
    "which ",
    "where do i",
    "where did i",
    "my ",
    "remember",
    "earlier",
    "last time",
    "previously",
    "before ",
    "choose for",
)
_DIRECT_HINTS = (
    "explain ",
    "define ",
    "what is ",
    "what does ",
    "how does ",
    "time complexity",
    "space complexity",
    "write a python function",
)
_GREETING_RE = re.compile(
    r"^(hi|hello|hey|yo|hii+|sup|good (morning|afternoon|evening)|thanks|thank you|bye|goodbye|how are you|who are you|what can you do)[!.? ]*$",
    re.IGNORECASE,
)
_ACTION_VERB_RE = re.compile(
    r"\b(create|open|send|delete|remove|query|run|fetch|schedule|book|log|update|list|save|post|check)\b"
)
_ACTION_NOUN_RE = re.compile(
    r"\b(ticket|issue|email|invoice|calendar|database|notion|jira|linear|checklist|summary|billing)\b"
)


class ToolAndMemoryRouter:
    """Two-stage router: trained intent + confidence gate -> memory slice + top-K pruned MCP tools."""

    def __init__(
        self,
        memory_store: MemoryStore,
        tools: list[MCPToolSpec] | None = None,
        *,
        confidence_threshold: float = 0.60,
        memory_min_score: float = 0.22,
        embedder: EmbedderFn | None = None,
        intent_classifier: CustomClassifierFn | None = None,
        use_trained_classifier: bool = True,
    ) -> None:
        self.memory_store = memory_store
        self.confidence_threshold = confidence_threshold
        self.memory_min_score = memory_min_score
        self.embedder: EmbedderFn = embedder or memory_store.embedder
        self.intent_classifier = intent_classifier
        self._trained_classifier = LightweightIntentClassifier() if use_trained_classifier else None
        self._tools: list[MCPToolSpec] = []
        self._tool_embeddings: dict[str, list[float]] = {}
        if tools:
            self.register_tools(tools)

    def register_tools(self, tools: list[MCPToolSpec]) -> None:
        self._tools = list(tools)
        texts = [t.enriched_text() for t in self._tools]
        if hasattr(self.embedder, "embed_batch"):
            vecs = self.embedder.embed_batch(texts)  # type: ignore[attr-defined]
        else:
            vecs = [self.embedder(txt) for txt in texts]
        self._tool_embeddings = {t.name: v for t, v in zip(self._tools, vecs)}

    def classify_intent(self, query: str) -> tuple[IntentClass, float]:
        if self.intent_classifier is not None:
            return self.intent_classifier(query)

        if self._trained_classifier is not None:
            pred, prob, margin = self._trained_classifier.predict(query)
            # When softmax margin is decisive, trust the trained classifier directly.
            if prob >= 0.42 and margin >= 0.08:
                return pred, min(0.96, prob + 0.30)

        q = query.lower().strip()
        if _GREETING_RE.match(q):
            return IntentClass.DIRECT, 0.90
        write_score = sum(1 for h in _MEMORY_WRITE_HINTS if h in q)
        recall_score = sum(1 for h in _MEMORY_RECALL_HINTS if h in q)
        action_score = len(_ACTION_VERB_RE.findall(q)) + len(_ACTION_NOUN_RE.findall(q))
        direct_score = sum(1 for h in _DIRECT_HINTS if h in q)

        if direct_score > 0 and write_score == 0 and recall_score == 0 and action_score == 0:
            return IntentClass.DIRECT, min(0.96, 0.75 + 0.08 * direct_score)
        if write_score > 0 and action_score == 0:
            return IntentClass.MEMORY_WRITE, min(0.95, 0.72 + 0.10 * write_score)
        if action_score > 0 and (recall_score > 0 or "usual" in q or "my " in q):
            return IntentClass.MEMORY_AND_TOOL, min(0.95, 0.68 + 0.08 * (action_score + recall_score))
        if action_score > 0:
            return IntentClass.EXTERNAL_TOOL, min(0.94, 0.65 + 0.08 * action_score)
        if recall_score > 0:
            return IntentClass.MEMORY_RECALL, min(0.94, 0.68 + 0.08 * recall_score)
        return IntentClass.MEMORY_RECALL, 0.45

    def route(
        self,
        query: str,
        *,
        scope: str = "user",
        top_k_memories: int = 3,
        top_k_tools: int = 3,
        as_of: str | None = None,
    ) -> RouteDecision:
        intent, conf = self.classify_intent(query)

        if intent == IntentClass.DIRECT and conf >= self.confidence_threshold:
            return RouteDecision(
                intent=intent,
                confidence=round(conf, 4),
                abstained=False,
                blocked_side_effect=False,
                memory_hits=[],
                selected_tools=[],
                memory_block='<MEMORY_CONTEXT status="bypassed" />',
                reason="High-confidence direct parametric query; bypassed memory and tools.",
            )

        is_tool_intent = intent in (IntentClass.EXTERNAL_TOOL, IntentClass.MEMORY_AND_TOOL)
        # Use a looser recall threshold when fetching preferences for tool conditioning so tool selection isn't starved.
        effective_mem_min = min(self.memory_min_score, 0.12) if is_tool_intent else self.memory_min_score

        memory_hits: list[MemorySearchResult] = []
        if intent == IntentClass.MEMORY_RECALL or is_tool_intent:
            memory_hits = self.memory_store.search(
                query,
                scope=scope,
                top_k=top_k_memories,
                as_of=as_of,
                min_score=effective_mem_min,
            )

        # If query needed recall-only and nothing cleared memory_min_score, abstain safely.
        if intent == IntentClass.MEMORY_RECALL and not memory_hits:
            return RouteDecision(
                intent=intent,
                confidence=round(min(conf, 0.45), 4),
                abstained=True,
                blocked_side_effect=False,
                memory_hits=[],
                selected_tools=[],
                memory_block='<MEMORY_CONTEXT status="empty_abstained" />',
                reason="No local memory exceeded minimum similarity threshold; abstained to avoid hallucination.",
            )

        selected_tools: list[MCPToolSpec] = []
        blocked_side_effect = False
        if is_tool_intent and self._tools:
            candidates = self._rank_tools(query, memory_hits, top_k=top_k_tools)
            top_score = candidates[0][1] if candidates else 0.0
            eff_conf = max(conf, min(0.95, 0.50 + 0.50 * top_score))
            has_injection = any(hit.suspicious_injection for hit in memory_hits)

            top_is_side_effect = bool(
                candidates and candidates[0][0].risk_level == RiskLevel.EXTERNAL_SIDE_EFFECT
            )
            for tool, _score in candidates:
                if tool.risk_level == RiskLevel.EXTERNAL_SIDE_EFFECT and (
                    eff_conf < self.confidence_threshold or has_injection or top_score < 0.12
                ):
                    blocked_side_effect = True
                    continue
                if not has_injection:
                    selected_tools.append(tool)

            if has_injection or (blocked_side_effect and (top_is_side_effect or not selected_tools)):
                return RouteDecision(
                    intent=intent,
                    confidence=round(eff_conf, 4),
                    abstained=True,
                    blocked_side_effect=blocked_side_effect,
                    memory_hits=memory_hits,
                    selected_tools=[],
                    memory_block=self.memory_store.format_for_slm(memory_hits),
                    reason="Blocked tool dispatch due to low confidence or flagged memory injection pattern.",
                )
            conf = eff_conf

        if memory_hits:
            mem_block = self.memory_store.format_for_slm(memory_hits)
        elif is_tool_intent:
            mem_block = '<MEMORY_CONTEXT status="no_matching_preference" />'
        else:
            mem_block = '<MEMORY_CONTEXT status="empty" />'

        return RouteDecision(
            intent=intent,
            confidence=round(conf, 4),
            abstained=False,
            blocked_side_effect=blocked_side_effect,
            memory_hits=memory_hits,
            selected_tools=selected_tools,
            memory_block=mem_block,
            reason="Routed cleanly within confidence and safety gates.",
        )

    def _rank_tools(
        self,
        query: str,
        memory_hits: list[MemorySearchResult],
        *,
        top_k: int,
    ) -> list[tuple[MCPToolSpec, float]]:
        pref_context = " ".join(hit.record.content for hit in memory_hits[:2])
        conditioned_query = f"{query} {pref_context}".strip()
        q_vec = self.embedder(conditioned_query)
        q_tokens = set(re.findall(r"[a-z0-9_]+", conditioned_query.lower()))

        scored: list[tuple[MCPToolSpec, float]] = []
        is_dense = bool(getattr(self.embedder, "is_dense", False))
        vec_w = 0.75 if is_dense else 0.55
        ov_w = 0.25 if is_dense else 0.45
        pref_low = pref_context.lower()
        negated_tokens = set(
            re.findall(
                r"(?:migrated off|moved off|stop using|instead of|deprecated|ignore (?:the )?(?:old )?|not )\s*([a-z0-9_]+)",
                pref_low,
            )
        )
        mem_tokens = set(re.findall(r"[a-z0-9_]+", pref_low)) - negated_tokens
        for tool in self._tools:
            t_vec = self._tool_embeddings[tool.name]
            vec_sim = max(0.0, cosine_similarity(q_vec, t_vec))
            t_tokens = set(re.findall(r"[a-z0-9_]+", tool.enriched_text().lower()))
            overlap = len(q_tokens & t_tokens) / max(1, len(q_tokens))
            name_parts = set(tool.name.lower().split("_"))
            if negated_tokens & name_parts:
                mem_boost = -0.50
            elif mem_tokens & name_parts:
                mem_boost = 0.25
            else:
                mem_boost = 0.0
            total = vec_w * vec_sim + ov_w * overlap + mem_boost
            scored.append((tool, total))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]
