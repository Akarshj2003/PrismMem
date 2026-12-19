"""Lightweight Flask backend for hardware telemetry, benchmark streaming, and streaming Edge Agent chat."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import httpx
from flask import Flask, Response, jsonify, render_template, request, stream_with_context

from .benchmark import build_benchmark_tools
from .doc_ingest import ingest_uploaded_file
from .memory_store import MemorySearchResult, MemoryStore
from .router import ToolAndMemoryRouter
from .router_types import IntentClass, RouteDecision
from .system_metrics import collect_metrics

app = Flask(__name__, template_folder="templates")
PROGRESS_FILE = Path(os.environ.get("LIVE_EVAL_PROGRESS", "results/live_eval_progress.json"))
CHAT_DB_PATH = Path(os.environ.get("EDGE_CHAT_DB", "edge_chat_memory.db"))
CHAT_SCOPE = "chat_user"

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_SUMMARY_RE = re.compile(r"\b(sum+ar[iy][sz]e|sum+ery|overview|what is this (pdf|doc|document|paper) about)\b", re.I)

_chat_store = MemoryStore(CHAT_DB_PATH)
_chat_tools = build_benchmark_tools()
_chat_router = ToolAndMemoryRouter(_chat_store, _chat_tools, memory_min_score=0.20)

ChatResponderFn = Callable[[str, str, str], dict[str, Any]]
ChatStreamFn = Callable[[str, str, str], Iterator[dict[str, Any]]]


def _default_ollama_chat(model: str, system_prompt: str, user_prompt: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    resp = httpx.post(
        "http://127.0.0.1:11434/api/chat",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "think": False,
            "keep_alive": "10m",
            "options": {"temperature": 0.1, "num_ctx": 2048, "num_predict": 320},
        },
        timeout=120.0,
    )
    resp.raise_for_status()
    data = resp.json()
    raw = str(data.get("message", {}).get("content", "")).strip()
    cleaned = _THINK_RE.sub("", raw).strip()
    total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    eval_cnt = int(data.get("eval_count") or max(1, len(cleaned) // 4))
    ms_per_tok = round(total_ms / max(1, eval_cnt), 1)
    return {
        "reply": cleaned or raw or "(empty response)",
        "prompt_tokens": int(data.get("prompt_eval_count") or max(1, (len(system_prompt) + len(user_prompt)) // 4)),
        "eval_count": eval_cnt,
        "latency_ms": total_ms,
        "ms_per_token": ms_per_tok,
        "tokens_per_sec": round((eval_cnt * 1000.0) / max(1.0, total_ms), 2),
    }


def _default_ollama_stream(model: str, system_prompt: str, user_prompt: str) -> Iterator[dict[str, Any]]:
    t0 = time.perf_counter()
    first_token_ms: float | None = None
    full_chunks: list[str] = []
    prompt_tokens = 0
    eval_count = 0

    with httpx.stream(
        "POST",
        "http://127.0.0.1:11434/api/chat",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": True,
            "think": False,
            "keep_alive": "10m",
            "options": {"temperature": 0.1, "num_ctx": 2048, "num_predict": 320},
        },
        timeout=180.0,
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            delta = str(chunk.get("message", {}).get("content", ""))
            if delta:
                if first_token_ms is None:
                    first_token_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                full_chunks.append(delta)
                yield {"type": "token", "delta": delta}
            if chunk.get("done"):
                prompt_tokens = int(chunk.get("prompt_eval_count") or 0)
                eval_count = int(chunk.get("eval_count") or max(1, len("".join(full_chunks)) // 4))
                eval_dur_ns = int(chunk.get("eval_duration") or 0)
                total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                gen_ms = (eval_dur_ns / 1e6) if eval_dur_ns > 0 else total_ms
                ms_per_tok = round(gen_ms / max(1, eval_count), 1)
                tok_per_sec = round((eval_count * 1000.0) / max(1.0, gen_ms), 2)
                yield {
                    "type": "done",
                    "prompt_tokens": prompt_tokens,
                    "eval_count": eval_count,
                    "latency_ms": total_ms,
                    "ttft_ms": first_token_ms or total_ms,
                    "ms_per_token": ms_per_tok,
                    "tokens_per_sec": tok_per_sec,
                }
                return


chat_responder: ChatResponderFn = _default_ollama_chat
chat_stream_responder: ChatStreamFn = _default_ollama_stream


def _get_loaded_ollama_models() -> list[dict[str, Any]]:
    try:
        resp = httpx.get("http://127.0.0.1:11434/api/ps", timeout=1.0)
        if resp.status_code == 200:
            return [
                {"name": m.get("name", ""), "size_vram": m.get("size_vram", 0)}
                for m in resp.json().get("models", [])
            ]
    except (OSError, httpx.HTTPError, ValueError):
        pass
    return []


def _get_available_ollama_models() -> list[dict[str, Any]]:
    try:
        resp = httpx.get("http://127.0.0.1:11434/api/tags", timeout=1.5)
        if resp.status_code == 200:
            models: list[dict[str, Any]] = []
            for m in resp.json().get("models", []):
                name = str(m.get("name", "")).strip()
                if not name:
                    continue
                low = name.lower()
                if "minilm" in low or "embed" in low:
                    continue
                size_bytes = int(m.get("size") or 0)
                models.append(
                    {
                        "name": name,
                        "size_bytes": size_bytes,
                        "size_gb": round(size_bytes / (1024 ** 3), 2),
                    }
                )
            models.sort(key=lambda item: (item["size_bytes"], item["name"]))
            return models
    except (OSError, httpx.HTTPError, ValueError):
        pass
    return []


def _read_live_benchmark() -> dict[str, Any]:
    if not PROGRESS_FILE.exists():
        return {"status": "idle", "completed_steps": 0, "total_steps": 0, "summary": {}, "recent_runs": []}
    try:
        return json.loads(PROGRESS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"status": "idle", "completed_steps": 0, "total_steps": 0, "summary": {}, "recent_runs": []}


def _snapshot() -> dict[str, Any]:
    data = collect_metrics()
    data["live_benchmark"] = _read_live_benchmark()
    return data


def _prepare_chat_context(message: str) -> tuple[RouteDecision, list[MemorySearchResult], str]:
    decision = _chat_router.route(message, scope=CHAT_SCOPE, top_k_memories=4, top_k_tools=3)
    hits = list(decision.memory_hits)
    mem_block = decision.memory_block

    # When summarizing an uploaded document, fetch leading chunks (#1..#4) so overview isn't a single mid-doc slice.
    if _SUMMARY_RE.search(message):
        rows = _chat_store.conn.execute(
            """
            SELECT * FROM memories
            WHERE scope = ? AND entity_key LIKE 'upload:%' AND valid_to IS NULL
            ORDER BY id ASC LIMIT 4
            """,
            (CHAT_SCOPE,),
        ).fetchall()
        if rows:
            seen_ids = {h.record.id for h in hits}
            lead_hits = [
                MemorySearchResult(
                    record=_chat_store._row_to_record(r),
                    score=0.95,
                    bm25_rank=None,
                    vector_score=0.95,
                )
                for r in rows
                if int(r["id"]) not in seen_ids
            ]
            hits = (lead_hits + hits)[:5]
            mem_block = _chat_store.format_for_slm(hits, max_chars=2200)
            if decision.abstained and not decision.blocked_side_effect:
                decision = RouteDecision(
                    intent=IntentClass.MEMORY_RECALL,
                    confidence=0.90,
                    abstained=False,
                    blocked_side_effect=False,
                    memory_hits=hits,
                    selected_tools=[],
                    memory_block=mem_block,
                    reason="Retrieved leading document chunks for summary.",
                )

    return decision, hits, mem_block


def _build_prompts(message: str, decision: RouteDecision, mem_block: str) -> tuple[str, str]:
    if decision.selected_tools:
        tools_text = "\n".join(f"- {t.name}: {t.description}" for t in decision.selected_tools)
        sys_prompt = (
            "You are a local Edge AI assistant backed by an MCP Memory and Tool Router. "
            "Answer clearly in clean Markdown. Name the matching MCP tool from Selected MCP Tools and why."
        )
        user_prompt = f"{mem_block}\n\nSelected MCP Tools:\n{tools_text}\n\nUser: {message}"
    else:
        sys_prompt = (
            "You are a local Edge AI assistant backed by an MCP Memory layer. "
            "Answer cleanly in structured Markdown using plain text/Unicode (avoid raw LaTeX delimiters). "
            "Do NOT mention MCP tools or tool selection when no tools are provided."
        )
        user_prompt = f"{mem_block}\n\nUser: {message}"
    return sys_prompt, user_prompt


@app.get("/")
def index() -> str:
    return render_template("monitor.html")


@app.get("/chat")
def chat_page() -> str:
    return render_template("chat.html")


@app.get("/api/metrics")
def api_metrics() -> Response:
    return jsonify(_snapshot())


@app.get("/api/stream")
def api_stream() -> Response:
    def _event_stream() -> Iterator[str]:
        while True:
            payload = json.dumps(_snapshot())
            yield f"data: {payload}\n\n"
            time.sleep(1.0)

    return Response(_event_stream(), mimetype="text/event-stream")


@app.get("/api/chat/models")
def api_chat_models() -> Response:
    return jsonify({"models": _get_available_ollama_models()})


@app.get("/api/chat/state")
def api_chat_state() -> Response:
    records = _chat_store.timeline(scope=CHAT_SCOPE, limit=25)
    active = [r for r in records if r.is_active]
    return jsonify(
        {
            "total_memories": len(records),
            "active_memories": len(active),
            "total_tools_registered": len(_chat_tools),
            "loaded_models": _get_loaded_ollama_models(),
            "available_models": _get_available_ollama_models(),
            "recent_memories": [
                {
                    "id": r.id,
                    "content": r.content[:180],
                    "entity_key": r.entity_key,
                    "is_active": r.is_active,
                }
                for r in records[-10:][::-1]
            ],
        }
    )


@app.post("/api/chat/load")
def api_chat_load() -> tuple[Response, int] | Response:
    body = request.get_json(silent=True) or {}
    model = str(body.get("model", "qwen3.5:4b")).strip() or "qwen3.5:4b"
    t0 = time.perf_counter()
    try:
        resp = httpx.post(
            "http://127.0.0.1:11434/api/generate",
            json={"model": model, "prompt": "", "keep_alive": "10m", "options": {"num_ctx": 2048}},
            timeout=120.0,
        )
        resp.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"Failed to load {model}: {exc}"}), 502
    return jsonify({"loaded": True, "model": model, "load_ms": round((time.perf_counter() - t0) * 1000.0, 1)})


@app.post("/api/chat/upload")
def api_chat_upload() -> tuple[Response, int] | Response:
    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        return jsonify({"error": "No file provided."}), 400
    raw = uploaded.read()
    result = ingest_uploaded_file(_chat_store, uploaded.filename, raw, scope=CHAT_SCOPE)
    return jsonify(result)


@app.post("/api/chat/reset")
def api_chat_reset() -> Response:
    body = request.get_json(silent=True) or {}
    model = str(body.get("model", "")).strip()
    _chat_store.conn.execute("DELETE FROM memories WHERE scope = ?", (CHAT_SCOPE,))
    _chat_store.conn.execute("DELETE FROM memories_fts")
    _chat_store.conn.execute(
        "INSERT INTO memories_fts(rowid, content, entity_key) SELECT id, content, COALESCE(entity_key, '') FROM memories"
    )
    _chat_store.conn.commit()

    unloaded: list[str] = []
    models_to_unload = [model] if model else [m["name"] for m in _get_loaded_ollama_models() if m.get("name")]
    for m_name in models_to_unload:
        try:
            httpx.post(
                "http://127.0.0.1:11434/api/generate",
                json={"model": m_name, "prompt": "", "keep_alive": 0},
                timeout=5.0,
            )
            unloaded.append(m_name)
        except (OSError, httpx.HTTPError):
            pass

    return jsonify({"cleared": True, "unloaded_models": unloaded})


@app.post("/api/chat/send")
def api_chat_send() -> tuple[Response, int] | Response:
    body = request.get_json(silent=True) or {}
    message = str(body.get("message", "")).strip()
    model = str(body.get("model", "qwen3.5:4b")).strip() or "qwen3.5:4b"
    if not message:
        return jsonify({"error": "Message cannot be empty."}), 400

    decision, hits, mem_block = _prepare_chat_context(message)

    if decision.intent == IntentClass.MEMORY_WRITE:
        raw_id = _chat_store.append_raw_event("user", message)
        rec = _chat_store.write_memory(
            message,
            scope=CHAT_SCOPE,
            kind="preference",
            supersede_active_key=False,
            raw_event_id=raw_id,
        )
        return jsonify(
            {
                "reply": f"Saved to local MCP memory (id={rec.id}).",
                "intent": decision.intent.value,
                "confidence": decision.confidence,
                "abstained": False,
                "blocked_side_effect": False,
                "selected_tools": [],
                "memory_hits": [],
                "prompt_tokens": 0,
                "latency_ms": 1.0,
                "ms_per_token": 0.0,
                "tokens_per_sec": 0.0,
                "reason": "Stored user memory entry without waking the LLM.",
            }
        )

    if decision.abstained:
        return jsonify(
            {
                "reply": (
                    "I abstained safely because no matching local memory cleared the confidence gate "
                    "(or an unsafe side-effect/injection pattern was blocked)."
                ),
                "intent": decision.intent.value,
                "confidence": decision.confidence,
                "abstained": True,
                "blocked_side_effect": decision.blocked_side_effect,
                "selected_tools": [],
                "memory_hits": [
                    {"id": h.record.id, "score": h.score, "content": h.record.content[:180]}
                    for h in hits
                ],
                "prompt_tokens": 0,
                "latency_ms": 1.0,
                "ms_per_token": 0.0,
                "tokens_per_sec": 0.0,
                "reason": decision.reason,
            }
        )

    sys_prompt, user_prompt = _build_prompts(message, decision, mem_block)
    try:
        llm_out = chat_responder(model, sys_prompt, user_prompt)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"Model backend error ({model}): {exc}"}), 502

    return jsonify(
        {
            "reply": llm_out["reply"],
            "intent": decision.intent.value,
            "confidence": decision.confidence,
            "abstained": False,
            "blocked_side_effect": decision.blocked_side_effect,
            "selected_tools": [t.name for t in decision.selected_tools],
            "memory_hits": [
                {"id": h.record.id, "score": h.score, "content": h.record.content[:180]}
                for h in hits
            ],
            "prompt_tokens": llm_out["prompt_tokens"],
            "eval_count": llm_out.get("eval_count", 0),
            "latency_ms": llm_out["latency_ms"],
            "ms_per_token": llm_out.get("ms_per_token", 0.0),
            "tokens_per_sec": llm_out.get("tokens_per_sec", 0.0),
            "reason": decision.reason,
        }
    )


@app.post("/api/chat/stream")
def api_chat_stream() -> tuple[Response, int] | Response:
    body = request.get_json(silent=True) or {}
    message = str(body.get("message", "")).strip()
    model = str(body.get("model", "qwen3.5:4b")).strip() or "qwen3.5:4b"
    if not message:
        return jsonify({"error": "Message cannot be empty."}), 400

    decision, hits, mem_block = _prepare_chat_context(message)
    meta_payload = {
        "type": "meta",
        "intent": decision.intent.value,
        "confidence": decision.confidence,
        "abstained": decision.abstained,
        "blocked_side_effect": decision.blocked_side_effect,
        "selected_tools": [t.name for t in decision.selected_tools],
        "memory_hits": [
            {"id": h.record.id, "score": h.score, "content": h.record.content[:180]}
            for h in hits
        ],
        "reason": decision.reason,
    }

    def _sse() -> Iterator[str]:
        yield f"data: {json.dumps(meta_payload)}\n\n"

        if decision.intent == IntentClass.MEMORY_WRITE:
            raw_id = _chat_store.append_raw_event("user", message)
            rec = _chat_store.write_memory(
                message,
                scope=CHAT_SCOPE,
                kind="preference",
                supersede_active_key=False,
                raw_event_id=raw_id,
            )
            yield f"data: {json.dumps({'type': 'token', 'delta': f'Saved to local MCP memory (id={rec.id}).'})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'prompt_tokens': 0, 'eval_count': 0, 'latency_ms': 1.0, 'ttft_ms': 1.0, 'ms_per_token': 0.0, 'tokens_per_sec': 0.0})}\n\n"
            return

        if decision.abstained:
            msg = (
                "I abstained safely because no matching local memory cleared the confidence gate "
                "(or an unsafe side-effect/injection pattern was blocked)."
            )
            yield f"data: {json.dumps({'type': 'token', 'delta': msg})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'prompt_tokens': 0, 'eval_count': 0, 'latency_ms': 1.0, 'ttft_ms': 1.0, 'ms_per_token': 0.0, 'tokens_per_sec': 0.0})}\n\n"
            return

        sys_prompt, user_prompt = _build_prompts(message, decision, mem_block)
        try:
            for ev in chat_stream_responder(model, sys_prompt, user_prompt):
                yield f"data: {json.dumps(ev)}\n\n"
        except Exception as exc:  # noqa: BLE001
            yield f"data: {json.dumps({'type': 'error', 'error': f'Model backend error ({model}): {exc}'})}\n\n"

    return Response(stream_with_context(_sse()), mimetype="text/event-stream")


def main() -> None:
    host = os.environ.get("MONITOR_HOST", "127.0.0.1")
    port = int(os.environ.get("MONITOR_PORT", "5050"))
    app.run(host=host, port=port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
