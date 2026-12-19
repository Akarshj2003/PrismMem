"""Tests for the Flask Agent Chat, Streaming, Model Load/Unload, and Document Upload interface."""

import io
import json

from edge_mcp_memory import monitor_server


def test_chat_upload_route_and_reset(monkeypatch) -> None:
    def _mock_responder(model: str, system_prompt: str, user_prompt: str):
        return {
            "reply": f"Mock[{model}] saw prompt.",
            "prompt_tokens": 90,
            "eval_count": 10,
            "latency_ms": 12.0,
            "ms_per_token": 1.2,
            "tokens_per_sec": 833.3,
        }

    def _mock_stream(model: str, system_prompt: str, user_prompt: str):
        yield {"type": "token", "delta": "Hello "}
        yield {"type": "token", "delta": "world!"}
        yield {
            "type": "done",
            "prompt_tokens": 80,
            "eval_count": 2,
            "latency_ms": 20.0,
            "ttft_ms": 5.0,
            "ms_per_token": 10.0,
            "tokens_per_sec": 100.0,
        }

    monkeypatch.setattr(monitor_server, "chat_responder", _mock_responder)
    monkeypatch.setattr(monitor_server, "chat_stream_responder", _mock_stream)
    client = monitor_server.app.test_client()

    assert client.post("/api/chat/reset", json={}).status_code == 200
    assert client.get("/chat").status_code == 200

    upload_resp = client.post(
        "/api/chat/upload",
        data={
            "file": (
                io.BytesIO(b"All work bug tickets must be logged in Linear. Staging uses port 8443."),
                "notes.txt",
            )
        },
        content_type="multipart/form-data",
    )
    assert upload_resp.status_code == 200
    assert upload_resp.get_json()["chunks_stored"] == 1

    state = client.get("/api/chat/state").get_json()
    assert state["active_memories"] >= 1

    send_tool = client.post(
        "/api/chat/send",
        json={"message": "Create a bug ticket for the login crash.", "model": "qwen3.5:4b"},
    )
    assert send_tool.status_code == 200
    payload = send_tool.get_json()
    assert payload["selected_tools"][0] == "linear_create_issue"
    assert len(payload["memory_hits"]) >= 1

    stream_resp = client.post(
        "/api/chat/stream",
        json={"message": "Summarize the uploaded document.", "model": "qwen3.5:4b"},
    )
    assert stream_resp.status_code == 200
    frames = [
        json.loads(line[6:])
        for line in stream_resp.get_data(as_text=True).splitlines()
        if line.startswith("data: ")
    ]
    assert any(f["type"] == "meta" for f in frames)
    assert any(f["type"] == "token" and f["delta"] == "Hello " for f in frames)
    done_ev = [f for f in frames if f["type"] == "done"][0]
    assert done_ev["ms_per_token"] == 10.0

    send_write = client.post(
        "/api/chat/send",
        json={"message": "Remember that I prefer dark mode in my editor."},
    )
    assert send_write.status_code == 200
    assert "Saved to local MCP memory" in send_write.get_json()["reply"]

    assert client.post("/api/chat/reset", json={}).status_code == 200
