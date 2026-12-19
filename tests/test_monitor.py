"""Unit tests for hardware stability assessment and Flask monitoring endpoints."""

from edge_mcp_memory.monitor_server import app
from edge_mcp_memory.system_metrics import GpuSnapshot, analyze_stability


def test_stability_levels() -> None:
    safe = analyze_stability(
        cpu_pct=25.0,
        ram_pct=50.0,
        ram_available_gb=12.0,
        gpu=GpuSnapshot(available=True, name="RTX 3050", vram_used_mb=1500, vram_total_mb=4096, vram_pct=36.6, temperature_c=55.0),
    )
    assert safe.status == "SAFE"
    assert safe.safe_to_evaluate is True

    critical = analyze_stability(
        cpu_pct=96.0,
        ram_pct=94.0,
        ram_available_gb=0.8,
        gpu=GpuSnapshot(available=True, name="RTX 3050", vram_used_mb=3900, vram_total_mb=4096, vram_pct=95.2, temperature_c=88.0),
    )
    assert critical.status == "CRITICAL"
    assert critical.safe_to_evaluate is False
    assert critical.crash_risk_score >= 50


def test_monitor_endpoints() -> None:
    client = app.test_client()
    home = client.get("/")
    assert home.status_code == 200
    assert b"Chart" in home.data

    metrics = client.get("/api/metrics")
    assert metrics.status_code == 200
    payload = metrics.get_json()
    assert "cpu" in payload and "ram" in payload and "gpu" in payload and "stability" in payload
