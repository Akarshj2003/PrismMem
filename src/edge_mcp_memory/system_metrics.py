"""System hardware telemetry collector and crash-risk analyzer for local Edge AI evaluation."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import psutil

_VRAM_PID_CACHE: tuple[float, dict[int, float]] = (0.0, {})
_PID_COUNTER_RE = re.compile(r"pid_(\d+)_")


@dataclass(slots=True)
class GpuSnapshot:
    available: bool
    name: str = "Unavailable"
    utilization_pct: float = 0.0
    vram_used_mb: float = 0.0
    vram_total_mb: float = 0.0
    vram_pct: float = 0.0
    temperature_c: float | None = None
    power_w: float | None = None


@dataclass(slots=True)
class StabilityAssessment:
    status: str  # SAFE | WARNING | CRITICAL
    crash_risk_score: int  # 0..100
    safe_to_evaluate: bool
    reasons: list[str] = field(default_factory=list)
    recommendation: str = "Hardware headroom looks healthy for local SLM evaluation."


def _read_nvidia_gpu() -> GpuSnapshot:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return GpuSnapshot(available=False)

    if proc.returncode != 0 or not proc.stdout.strip():
        return GpuSnapshot(available=False)

    first_line = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) < 4:
        return GpuSnapshot(available=False)

    def _to_float(val: str) -> float | None:
        try:
            return float(val)
        except ValueError:
            return None

    util = _to_float(parts[1]) or 0.0
    used = _to_float(parts[2]) or 0.0
    total = _to_float(parts[3]) or 0.0
    temp = _to_float(parts[4]) if len(parts) > 4 else None
    power = _to_float(parts[5]) if len(parts) > 5 else None
    vram_pct = round((used / total) * 100.0, 1) if total > 0 else 0.0

    return GpuSnapshot(
        available=True,
        name=parts[0],
        utilization_pct=round(util, 1),
        vram_used_mb=round(used, 1),
        vram_total_mb=round(total, 1),
        vram_pct=vram_pct,
        temperature_c=temp,
        power_w=power,
    )


def _read_windows_vram_by_pid(ttl_seconds: float = 2.5) -> dict[int, float]:
    """Read dedicated GPU VRAM (MB) per PID via Windows GPU Process Memory counters."""
    global _VRAM_PID_CACHE
    now = time.monotonic()
    cached_at, cached_map = _VRAM_PID_CACHE
    if now - cached_at < ttl_seconds:
        return cached_map

    if sys.platform != "win32":
        return {}

    cmd = (
        "Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue "
        "| Select-Object -ExpandProperty CounterSamples "
        "| Where-Object { $_.CookedValue -gt 0 } "
        "| ForEach-Object { \"$($_.InstanceName)|$([math]::Round($_.CookedValue/1MB,1))\" }"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", cmd],
            capture_output=True,
            text=True,
            timeout=2.5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return cached_map

    if proc.returncode != 0:
        return cached_map

    vram_by_pid: dict[int, float] = {}
    for line in proc.stdout.splitlines():
        if "|" not in line:
            continue
        inst, val_str = line.strip().split("|", 1)
        match = _PID_COUNTER_RE.search(inst)
        if not match:
            continue
        try:
            pid = int(match.group(1))
            mb = float(val_str)
        except ValueError:
            continue
        vram_by_pid[pid] = round(vram_by_pid.get(pid, 0.0) + mb, 1)

    _VRAM_PID_CACHE = (now, vram_by_pid)
    return vram_by_pid


def _read_gpu_processes(vram_by_pid: dict[int, float]) -> list[dict[str, Any]]:
    """Parse active graphics/compute processes attached to the NVIDIA GPU via nvidia-smi."""
    try:
        proc = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []

    if proc.returncode != 0 or not proc.stdout:
        return []

    processes: list[dict[str, Any]] = []
    in_proc_section = False
    for line in proc.stdout.splitlines():
        if "Processes:" in line:
            in_proc_section = True
            continue
        if not in_proc_section:
            continue
        stripped = line.strip()
        if not stripped.startswith("|") or "Process name" in stripped or "GPU Memory" in stripped:
            continue
        if "No running processes found" in stripped:
            break
        parts = stripped.strip("|").split()
        if len(parts) >= 6 and parts[3].isdigit():
            pid = int(parts[3])
            raw_mem = parts[-1]
            win_mb = vram_by_pid.get(pid)
            gpu_mem = f"{win_mb:.1f} MB" if win_mb is not None else raw_mem
            processes.append(
                {
                    "pid": pid,
                    "type": parts[4],
                    "name": parts[5],
                    "gpu_mem": gpu_mem,
                    "vram_mb": win_mb or 0.0,
                }
            )
    return processes


def _top_processes(limit: int = 20, vram_by_pid: dict[int, float] | None = None) -> list[dict[str, Any]]:
    vram_lookup = vram_by_pid or {}
    grouped: dict[str, dict[str, Any]] = {}
    for proc in psutil.process_iter(["pid", "name", "memory_info"]):
        try:
            info = proc.info
            pid = int(info.get("pid") or 0)
            name = info.get("name") or "unknown"
            mem_info = info.get("memory_info")
            rss_mb = (mem_info.rss / (1024 * 1024)) if mem_info else 0.0
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

        entry = grouped.setdefault(
            name, {"name": name, "count": 0, "ram_mb": 0.0, "vram_mb": 0.0, "pids": []}
        )
        entry["count"] += 1
        entry["ram_mb"] += rss_mb
        entry["vram_mb"] += vram_lookup.get(pid, 0.0)
        if len(entry["pids"]) < 5:
            entry["pids"].append(pid)

    ranked = sorted(grouped.values(), key=lambda x: x["ram_mb"], reverse=True)[:limit]
    for item in ranked:
        item["ram_mb"] = round(item["ram_mb"], 1)
        item["vram_mb"] = round(item["vram_mb"], 1)
    return ranked


def analyze_stability(
    *,
    cpu_pct: float,
    ram_pct: float,
    ram_available_gb: float,
    gpu: GpuSnapshot,
) -> StabilityAssessment:
    """Assess system OOM / freeze / thermal crash risk during local SLM runs."""
    score = 0
    reasons: list[str] = []

    if gpu.available:
        if gpu.vram_pct >= 92.0:
            score += 50
            reasons.append(f"GPU VRAM critical ({gpu.vram_used_mb:.0f}/{gpu.vram_total_mb:.0f} MiB, {gpu.vram_pct}%).")
        elif gpu.vram_pct >= 80.0:
            score += 25
            reasons.append(f"GPU VRAM elevated ({gpu.vram_pct}% used).")

        if gpu.temperature_c is not None:
            if gpu.temperature_c >= 87.0:
                score += 30
                reasons.append(f"GPU temperature high ({gpu.temperature_c:.0f} C).")
            elif gpu.temperature_c >= 80.0:
                score += 12
                reasons.append(f"GPU warming up ({gpu.temperature_c:.0f} C).")

    if ram_pct >= 92.0 or ram_available_gb < 1.2:
        score += 45
        reasons.append(f"System RAM critical ({ram_pct}% used, {ram_available_gb:.2f} GB free).")
    elif ram_pct >= 82.0 or ram_available_gb < 2.5:
        score += 20
        reasons.append(f"System RAM pressure ({ram_pct}% used, {ram_available_gb:.2f} GB free).")

    if cpu_pct >= 95.0:
        score += 15
        reasons.append(f"CPU saturated ({cpu_pct:.1f}%).")

    score = min(100, score)
    if score >= 50:
        return StabilityAssessment(
            status="CRITICAL",
            crash_risk_score=score,
            safe_to_evaluate=False,
            reasons=reasons,
            recommendation="Pause model evaluation and close heavy background apps to avoid OOM crash.",
        )
    if score >= 25:
        return StabilityAssessment(
            status="WARNING",
            crash_risk_score=score,
            safe_to_evaluate=True,
            reasons=reasons,
            recommendation="Headroom is tight; keep context <= 1024 tokens and avoid launching extra apps.",
        )
    return StabilityAssessment(
        status="SAFE",
        crash_risk_score=score,
        safe_to_evaluate=True,
        reasons=reasons or ["CPU, RAM, and GPU headroom are within safe limits."],
        recommendation="Safe to run 1.5B-4B Q4 local SLM evaluation.",
    )


def collect_metrics(top_process_limit: int = 20) -> dict[str, Any]:
    """Collect a full hardware telemetry snapshot plus stability assessment."""
    vm = psutil.virtual_memory()
    try:
        swap_pct = round(psutil.swap_memory().percent, 1)
    except (RuntimeError, OSError):
        swap_pct = 0.0
    cpu_pct = round(psutil.cpu_percent(interval=None), 1)
    gpu = _read_nvidia_gpu()
    vram_by_pid = _read_windows_vram_by_pid() if gpu.available else {}
    ram_avail_gb = round(vm.available / (1024 ** 3), 2)

    stability = analyze_stability(
        cpu_pct=cpu_pct,
        ram_pct=round(vm.percent, 1),
        ram_available_gb=ram_avail_gb,
        gpu=gpu,
    )

    return {
        "timestamp": time.time(),
        "cpu": {
            "percent": cpu_pct,
            "cores_logical": psutil.cpu_count(logical=True) or 1,
        },
        "ram": {
            "used_gb": round(vm.used / (1024 ** 3), 2),
            "available_gb": ram_avail_gb,
            "total_gb": round(vm.total / (1024 ** 3), 2),
            "percent": round(vm.percent, 1),
            "swap_percent": swap_pct,
        },
        "gpu": asdict(gpu),
        "gpu_processes": _read_gpu_processes(vram_by_pid) if gpu.available else [],
        "stability": asdict(stability),
        "top_processes": _top_processes(limit=top_process_limit, vram_by_pid=vram_by_pid),
    }
