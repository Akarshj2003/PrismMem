"""Capture Chrome headless PNG evidence screenshots of benchmark reports and live UIs."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
from pathlib import Path

CHROME_CANDIDATES = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
)


def _find_browser() -> str:
    for path in CHROME_CANDIDATES:
        if Path(path).exists():
            return path
    raise FileNotFoundError("Could not find Chrome or Edge binary for screenshot capture.")


def capture_screenshot(url: str, output_path: Path, *, width: int = 1400, height: int = 1050) -> Path:
    browser = _find_browser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    profile_dir = Path(tempfile.mkdtemp(prefix="edge_mcp_shot_"))
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-first-run",
        "--no-default-browser-check",
        f"--user-data-dir={profile_dir}",
        f"--window-size={width},{height}",
        f"--screenshot={output_path.resolve()}",
        url,
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 12.0
        while time.monotonic() < deadline:
            if output_path.exists() and output_path.stat().st_size > 1000:
                time.sleep(0.5)
                break
            if proc.poll() is not None:
                break
            time.sleep(0.25)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        shutil.rmtree(profile_dir, ignore_errors=True)

    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Failed to capture screenshot for {url}")
    return output_path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    evidence_dir = root / "results" / "evidence"
    targets = [
        ((root / "results" / "qwen35_4b_eval.html").resolve().as_uri(), evidence_dir / "qwen35_4b_eval.png"),
        ("http://127.0.0.1:5050/", evidence_dir / "live_monitor.png"),
        ("http://127.0.0.1:5050/chat", evidence_dir / "agent_chat_ui.png"),
    ]
    for url, out in targets:
        saved = capture_screenshot(url, out)
        print(f"Saved: {saved} ({saved.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
