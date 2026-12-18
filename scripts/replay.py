"""Replay a recorded event log as if it were a live run.

    uv run python scripts/replay.py runs/review-seed3.jsonl --interval 2

Writes runs/replay-<timestamp>.jsonl one record at a time, so the Streamlit UI
(auto-refresh, newest log) plays it exactly like a live run. Every field is kept
unchanged except `t`, which is stamped at write time. This is the on-stage fallback
if the venue Wi-Fi or the API fails.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def replay(
    source: Path,
    dest: Path,
    interval: float = 2.0,
    sleep=time.sleep,
) -> Path:
    """Copy `source` into `dest`, one JSON record per line, pausing between records."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("", encoding="utf-8")
    text = source.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.strip()]
    for i, line in enumerate(lines):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        record["t"] = round(time.time(), 3)
        with dest.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
            f.flush()
        if interval > 0 and i < len(lines) - 1:
            sleep(interval)
    return dest


def main(argv: list[str] | None = None) -> Path:
    p = argparse.ArgumentParser(description="Replay a recorded run into a new live-looking log.")
    p.add_argument("log", type=Path, help="Recorded JSONL log to replay.")
    p.add_argument("--interval", type=float, default=2.0,
                   help="Seconds between records (default 2).")
    p.add_argument("--out", type=Path, default=None,
                   help="Output path. Default: runs/replay-<timestamp>.jsonl")
    a = p.parse_args(argv)
    if not a.log.is_file():
        raise SystemExit(f"log not found: {a.log}")
    dest = a.out or (ROOT / "runs" / f"replay-{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    print(f"replaying {a.log} -> {dest}  interval={a.interval:g}s", flush=True)
    replay(a.log, dest, interval=a.interval)
    print(f"replay finished: {dest}", flush=True)
    return dest


if __name__ == "__main__":
    main()
