"""Structured event log: one record per agent tool call. The UI renders only from this.

Written as JSON Lines, flushed after every record, so a crashed or interrupted run still
leaves a replayable log (it is also the backup video and the fallback if the UI is cut).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

RUNS_DIR = Path("runs")

# Fields every step record carries. Fields not yet computed are logged as None.
STEP_FIELDS = (
    "step", "action", "args", "cost", "credits_left", "reasoning",
    "edge_posterior", "f1_global", "f1_decision", "phase", "result", "turn",
)


class EventLog:
    def __init__(self, path: Path | str | None = None, run_id: str | None = None):
        self.run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
        self.path = Path(path) if path else RUNS_DIR / f"{self.run_id}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")
        self.records: list[dict[str, Any]] = []

    def _write(self, record: dict[str, Any]) -> dict[str, Any]:
        record = {"t": round(time.time(), 3), **record}
        self.records.append(record)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=_jsonable) + "\n")
        return record

    def start(self, **meta: Any) -> dict[str, Any]:
        """First record of a run: seed, model, budget, target nodes."""
        return self._write({"kind": "run_start", "run_id": self.run_id, **meta})

    def step(self, **fields: Any) -> dict[str, Any]:
        """One agent tool call. Unknown fields are rejected so the schema stays stable."""
        unknown = set(fields) - set(STEP_FIELDS)
        if unknown:
            raise ValueError(f"unknown log fields: {sorted(unknown)}")
        record = {"kind": "step", **{k: fields.get(k) for k in STEP_FIELDS}}
        return self._write(record)

    def note(self, **fields: Any) -> dict[str, Any]:
        """Turns with no tool call (final message, turn cap hit, API refusal)."""
        return self._write({"kind": "note", **fields})

    def end(self, **summary: Any) -> dict[str, Any]:
        return self._write({"kind": "run_end", **summary})

    @property
    def steps(self) -> list[dict[str, Any]]:
        return [r for r in self.records if r["kind"] == "step"]


def read_log(path: Path | str) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def latest_log(runs_dir: Path | str = RUNS_DIR) -> Path | None:
    logs = sorted(Path(runs_dir).glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
    return logs[-1] if logs else None


def _jsonable(obj: Any) -> Any:
    """numpy arrays and scalars -> plain Python, so tools can log what they return."""
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")
