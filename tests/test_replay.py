"""Replay writes a recorded log out one record at a time, changing only t."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _replay():
    spec = importlib.util.spec_from_file_location("replay", ROOT / "scripts" / "replay.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.replay


def test_replay_keeps_fields_and_rewrites_t(tmp_path: Path):
    src = tmp_path / "src.jsonl"
    records = [
        {"t": 1.0, "kind": "run_start", "seed": 3, "credits": 20},
        {"t": 2.0, "kind": "step", "step": 1, "action": "measure_steady_state", "cost": 1},
        {"t": 3.0, "kind": "run_end", "stop": "done", "seconds": 4.0},
    ]
    src.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    dest = tmp_path / "replay.jsonl"
    pauses: list[float] = []
    _replay()(src, dest, interval=2.0, sleep=pauses.append)

    out = [json.loads(line) for line in dest.read_text(encoding="utf-8").splitlines()]
    assert len(out) == 3
    assert pauses == [2.0, 2.0]
    for before, after in zip(records, out):
        assert after["kind"] == before["kind"]
        stripped_before = {k: v for k, v in before.items() if k != "t"}
        stripped_after = {k: v for k, v in after.items() if k != "t"}
        assert stripped_after == stripped_before
        assert after["t"] != before["t"]
