"""UI helpers: parse real and fake logs without launching Streamlit."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from gene_agent.ui import (
    belief_edges,
    close_figures,
    experiment_overlay,
    graph_edges,
    headline,
    intervention_bars,
    learned_pairs,
    list_run_logs,
    load_log,
    parse_baseline,
    parse_posterior,
    prepare_view,
    render_figures,
    split_records,
)

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
REAL_CANDIDATES = [
    RUNS / "20261218-135525.jsonl",
    RUNS / "eval-1.jsonl",
    RUNS / "eval-2.jsonl",
    RUNS / "eval-5.jsonl",
    RUNS / "eval-7.jsonl",
    RUNS / "20261218-130352.jsonl",
]


def _load_fake_log_module():
    spec = importlib.util.spec_from_file_location("fake_log", ROOT / "scripts" / "fake_log.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _first_existing_real_log() -> Path:
    for path in REAL_CANDIDATES:
        if path.is_file():
            return path
    logs = list_run_logs(RUNS)
    if logs:
        return logs[0]
    pytest.skip("no real logs in runs/")


def _exercise(records: list[dict]) -> dict:
    view = prepare_view(records)
    figs = render_figures(view)
    close_figures(figs)
    # Scrub every step so a missing posterior or empty graph cannot hide.
    parts = split_records(records)
    for i in range(max(1, len(parts["steps"]))):
        v = prepare_view(records, step_index=i)
        f = render_figures(v)
        close_figures(f)
    return view


def test_list_logs_newest_first():
    logs = list_run_logs(RUNS)
    if len(logs) >= 2:
        assert logs[0].stat().st_mtime >= logs[1].stat().st_mtime


def test_newest_log_is_the_one_auto_refresh_follows(tmp_path: Path):
    older = tmp_path / "old.jsonl"
    newer = tmp_path / "replay-new.jsonl"
    older.write_text('{"kind": "run_start"}\n', encoding="utf-8")
    newer.write_text('{"kind": "run_start"}\n', encoding="utf-8")
    # Ensure the replay file is strictly newer even on coarse filesystem clocks.
    newer.touch()
    logs = list_run_logs(tmp_path)
    assert logs[0].name == "replay-new.jsonl"


def test_real_log_prepares_and_draws():
    path = _first_existing_real_log()
    records = load_log(path)
    assert records, f"empty log {path}"
    view = _exercise(records)
    head = view["headline"]
    assert head["held"] in {"yes", "no", "unknown", "pending"}
    assert head["credits_budget"] == 20
    # Real logs currently omit true_edges; the graph must still render.
    assert view["graph"]["truth_available"] in {True, False}
    bars = intervention_bars(split_records(records)["steps"], split_records(records)["start"])
    if any(s.get("action") == "apply_intervention" for s in split_records(records)["steps"]):
        assert bars["present"] is True
        assert bars["before"] is not None and len(bars["before"]) == 12


def test_old_log_with_null_posterior_does_not_crash():
    path = RUNS / "20261218-130352.jsonl"
    if not path.is_file():
        pytest.skip("old log missing")
    records = load_log(path)
    view = _exercise(records)
    assert view["headline"]["held"] == "unknown"
    assert view["graph"]["posterior_available"] is False
    assert parse_posterior(None) is None


def test_fake_log_with_truth_baseline_and_intervention(tmp_path: Path):
    fake = _load_fake_log_module()
    out = tmp_path / "fake.jsonl"
    fake.write_fake_log(path=out, live=False)
    records = load_log(out)
    parts = split_records(records)
    assert parts["start"].get("true_edges")
    assert parts["start"].get("baseline")
    assert parts["end"] is not None
    view = _exercise(records)
    assert view["graph"]["truth_available"] is True
    kinds = {e["kind"] for e in view["graph"]["edges"]}
    assert "correct" in kinds or "missed" in kinds or "wrong" in kinds
    assert view["headline"]["held"] == "yes"
    assert view["bars"]["present"] is True
    assert len(view["bars"]["released_after"]) == 12
    # Dense posterior written by the fake log.
    P = parse_posterior(parts["steps"][-1]["edge_posterior"])
    assert P is not None and P.shape == (12, 12, 3)


def test_compact_posterior_and_legacy_baseline():
    rows = [[0, 1, 0.02, 0.96, 0.02], [1, 0, 0.02, 0.96, 0.02]]
    P = parse_posterior(rows)
    assert P is not None
    assert P[0, 1, 1] == pytest.approx(0.96)
    graph = graph_edges(rows, true_edges=[[0, 1, -1], [1, 0, -1]])
    assert graph["truth_available"] is True
    assert any(e["kind"] == "correct" for e in graph["edges"])

    legacy = parse_baseline([[0, 0.0], [4, 0.2], [8, 0.3]])
    assert legacy["credits"] == [0.0, 4.0, 8.0]
    assert legacy["f1_decision"] == []
    both = parse_baseline([[0, 0.0, 0.0], [4, 0.2, 0.3]])
    assert both["f1_decision"] == [0.0, 0.3]


def test_single_step_log_prepares():
    records = [
        {"kind": "run_start", "credits": 20, "nodes": [f"g{i}" for i in range(12)]},
        {"kind": "step", "step": 1, "action": "list_nodes", "credits_left": 20, "cost": 0},
    ]
    view = prepare_view(records, step_index=0)
    figs = render_figures(view)
    close_figures(figs)
    assert view["headline"]["held"] == "pending"
    assert len(view["steps"]) == 1


def test_missing_fields_never_crash():
    records = [
        {"kind": "run_start", "run_id": "bare"},
        {"kind": "step", "step": 1, "action": "list_nodes"},
        {"kind": "run_end"},
    ]
    view = _exercise(records)
    assert view["headline"]["held"] == "unknown"
    assert view["graph"]["truth_available"] is False
    assert view["bars"]["present"] is False

    empty = prepare_view([])
    figs = render_figures(empty)
    close_figures(figs)
    assert headline([])["held"] == "unknown"

    refused = [
        {"kind": "run_start", "credits": 20},
        {"kind": "step", "step": 1, "action": "apply_intervention",
         "result": "Not enough credits. Remaining: 1", "credits_left": 1, "cost": 0},
    ]
    view = prepare_view(refused)
    assert view["headline"]["held"] == "pending"
    assert view["bars"]["present"] is False

    report_step = [
        {"kind": "run_start", "credits": 20},
        {"kind": "step", "step": 1, "action": "write_report",
         "args": {"summary": "clamp_zero(g3) held after release."},
         "reasoning": "", "result": {"ok": True, "credits_left": 8}},
    ]
    view = prepare_view(report_step)
    assert view["reasoning"][0]["reasoning"] == "clamp_zero(g3) held after release."
    assert view["headline"]["held"] == "pending"
    assert view["headline"]["report"] == "clamp_zero(g3) held after release."


def test_truncated_last_line_is_skipped(tmp_path: Path):
    path = tmp_path / "partial.jsonl"
    path.write_text(
        '{"kind": "run_start", "credits": 20}\n{"kind": "step", "step": 1, "action": "measure"\n',
        encoding="utf-8",
    )
    records = load_log(path)
    assert len(records) == 1
    view = prepare_view(records)
    figs = render_figures(view)
    close_figures(figs)


def test_importing_ui_does_not_need_streamlit_session():
    from gene_agent import ui
    assert hasattr(ui, "prepare_view")
    assert len(ui.layout_positions()) == 12


def test_belief_view_hides_confident_absences_and_uses_sign_colors():
    P = [[[0.0, 0.0, 1.0] for _ in range(12)] for _ in range(12)]
    P[0][2] = [0.9, 0.05, 0.05]   # g2 activates g0
    P[1][3] = [0.05, 0.9, 0.05]   # g3 represses g1
    P[4][5] = [0.1, 0.1, 0.8]     # confident absence, hidden
    graph = belief_edges(P)
    kinds = {(e["i"], e["j"], e["sign"], e["color"]) for e in graph["edges"]}
    assert (0, 2, 1, "#4c78a8") in kinds
    assert (1, 3, -1, "#e67e22") in kinds
    assert not any(e["i"] == 4 and e["j"] == 5 for e in graph["edges"])
    assert all(e["color"] not in {"#2ca02c", "#d62728"} for e in graph["edges"])


def test_overlay_marks_clamp_moves_and_learned_edges():
    names = [f"g{i}" for i in range(12)]
    before = [3.0, 0.2, 1.0, 1.0, 2.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    after = [0.4, 3.1, 1.0, 1.0, 2.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    P0 = [[[0.1, 0.1, 0.8] for _ in range(12)] for _ in range(12)]
    P1 = [[[0.1, 0.1, 0.8] for _ in range(12)] for _ in range(12)]
    P1[0][6] = [0.05, 0.9, 0.05]
    steps = [
        {"step": 1, "action": "measure_steady_state", "cost": 1,
         "result": {"values": dict(zip(names, before))}, "edge_posterior": P0},
        {"step": 2, "action": "clamp_zero", "args": {"node": "g6"}, "cost": 2,
         "reasoning": "g6 may drive g0",
         "result": {"values": dict(zip(names, after))}, "edge_posterior": P1},
    ]
    overlay = experiment_overlay(steps, 1, names)
    assert overlay["clamps"] == [(6, "zero")]
    assert overlay["moved"][0] == -1 and overlay["moved"][1] == 1
    assert (0, 6) in overlay["learned"]
    assert "clamp_zero(g6)" in overlay["caption"]
    assert learned_pairs(P1, P0) == {(0, 6)}
    view = prepare_view([
        {"kind": "run_start", "nodes": names, "credits": 20},
        *[{"kind": "step", **s} for s in steps],
    ], step_index=1)
    figs = render_figures(view)
    close_figures(figs)
