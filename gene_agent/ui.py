"""Streamlit renderer over the event log. The UI reads only JSONL records.

Helpers below parse logs and prepare panel data so tests can exercise them without
starting Streamlit. `edge_posterior` may be None, a dense (n, n, 3) array, or the
compact rows [[i, j, p_act, p_rep, p_none], ...] from the build-plan log sketch.
"""

from __future__ import annotations

import html
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from gene_agent.sim import SIGMA

N_NODES = 12
BUDGET = 20
SIGNS = np.array([1, -1, 0])  # posterior channel order: p_act, p_rep, p_none
TARGET_IDX = (0, 1)
RUNS_DIR = Path("runs")

COLOR_CORRECT = "#2ca02c"
COLOR_WRONG = "#d62728"
COLOR_MISSED = "#9e9e9e"
COLOR_NEUTRAL = "#4c78a8"
COLOR_TARGET = "#f2c14e"
COLOR_NODE = "#d9d9d9"
COLOR_ACT = "#4c78a8"   # belief view: activation. Not green/red, those mean right/wrong.
COLOR_REP = "#e67e22"   # belief view: repression


def list_run_logs(runs_dir: Path | str = RUNS_DIR) -> list[Path]:
    """JSONL logs in `runs/`, newest first. Missing directory -> empty list."""
    root = Path(runs_dir)
    if not root.is_dir():
        return []
    logs = [p for p in root.glob("*.jsonl") if p.is_file()]
    logs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return logs


def load_log(path: Path | str) -> list[dict[str, Any]]:
    """Read JSONL, skipping blank lines and a truncated last line from a live write."""
    records: list[dict[str, Any]] = []
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return records
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict):
            records.append(rec)
    return records


def split_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Pull run_start / steps / run_end out of a mixed record list. Never crashes."""
    start: dict[str, Any] | None = None
    end: dict[str, Any] | None = None
    notes: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    for rec in records:
        kind = rec.get("kind")
        if kind == "run_start" and start is None:
            start = rec
        elif kind == "run_end":
            end = rec
        elif kind == "note":
            notes.append(rec)
        elif kind == "step" or (kind is None and "action" in rec):
            steps.append(rec)
    return {"start": start or {}, "end": end, "notes": notes, "steps": steps}


def node_names(start: dict[str, Any], n: int = N_NODES) -> list[str]:
    names = start.get("nodes")
    if isinstance(names, list) and len(names) >= n:
        return [str(x) for x in names[:n]]
    return [f"g{i}" for i in range(n)]


def budget_of(start: dict[str, Any]) -> int:
    credits = start.get("credits")
    try:
        return int(credits)
    except (TypeError, ValueError):
        return BUDGET


def parse_posterior(raw: Any, n: int = N_NODES) -> np.ndarray | None:
    """Return (n, n, 3) posterior, or None if missing / unreadable.

    Accepted shapes:
    - None
    - dense nested lists / array with shape (n, n, 3)
    - compact rows [[i, j, p_act, p_rep, p_none], ...]
    """
    if raw is None:
        return None
    try:
        arr = np.asarray(raw, dtype=float)
    except (TypeError, ValueError):
        return None
    if arr.shape == (n, n, 3):
        return arr
    try:
        rows = np.asarray(raw, dtype=float).reshape(-1, 5)
    except (TypeError, ValueError):
        return None
    P = np.zeros((n, n, 3), dtype=float)
    P[:, :, 2] = 1.0
    for i_f, j_f, p_act, p_rep, p_none in rows:
        i, j = int(i_f), int(j_f)
        if 0 <= i < n and 0 <= j < n:
            P[i, j] = (p_act, p_rep, p_none)
    return P


def most_likely_network(P: np.ndarray) -> np.ndarray:
    """Argmax signed network. W[i, j] = effect of j on i, in {-1, 0, +1}."""
    W = SIGNS[np.asarray(P).argmax(-1)].astype(int)
    np.fill_diagonal(W, 0)
    return W


def parse_true_edges(raw: Any, n: int = N_NODES) -> np.ndarray | None:
    """[[i, j, sign], ...] -> W, or None when truth is absent."""
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)):
        return None
    W = np.zeros((n, n), dtype=int)
    parsed = False
    for item in raw:
        try:
            if isinstance(item, dict):
                i, j, sign = item.get("i"), item.get("j"), item.get("sign")
            else:
                i, j, sign = item[0], item[1], item[2]
            ii, jj, ss = int(i), int(j), int(sign)
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        if 0 <= ii < n and 0 <= jj < n and ii != jj:
            W[ii, jj] = 0 if ss == 0 else (1 if ss > 0 else -1)
            parsed = True
    return W if parsed or raw == [] else None


def _channel(sign: int) -> int:
    if sign > 0:
        return 0
    if sign < 0:
        return 1
    return 2


def _opacity(P: np.ndarray | None, i: int, j: int, sign: int) -> float:
    if P is None:
        return 1.0
    try:
        p = float(P[i, j, _channel(sign)])
    except (TypeError, ValueError, IndexError):
        return 1.0
    if not np.isfinite(p):
        return 1.0
    return float(min(1.0, max(0.05, p)))


def graph_edges(
    posterior: Any,
    true_edges: Any = None,
    n: int = N_NODES,
) -> dict[str, Any]:
    """Edges to draw for one step.

    With truth: green = inferred matches, red = wrong inferred, gray = true missed.
    Without truth: inferred edges only, neutral color.
    Opacity is the posterior mass of the drawn sign, or 1.0 when posterior is None.
    """
    P = parse_posterior(posterior, n)
    W_true = parse_true_edges(true_edges, n)
    truth_available = W_true is not None
    W_est = most_likely_network(P) if P is not None else np.zeros((n, n), dtype=int)
    edges: list[dict[str, Any]] = []

    if truth_available:
        assert W_true is not None
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                inferred = int(W_est[i, j]) if P is not None else 0
                truth = int(W_true[i, j])
                if inferred != 0 and inferred == truth:
                    color, sign, kind = COLOR_CORRECT, inferred, "correct"
                elif inferred != 0:
                    color, sign, kind = COLOR_WRONG, inferred, "wrong"
                elif truth != 0:
                    color, sign, kind = COLOR_MISSED, truth, "missed"
                else:
                    continue
                edges.append({
                    "i": i, "j": j, "sign": sign, "color": color, "kind": kind,
                    "opacity": _opacity(P, i, j, sign),
                })
    elif P is not None:
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                inferred = int(W_est[i, j])
                if inferred == 0:
                    continue
                edges.append({
                    "i": i, "j": j, "sign": inferred, "color": COLOR_NEUTRAL,
                    "kind": "inferred", "opacity": _opacity(P, i, j, inferred),
                })

    return {
        "edges": edges,
        "truth_available": truth_available,
        "posterior_available": P is not None,
        "n": n,
        "view": "graded",
    }


def belief_edges(posterior: Any, n: int = N_NODES) -> dict[str, Any]:
    """Agent's own most-likely edges. Blue = activation, orange = repression.

    Edges with P(none) > 0.8 are hidden. Opacity is the posterior of the drawn sign.
    """
    P = parse_posterior(posterior, n)
    edges: list[dict[str, Any]] = []
    if P is not None:
        for i in range(n):
            for j in range(n):
                if i == j or float(P[i, j, 2]) > 0.8:
                    continue
                sign = int(SIGNS[int(np.argmax(P[i, j]))])
                if sign == 0:
                    continue
                edges.append({
                    "i": i, "j": j, "sign": sign,
                    "color": COLOR_ACT if sign > 0 else COLOR_REP,
                    "kind": "belief",
                    "opacity": _opacity(P, i, j, sign),
                })
    return {
        "edges": edges,
        "truth_available": False,
        "posterior_available": P is not None,
        "n": n,
        "view": "belief",
    }


def learned_pairs(posterior: Any, previous: Any, n: int = N_NODES) -> set[tuple[int, int]]:
    """Edges whose posterior moved by more than 0.2 on any hypothesis since the last step."""
    P = parse_posterior(posterior, n)
    prev = parse_posterior(previous, n)
    if P is None or prev is None:
        return set()
    out: set[tuple[int, int]] = set()
    for i in range(n):
        for j in range(n):
            if i != j and float(np.max(np.abs(P[i, j] - prev[i, j]))) > 0.2:
                out.add((i, j))
    return out


def _node_index(token: Any, names: list[str]) -> int | None:
    if isinstance(token, bool) or token is None:
        return None
    if isinstance(token, (int, np.integer)):
        i = int(token)
        return i if 0 <= i < len(names) else None
    text = str(token)
    if text in names:
        return names.index(text)
    if text.startswith("g") and text[1:].isdigit():
        i = int(text[1:])
        return i if 0 <= i < len(names) else None
    return None


def _clamp_pairs(raw: Any, names: list[str]) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    if not isinstance(raw, list):
        return out
    for item in raw:
        if not isinstance(item, dict):
            continue
        idx = _node_index(item.get("node"), names)
        mode = str(item.get("mode") or "")
        if idx is not None and mode in {"zero", "high"}:
            out.append((idx, mode))
    return out


def _baseline_before(steps: list[dict[str, Any]], step_index: int,
                     names: list[str]) -> np.ndarray | None:
    reads = []
    for step in steps[:step_index]:
        if step.get("action") != "measure_steady_state":
            continue
        result = step.get("result")
        if not isinstance(result, dict):
            continue
        vals = _as_signal_list(result.get("values"), names, len(names))
        if vals is not None:
            reads.append(vals)
    if not reads:
        return None
    return np.mean(np.asarray(reads, dtype=float), axis=0)


def _step_values(step: dict[str, Any], names: list[str]) -> list[float] | None:
    result = step.get("result")
    if not isinstance(result, dict):
        return None
    for key in ("values", "final_values", "released_after", "after"):
        vals = _as_signal_list(result.get(key), names, len(names))
        if vals is not None:
            return vals
    return None


def experiment_overlay(
    steps: list[dict[str, Any]],
    step_index: int,
    names: list[str],
) -> dict[str, Any]:
    """What this step is testing: clamps, moves, onset order, and the caption."""
    n = len(names)
    empty = {
        "clamps": [], "outlined": [], "moved": {}, "onset": {},
        "testing": [], "learned": set(), "caption": "", "detail": "",
    }
    if not steps or step_index < 0 or step_index >= len(steps):
        return empty
    step = steps[step_index]
    action = str(step.get("action") or "")
    args = step.get("args") if isinstance(step.get("args"), dict) else {}
    result = step.get("result") if isinstance(step.get("result"), dict) else {}
    clamps: list[tuple[int, str]] = []
    outlined: list[int] = []

    if action == "clamp_zero":
        idx = _node_index(args.get("node"), names)
        if idx is not None:
            clamps.append((idx, "zero"))
    elif action == "clamp_high":
        idx = _node_index(args.get("node"), names)
        if idx is not None:
            clamps.append((idx, "high"))
    elif action == "time_series":
        idx = _node_index(args.get("node"), names)
        mode = str(args.get("mode") or "zero")
        if idx is not None:
            clamps.append((idx, mode if mode in {"zero", "high"} else "zero"))
    elif action == "double":
        for node_key, mode_key in (("node_a", "mode_a"), ("node_b", "mode_b")):
            idx = _node_index(args.get(node_key), names)
            mode = str(args.get(mode_key) or "")
            if idx is not None and mode in {"zero", "high"}:
                clamps.append((idx, mode))
    elif action in {"simulate_intervention", "apply_intervention"}:
        clamps = _clamp_pairs(args.get("clamps"), names)
        outlined = [i for i, _ in clamps]
    elif action == "plan_intervention":
        top = result.get("top") if isinstance(result.get("top"), list) else []
        if top and isinstance(top[0], dict):
            outlined = [i for i, _ in _clamp_pairs(top[0].get("clamps"), names)]

    testing: list[tuple[int, int]] = []
    P = parse_posterior(step.get("edge_posterior"), n)
    if P is not None:
        for src, _mode in clamps:
            for i in range(n):
                if i == src:
                    continue
                p_none = float(P[i, src, 2])
                if 0.2 <= p_none <= 0.8:
                    testing.append((i, src))  # i is regulated by src

    moved: dict[int, int] = {}
    baseline = _baseline_before(steps, step_index, names)
    values = _step_values(step, names)
    held = {i for i, _ in clamps}
    if baseline is not None and values is not None and action != "measure_steady_state":
        for i, (v, b) in enumerate(zip(values, baseline)):
            if i in held:
                continue
            delta = float(v) - float(b)
            if abs(delta) > 3 * SIGMA:
                moved[i] = 1 if delta > 0 else -1

    onset: dict[int, int] = {}
    if action == "time_series":
        order = result.get("response_order")
        if isinstance(order, list):
            rank = 1
            for name in order:
                idx = _node_index(name, names)
                if idx is None or idx in held:
                    continue
                onset[idx] = rank
                rank += 1

    prev = steps[step_index - 1].get("edge_posterior") if step_index > 0 else None
    learned = learned_pairs(step.get("edge_posterior"), prev, n)

    step_no = step.get("step", step_index + 1)
    cost = step.get("cost")
    cost_txt = "" if cost is None else f" · {cost} credits"
    arg_txt = _caption_args(action, args, result)
    caption = f"Step {step_no} · {action}{arg_txt}{cost_txt}"
    detail = _step_reasoning(step)
    if action == "simulate_intervention" and result.get("success_fraction") is not None:
        detail = (detail + "  " if detail else "") + f"success_fraction {result['success_fraction']}"
    if action == "apply_intervention" and isinstance(result.get("success"), bool):
        held_txt = "yes" if result["success"] else "no"
        detail = (detail + "  " if detail else "") + f"held {held_txt}"

    return {
        "clamps": clamps,
        "outlined": outlined,
        "moved": moved,
        "onset": onset,
        "testing": testing,
        "learned": learned,
        "caption": caption,
        "detail": detail,
    }


def _caption_args(action: str, args: dict[str, Any], result: dict[str, Any]) -> str:
    if action in {"clamp_zero", "clamp_high", "time_series"} and args.get("node"):
        extra = f"({args['node']}"
        if action == "time_series" and args.get("mode"):
            extra += f", {args['mode']}"
        return extra + ")"
    if action == "double":
        return f"({args.get('node_a')}, {args.get('node_b')})"
    clamps = args.get("clamps")
    if isinstance(clamps, list) and clamps:
        bits = [f"{c.get('mode')}({c.get('node')})" for c in clamps if isinstance(c, dict)]
        return "(" + ", ".join(bits) + ")"
    if action == "plan_intervention":
        top = result.get("top") if isinstance(result.get("top"), list) else []
        if top and isinstance(top[0], dict):
            bits = [f"{c.get('mode')}({c.get('node')})"
                    for c in (top[0].get("clamps") or []) if isinstance(c, dict)]
            if bits:
                return " top " + ", ".join(bits)
    return ""


def layout_positions(n: int = N_NODES) -> dict[int, tuple[float, float]]:
    """Fixed circular layout so the graph does not jump between steps."""
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    return nx.circular_layout(G)


def draw_network_figure(
    graph: dict[str, Any],
    names: list[str] | None = None,
    targets: tuple[int, ...] = TARGET_IDX,
    overlay: dict[str, Any] | None = None,
) -> plt.Figure:
    n = int(graph.get("n") or N_NODES)
    names = names or [f"g{i}" for i in range(n)]
    overlay = overlay or {}
    pos = layout_positions(n)
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    node_colors = [COLOR_TARGET if i in targets else COLOR_NODE for i in range(n)]
    clamp_mode = {int(i): mode for i, mode in overlay.get("clamps") or []}
    outlined = {int(i) for i in overlay.get("outlined") or []}
    edgecolors = []
    linewidths = []
    for i in range(n):
        if i in clamp_mode:
            edgecolors.append("#1a1a1a" if clamp_mode[i] == "zero" else "#f1c40f")
            linewidths.append(3.6)
        elif i in outlined:
            edgecolors.append("#6c3483")
            linewidths.append(3.2)
        else:
            edgecolors.append("#333333")
            linewidths.append(1.0)
    nx.draw_networkx_nodes(
        G, pos, ax=ax, node_color=node_colors, node_size=720,
        edgecolors=edgecolors, linewidths=linewidths,
    )
    nx.draw_networkx_labels(G, pos, ax=ax, labels={i: names[i] for i in range(n)}, font_size=10)

    learned = set(overlay.get("learned") or [])
    # Draw missed/gray first so correct/wrong sit on top.
    order = {"missed": 0, "inferred": 1, "belief": 1, "wrong": 2, "correct": 3}
    drawn = set()
    for edge in sorted(graph.get("edges") or [], key=lambda e: order.get(e["kind"], 1)):
        j, i = int(edge["j"]), int(edge["i"])  # j regulates i
        drawn.add((i, j))
        fresh = (i, j) in learned
        nx.draw_networkx_edges(
            G, pos, ax=ax, edgelist=[(j, i)],
            edge_color=[edge["color"]],
            width=3.6 if fresh else 2.0,
            alpha=float(edge["opacity"]),
            arrows=True,
            arrowsize=14,
            connectionstyle="arc3,rad=0.08",
            min_source_margin=12,
            min_target_margin=12,
        )
        if fresh:
            x = (pos[j][0] + pos[i][0]) / 2
            y = (pos[j][1] + pos[i][1]) / 2
            ax.text(x, y, "new", fontsize=8, color="#333333", ha="center", va="center")

    for i, src in overlay.get("testing") or []:
        if (int(i), int(src)) in drawn:
            continue
        nx.draw_networkx_edges(
            G, pos, ax=ax, edgelist=[(int(src), int(i))],
            edge_color=["#7f8c8d"],
            width=1.6,
            alpha=0.9,
            style="dashed",
            arrows=True,
            arrowsize=12,
            connectionstyle="arc3,rad=0.08",
            min_source_margin=12,
            min_target_margin=12,
        )

    for i, direction in (overlay.get("moved") or {}).items():
        x, y = pos[int(i)]
        mark = "▲" if int(direction) > 0 else "▼"
        ax.text(x + 0.08, y + 0.08, mark, fontsize=11, color="#1a1a1a", ha="left", va="bottom")
    for i, rank in (overlay.get("onset") or {}).items():
        x, y = pos[int(i)]
        ax.text(x - 0.08, y + 0.08, str(rank), fontsize=10, color="#1a5276",
                ha="right", va="bottom", fontweight="bold")

    ax.set_axis_off()
    fig.tight_layout()
    return fig


def credits_spent_series(
    steps: list[dict[str, Any]],
    budget: int = BUDGET,
) -> tuple[list[float], list[float | None], list[float | None]]:
    spent, f1g, f1d = [], [], []
    running = 0.0
    for step in steps:
        left = step.get("credits_left")
        cost = step.get("cost")
        if left is not None:
            try:
                running = float(budget) - float(left)
            except (TypeError, ValueError):
                pass
        elif cost is not None:
            try:
                running += float(cost)
            except (TypeError, ValueError):
                pass
        spent.append(running)
        f1g.append(_maybe_float(step.get("f1_global")))
        f1d.append(_maybe_float(step.get("f1_decision")))
    return spent, f1g, f1d


def parse_baseline(raw: Any) -> dict[str, list[float]]:
    """Accept [[c, f1_global, f1_decision], ...] or older [[c, f1_global], ...]."""
    out: dict[str, list[float]] = {"credits": [], "f1_global": [], "f1_decision": []}
    if not isinstance(raw, (list, tuple)):
        return out
    for row in raw:
        if not isinstance(row, (list, tuple)) or len(row) < 2:
            continue
        c = _maybe_float(row[0])
        g = _maybe_float(row[1])
        if c is None or g is None:
            continue
        out["credits"].append(c)
        out["f1_global"].append(g)
        if len(row) >= 3:
            d = _maybe_float(row[2])
            if d is not None:
                out["f1_decision"].append(d)
    return out


def draw_f1_figure(
    steps: list[dict[str, Any]],
    start: dict[str, Any] | None = None,
) -> plt.Figure:
    start = start or {}
    budget = budget_of(start)
    spent, f1g, f1d = credits_spent_series(steps, budget)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    xs_g = [x for x, y in zip(spent, f1g) if y is not None]
    ys_g = [y for y in f1g if y is not None]
    xs_d = [x for x, y in zip(spent, f1d) if y is not None]
    ys_d = [y for y in f1d if y is not None]
    if xs_g:
        ax.plot(xs_g, ys_g, marker="o", label="agent f1_global", color="#4c78a8")
    if xs_d:
        ax.plot(xs_d, ys_d, marker="o", label="agent f1_decision", color="#f58518")
    base = parse_baseline(start.get("baseline"))
    if base["credits"]:
        ax.plot(base["credits"], base["f1_global"], linestyle="--", marker="s",
                label="baseline f1_global", color="#54a24b")
        if len(base["f1_decision"]) == len(base["credits"]):
            ax.plot(base["credits"], base["f1_decision"], linestyle="--", marker="s",
                    label="baseline f1_decision", color="#e45756")
    ax.set_xlabel("credits spent", fontsize=13)
    ax.set_ylabel("F1 (display only, agent never sees it)", fontsize=13)
    ax.tick_params(labelsize=11)
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1.05)
    if ax.lines:
        ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def _step_reasoning(step: dict[str, Any]) -> str:
    """Reasoning text. write_report often has no rationale; the summary is the payoff."""
    text = str(step.get("reasoning") or "").strip()
    if text:
        return text
    if step.get("action") != "write_report":
        return ""
    result = step.get("result")
    if isinstance(result, dict):
        text = str(result.get("summary") or result.get("report") or "").strip()
        if text:
            return text
    args = step.get("args")
    if isinstance(args, dict):
        return str(args.get("summary") or "").strip()
    return ""


def report_text(steps: list[dict[str, Any]], end: dict[str, Any] | None) -> str:
    if end and end.get("report"):
        return str(end["report"]).strip()
    for step in reversed(steps):
        if step.get("action") == "write_report":
            return _step_reasoning(step)
    return ""


def reasoning_stream(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Newest first: step number, action, reasoning."""
    rows = []
    for step in reversed(steps):
        rows.append({
            "step": step.get("step"),
            "action": step.get("action") or "?",
            "reasoning": _step_reasoning(step),
            "cost": step.get("cost"),
            "credits_left": step.get("credits_left"),
        })
    return rows


def _as_signal_list(raw: Any, names: list[str], n: int = N_NODES) -> list[float] | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        vals = []
        for i, name in enumerate(names):
            v = raw.get(name, raw.get(str(i), raw.get(i)))
            f = _maybe_float(v)
            if f is None:
                return None
            vals.append(f)
        return vals
    if isinstance(raw, (list, tuple, np.ndarray)):
        try:
            vals = [float(x) for x in list(raw)[:n]]
        except (TypeError, ValueError):
            return None
        if len(vals) < n:
            return None
        return vals
    return None


def last_intervention(
    steps: list[dict[str, Any]],
    upto: int | None = None,
) -> dict[str, Any] | None:
    """Last apply_intervention step at or before index `upto` (inclusive)."""
    seq = steps if upto is None else steps[: upto + 1]
    for step in reversed(seq):
        if step.get("action") == "apply_intervention":
            return step
    return None


def intervention_bars(
    steps: list[dict[str, Any]],
    start: dict[str, Any] | None = None,
    upto: int | None = None,
) -> dict[str, Any]:
    start = start or {}
    names = node_names(start)
    step = last_intervention(steps, upto=upto)
    if step is None:
        return {"present": False, "message": "No intervention applied yet."}
    result = step.get("result")
    if not isinstance(result, dict):
        return {
            "present": False,
            "message": "Intervention ran, but the result has no before/after signals.",
            "success": None,
        }
    before = _as_signal_list(result.get("before"), names)
    after = _as_signal_list(result.get("after"), names)
    released = _as_signal_list(result.get("released_after"), names)
    success = result.get("success")
    if before is None and after is None and released is None:
        return {
            "present": False,
            "message": "Intervention ran, but before/after/released_after are missing.",
            "success": success if isinstance(success, bool) else None,
        }
    return {
        "present": True,
        "names": names,
        "before": before,
        "after": after,
        "released_after": released,
        "success": success if isinstance(success, bool) else None,
        "message": None,
    }


def draw_target_figure(bars: dict[str, Any]) -> plt.Figure | None:
    """g0/g1 only: the readout the intervention is judged on."""
    if not bars.get("present"):
        return None
    slim = dict(bars)
    slim["names"] = list(bars["names"][:2])
    for key in ("before", "after", "released_after"):
        values = bars.get(key)
        slim[key] = None if values is None else list(values[:2])
    fig = draw_intervention_figure(slim)
    if fig is not None:
        fig.axes[0].set_title("g0 / g1", fontsize=14)
    return fig


def draw_intervention_figure(bars: dict[str, Any]) -> plt.Figure | None:
    if not bars.get("present"):
        return None
    names = bars["names"]
    n = len(names)
    x = np.arange(n)
    width = 0.27
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    series = (
        ("before", bars.get("before"), "#9e9e9e", -width),
        ("after", bars.get("after"), "#4c78a8", 0.0),
        ("released_after", bars.get("released_after"), "#2ca02c", width),
    )
    drew = False
    for label, values, color, offset in series:
        if values is None:
            continue
        ax.bar(x + offset, values, width, label=label, color=color)
        drew = True
    if not drew:
        plt.close(fig)
        return None
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=0, fontsize=11)
    ax.axhline(0, color="#333333", linewidth=0.6)
    ax.legend(fontsize=11)
    ax.set_ylabel("signal", fontsize=13)
    ax.tick_params(labelsize=11)
    fig.tight_layout()
    return fig


def headline(records_or_split: list[dict[str, Any]] | dict[str, Any]) -> dict[str, Any]:
    """Intervention held / credits / turns / seconds. Missing pieces become unknown."""
    parts = records_or_split if isinstance(records_or_split, dict) and "steps" in records_or_split \
        else split_records(list(records_or_split))  # type: ignore[arg-type]
    start, end, steps = parts["start"], parts["end"], parts["steps"]
    budget = budget_of(start)

    held: str = "pending" if end is None and steps else "unknown"
    last = last_intervention(steps)
    if last is not None and isinstance(last.get("result"), dict):
        success = last["result"].get("success")
        if success is True:
            held = "yes"
        elif success is False:
            held = "no"

    credits_left = None
    if steps and steps[-1].get("credits_left") is not None:
        credits_left = _maybe_float(steps[-1].get("credits_left"))
    elif end and end.get("credits_left") is not None:
        credits_left = _maybe_float(end.get("credits_left"))
    credits_used: float | None
    if credits_left is not None:
        credits_used = float(budget) - float(credits_left)
    else:
        costs = [_maybe_float(s.get("cost")) for s in steps]
        if any(c is not None for c in costs):
            credits_used = float(sum(c or 0.0 for c in costs))
        else:
            credits_used = None

    turns = None
    if end and end.get("turns") is not None:
        turns = end.get("turns")
    elif steps and steps[-1].get("turn") is not None:
        turns = steps[-1].get("turn")
    elif steps:
        turns = len(steps)

    seconds = None
    if end and end.get("seconds") is not None:
        seconds = _maybe_float(end.get("seconds"))
    else:
        times = [_maybe_float(r.get("t")) for r in ( [start] + steps + ([end] if end else []) )
                 if isinstance(r, dict)]
        times_f = [t for t in times if t is not None]
        if len(times_f) >= 2:
            seconds = round(times_f[-1] - times_f[0], 1)

    return {
        "held": held,
        "credits_used": credits_used,
        "credits_budget": budget,
        "turns": turns,
        "seconds": seconds,
        "finished": end is not None,
        "n_steps": len(steps),
        "report": report_text(steps, end),
    }


def selected_step(steps: list[dict[str, Any]], index: int) -> dict[str, Any] | None:
    if not steps:
        return None
    index = max(0, min(int(index), len(steps) - 1))
    return steps[index]


def prepare_view(
    records: list[dict[str, Any]],
    step_index: int | None = None,
) -> dict[str, Any]:
    """All panel data for one log. Used by the Streamlit app and by tests."""
    parts = split_records(records)
    start, steps = parts["start"], parts["steps"]
    if step_index is None:
        step_index = max(0, len(steps) - 1)
    step = selected_step(steps, step_index)
    names = node_names(start)
    n = len(names)
    posterior = None if step is None else step.get("edge_posterior")
    graph = graph_edges(posterior, start.get("true_edges"), n=n)
    beliefs = belief_edges(posterior, n=n)
    overlay = experiment_overlay(steps, step_index if steps else 0, names)
    head = headline(parts)
    bars = intervention_bars(steps, start, upto=step_index if steps else None)
    return {
        "start": start,
        "end": parts["end"],
        "steps": steps,
        "step": step,
        "step_index": step_index if steps else 0,
        "names": names,
        "headline": head,
        "graph": graph,
        "beliefs": beliefs,
        "overlay": overlay,
        "reasoning": reasoning_stream(steps),
        "bars": bars,
        "finished": head["finished"],
    }


def render_figures(view: dict[str, Any]) -> dict[str, Any]:
    """Build matplotlib figures for the graph, F1 plot, and intervention bars."""
    figs = {
        "network": draw_network_figure(view["graph"], view["names"], overlay=view.get("overlay")),
        "beliefs": draw_network_figure(view.get("beliefs") or view["graph"], view["names"],
                                       overlay=view.get("overlay")),
        "f1": draw_f1_figure(view["steps"], view["start"]),
        "targets": draw_target_figure(view["bars"]),
        "intervention": draw_intervention_figure(view["bars"]),
    }
    return figs


def close_figures(figs: dict[str, Any]) -> None:
    for fig in figs.values():
        if fig is not None:
            plt.close(fig)


def _maybe_float(value: Any) -> float | None:
    # bool is a subclass of int; do not treat True/False as 1/0 credits.
    if value is None or isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(f):
        return None
    return f


def _fmt(value: Any, suffix: str = "") -> str:
    if value is None:
        return "unknown"
    if isinstance(value, float):
        text = f"{value:.1f}" if not value.is_integer() else str(int(value))
    else:
        text = str(value)
    return f"{text}{suffix}"


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="GRN scientist", layout="wide")
    st.title("Autonomous scientist")

    logs = list_run_logs(RUNS_DIR)
    if not logs:
        st.warning("No logs in runs/. Run the agent or `uv run python scripts/fake_log.py`.")
        return

    labels = [p.name for p in logs]
    auto = st.sidebar.toggle("Auto-refresh", value=True)
    if auto:
        # Follow the newest file so starting a run or a replay needs no sidebar click.
        choice = labels[0]
        st.sidebar.caption(f"Following newest log: {choice}")
    else:
        choice = st.sidebar.selectbox("Log", labels, index=0)
    path = next(p for p in logs if p.name == choice)

    records = load_log(path)
    parts = split_records(records)
    steps = parts["steps"]
    finished = parts["end"] is not None

    view_key = f"view-{choice}"
    reveal_key = f"revealed-{choice}"
    if view_key not in st.session_state:
        st.session_state[view_key] = "Graded" if finished else "Belief"
    if finished and not st.session_state.get(reveal_key):
        # Reveal: what it believed, then the truth.
        st.session_state[view_key] = "Graded"
        st.session_state[reveal_key] = True
    view_mode = st.sidebar.radio("Network view", ["Belief", "Graded"], key=view_key)

    if len(steps) > 1:
        max_i = len(steps) - 1
        slider_key = f"step-{choice}"
        count_key = f"nsteps-{choice}"
        # Jump to the newest step when the log grows. Dragging back holds until then.
        grew = st.session_state.get(count_key) != len(steps)
        if slider_key not in st.session_state or (auto and grew):
            st.session_state[slider_key] = max_i
        else:
            st.session_state[slider_key] = min(int(st.session_state[slider_key]), max_i)
        st.session_state[count_key] = len(steps)
        step_index = st.slider("Step", min_value=0, max_value=max_i, key=slider_key)
    elif len(steps) == 1:
        step_index = 0
        st.caption("Step 0 (only one step so far).")
    else:
        step_index = 0
        st.info("This log has no step records yet.")

    view = prepare_view(records, step_index=step_index)
    head = view["headline"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Intervention held", head["held"])
    if head.get("report"):
        st.write(head["report"])
    used = head["credits_used"]
    budget = head["credits_budget"]
    c2.metric("Credits used", "unknown" if used is None else f"{_fmt(used)} / {budget}")
    c3.metric("Turns", _fmt(head["turns"]))
    c4.metric("Seconds", _fmt(head["seconds"]))

    st.subheader("Network")
    overlay = view.get("overlay") or {}
    if overlay.get("caption"):
        st.markdown(f"**{overlay['caption']}**")
    if overlay.get("detail"):
        st.markdown(
            f"<p style='font-size:1.2rem; line-height:1.35'>{html.escape(str(overlay['detail']))}</p>",
            unsafe_allow_html=True,
        )
    if view_mode == "Belief":
        graph = view.get("beliefs") or view["graph"]
        st.caption("Belief view: blue = activation, orange = repression. "
                   "Opacity = posterior of that sign. Edges with P(none) > 0.8 are hidden. "
                   "Gold nodes are g0 / g1. A dark ring is clamp_zero, a bright ring is clamp_high.")
    else:
        graph = view["graph"]
        if not graph["truth_available"]:
            st.caption("Truth is unavailable: drawing inferred edges only, in a neutral color. "
                       "Gold nodes are g0 / g1.")
        elif not graph["posterior_available"]:
            st.caption("No edge posterior on this step; opacity is full. "
                       "Green = matches truth, red = wrong, gray = true edge not found. "
                       "Gold nodes are g0 / g1.")
        else:
            st.caption("Green = matches truth, red = wrong, gray = true edge not found. "
                       "Opacity = posterior of the drawn sign. Gold nodes are g0 / g1.")
        if not graph["posterior_available"] and not graph["truth_available"]:
            st.caption("No edge posterior on this step; the graph shows nodes only.")
    fig_net = draw_network_figure(graph, view["names"], overlay=overlay)
    st.pyplot(fig_net, clear_figure=True, width="stretch")
    plt.close(fig_net)

    st.subheader("Accuracy vs credits")
    if parts["start"].get("baseline") is None:
        st.caption("No baseline on this run; showing the agent lines only.")
    fig_f1 = draw_f1_figure(view["steps"], view["start"])
    st.pyplot(fig_f1, clear_figure=True, width="stretch")
    plt.close(fig_f1)

    st.subheader("Reasoning")
    rows = view["reasoning"]
    if not rows:
        st.caption("No reasoning yet.")
    for row in rows:
        reason = row["reasoning"] or "(no reasoning logged)"
        st.markdown(f"**Step {row['step']} · {row['action']}**  \n{reason}")

    st.subheader("Intervention")
    bars = view["bars"]
    if not bars.get("present"):
        st.info(bars.get("message") or "No intervention applied yet.")
    else:
        held = bars.get("success")
        if held is True:
            st.success("Last intervention held after release.")
        elif held is False:
            st.error("Last intervention did not hold.")
        fig_targets = draw_target_figure(bars)
        if fig_targets is not None:
            st.pyplot(fig_targets, clear_figure=True, width="stretch")
            plt.close(fig_targets)
        fig_bar = draw_intervention_figure(bars)
        if fig_bar is not None:
            st.pyplot(fig_bar, clear_figure=True, width="stretch")
            plt.close(fig_bar)

    if auto:
        # Keep polling after run_end so a newly started run or replay is picked up.
        time.sleep(1.5)
        st.rerun()


if __name__ == "__main__":
    # `streamlit run gene_agent/ui.py` and `python gene_agent/ui.py` both land here.
    # Tests import gene_agent.ui and must not start the app.
    main()
