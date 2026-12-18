"""Serve the live projector page and the newest event log.

    uv run python scripts/serve_live.py

Stdlib only. Read-only: never writes a log. Port 8600.
GET /api/log returns the newest runs/*.jsonl as a JSON array.
GET /api/log?name=<file> picks one log in runs/.
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WEB = ROOT / "web"
RUNS = ROOT / "runs"
PORT = 8600

STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}


def list_logs(runs_dir: Path) -> list[Path]:
    if not runs_dir.is_dir():
        return []
    logs = [p for p in runs_dir.glob("*.jsonl") if p.is_file()]
    logs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return logs


def resolve_log(runs_dir: Path, name: str | None) -> Path | None:
    """Newest log, or a single basename inside runs_dir. Rejects path traversal."""
    if name:
        raw = unquote(name).replace("\\", "/")
        base = Path(raw).name
        if base != raw or not base.endswith(".jsonl") or base in {".", ".."}:
            return None
        path = (runs_dir / base).resolve()
        try:
            path.relative_to(runs_dir.resolve())
        except ValueError:
            return None
        return path if path.is_file() else None
    logs = list_logs(runs_dir)
    return logs[0] if logs else None


def read_records(path: Path) -> list[dict]:
    records: list[dict] = []
    try:
        text = path.read_text(encoding="utf-8")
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


_NETS: dict[int, object] = {}
_CELL_CACHE: dict[tuple[str, float, int], dict] = {}


def _network(seed: int):
    from gene_agent.tools import State

    if seed not in _NETS:
        _NETS[seed] = State(seed=seed).net
    return _NETS[seed]


def step_clamps(step: dict) -> dict[int, float]:
    from gene_agent.sim import X_MAX

    action = step.get("action")
    args = step.get("args") if isinstance(step.get("args"), dict) else {}
    clamps: dict[int, float] = {}

    def idx(token) -> int | None:
        text = str(token or "")
        if text.startswith("g") and text[1:].isdigit():
            return int(text[1:])
        return None

    if action in {"clamp_zero", "clamp_high", "time_series"}:
        i = idx(args.get("node"))
        if i is not None:
            mode = "zero" if action == "clamp_zero" else str(args.get("mode") or "high")
            if action == "clamp_high":
                mode = "high"
            clamps[i] = 0.0 if mode == "zero" else X_MAX
    elif action == "double":
        for node_key, mode_key in (("node_a", "mode_a"), ("node_b", "mode_b")):
            i = idx(args.get(node_key))
            if i is not None:
                clamps[i] = 0.0 if args.get(mode_key) == "zero" else X_MAX
    elif action in {"apply_intervention", "simulate_intervention"}:
        for item in args.get("clamps") or []:
            if not isinstance(item, dict):
                continue
            i = idx(item.get("node"))
            if i is not None:
                clamps[i] = 0.0 if item.get("mode") == "zero" else X_MAX
    return clamps


def cell_payload(runs_dir: Path, name: str | None, step_no: int) -> tuple[int, dict]:
    path = resolve_log(runs_dir, name)
    if path is None:
        return 404, {"error": "log not found"}
    key = (str(path), path.stat().st_mtime, int(step_no))
    cached = _CELL_CACHE.get(key)
    if cached is not None:
        return 200, cached
    records = read_records(path)
    start = next((r for r in records if r.get("kind") == "run_start"), None)
    step = next((r for r in records if r.get("kind") == "step" and r.get("step") == step_no), None)
    if start is None or step is None:
        return 404, {"error": "step not found"}
    clamps = step_clamps(step)
    if not clamps:
        return 200, {"t": [], "x": [], "production": [], "phase": [], "success": False,
                     "gamma": [], "release": False}
    from gene_agent.cell import frames

    net = _network(int(start.get("seed", 0)))
    out = frames(net, clamps)
    release = step.get("action") == "apply_intervention"
    if not release:
        keep = [i for i, phase in enumerate(out["phase"]) if phase != "released"]
        out = {
            "t": [out["t"][i] for i in keep],
            "x": [out["x"][i] for i in keep],
            "production": [out["production"][i] for i in keep],
            "phase": [out["phase"][i] for i in keep],
            "success": out["success"],
        }
    out["gamma"] = [float(v) for v in net.gamma]
    out["release"] = release
    out["clamps"] = {str(k): v for k, v in clamps.items()}
    _CELL_CACHE[key] = out
    return 200, out


def log_payload(runs_dir: Path, name: str | None) -> tuple[int, list | dict]:
    if name and resolve_log(runs_dir, name) is None:
        # Distinguish a bad name from an empty runs folder.
        raw = unquote(name).replace("\\", "/")
        if Path(raw).name != raw or not raw.endswith(".jsonl"):
            return 400, {"error": "invalid log name"}
        return 404, {"error": "log not found"}
    path = resolve_log(runs_dir, name)
    if path is None:
        return 200, []
    return 200, read_records(path)


class Handler(BaseHTTPRequestHandler):
    runs_dir = RUNS
    web_dir = WEB

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write(f"{self.address_string()} - {fmt % args}\n")

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/log":
            name = parse_qs(parsed.query).get("name", [None])[0]
            code, payload = log_payload(self.runs_dir, name)
            body = json.dumps(payload, default=str).encode("utf-8")
            self._send(code, body, "application/json; charset=utf-8")
            return
        if parsed.path == "/api/cell":
            query = parse_qs(parsed.query)
            name = query.get("name", [None])[0]
            try:
                step_no = int(query.get("step", ["0"])[0])
            except ValueError:
                self._send(400, b'{"error":"bad step"}', "application/json; charset=utf-8")
                return
            code, payload = cell_payload(self.runs_dir, name, step_no)
            body = json.dumps(payload, default=str).encode("utf-8")
            self._send(code, body, "application/json; charset=utf-8")
            return
        spec = STATIC.get(parsed.path)
        if spec is None:
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        filename, content_type = spec
        path = self.web_dir / filename
        if not path.is_file():
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        self._send(200, path.read_bytes(), content_type)


def serve(host: str = "127.0.0.1", port: int = PORT) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), Handler)
    return httpd


def main() -> None:
    httpd = serve()
    print(f"live view http://{httpd.server_address[0]}:{httpd.server_address[1]}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("stopped", flush=True)
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
