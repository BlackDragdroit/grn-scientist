"""Live server log selection: newest file, and ?name= for one log."""

from __future__ import annotations

import json
import threading
import time
from http.client import HTTPConnection
from pathlib import Path

from scripts.serve_live import Handler, log_payload, resolve_log, serve


def _write(path: Path, marker: str) -> None:
    path.write_text(json.dumps({"kind": "note", "marker": marker}) + "\n", encoding="utf-8")


def test_newest_log_and_named_log(tmp_path):
    older = tmp_path / "older.jsonl"
    newer = tmp_path / "newer.jsonl"
    _write(older, "old")
    time.sleep(0.05)
    _write(newer, "new")
    assert resolve_log(tmp_path, None) == newer
    assert resolve_log(tmp_path, "older.jsonl") == older
    code, payload = log_payload(tmp_path, None)
    assert code == 200 and payload[0]["marker"] == "new"
    code, payload = log_payload(tmp_path, "older.jsonl")
    assert code == 200 and payload[0]["marker"] == "old"


def test_rejects_path_escape_and_missing_name(tmp_path):
    _write(tmp_path / "ok.jsonl", "ok")
    assert resolve_log(tmp_path, "../ok.jsonl") is None
    assert resolve_log(tmp_path, "missing.jsonl") is None
    code, _payload = log_payload(tmp_path, "..\\ok.jsonl")
    assert code == 400
    code, _payload = log_payload(tmp_path, "missing.jsonl")
    assert code == 404


def test_api_log_http_newest_and_name(tmp_path):
    _write(tmp_path / "a.jsonl", "a")
    time.sleep(0.05)
    _write(tmp_path / "b.jsonl", "b")
    Handler.runs_dir = tmp_path
    Handler.web_dir = tmp_path
    httpd = serve(port=0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = httpd.server_address
        conn = HTTPConnection(host, port, timeout=5)
        conn.request("GET", "/api/log")
        newest = json.loads(conn.getresponse().read().decode("utf-8"))
        conn.request("GET", "/api/log?name=a.jsonl")
        named = json.loads(conn.getresponse().read().decode("utf-8"))
        conn.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
        Handler.runs_dir = Path(__file__).resolve().parents[1] / "runs"
    assert newest[0]["marker"] == "b"
    assert named[0]["marker"] == "a"
