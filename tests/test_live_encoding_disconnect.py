"""Regression tests for UTF-8 reading and Windows/POSIX disconnect handling in live.py.

Two Windows-specific failures when running the live viewer:
1. `Path.read_text()` without `encoding="utf-8"` uses the system locale (cp1252
   on Windows), corrupting UTF-8 punctuation in `cesium.html` or raising
   `UnicodeDecodeError` on bytes unmapped in cp1252.
2. Browser tab closes/reloads raise `ConnectionAbortedError` (WinError 10053)
   and `ConnectionResetError` (WinError 10054) in addition to `BrokenPipeError`,
   both during `/stream` SSE writes and during normal HTTP GET/error writes.
"""

from __future__ import annotations

import ast
import io
import socket
import struct
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path


from naigos.demo import imagery, live


class _DummySim:
    def __init__(self, frame: dict | None = None):
        self.snapshot = frame or {"t": 2.0, "aircraft": [], "threats": []}
        self._cond = threading.Condition()

    def latest(self) -> dict:
        return self.snapshot

    def latest_sse(self) -> tuple[dict, bytes]:
        import json

        f = self.snapshot
        return f, b"data: " + json.dumps(f, separators=(",", ":")).encode("utf-8") + b"\n\n"


class _FailingWriter(io.BytesIO):
    def __init__(self, exc: BaseException, fail_after_writes: int = 0):
        super().__init__()
        self._exc = exc
        self._fail_after = fail_after_writes
        self._writes = 0

    def write(self, b):
        self._writes += 1
        if self._writes > self._fail_after:
            raise self._exc
        return super().write(b)

    def flush(self):
        return None


def _make_bare_handler(handler_cls, wfile, path="/"):
    h = handler_cls.__new__(handler_cls)
    h.request_version = "HTTP/1.1"
    h.requestline = f"GET {path} HTTP/1.1"
    h.command = "GET"
    h.path = path
    h.close_connection = False
    h.wfile = wfile
    h.rfile = io.BytesIO()
    h.headers = {}
    return h


# --- UTF-8 encoding regressions ------------------------------------------------------------


def test_render_page_reads_cesium_html_as_utf8_under_cp1252_default(monkeypatch):
    """If read_text() falls back to cp1252, UTF-8 characters in cesium.html
    turn into mojibake or raise UnicodeDecodeError."""
    orig_read_text = Path.read_text
    seen_encodings: list[str | None] = []

    def cp1252_default_read_text(self: Path, encoding=None, errors=None):
        seen_encodings.append(encoding)
        return orig_read_text(self, encoding=encoding or "cp1252", errors=errors)

    monkeypatch.setattr(Path, "read_text", cp1252_default_read_text)
    visual = imagery.resolve_visual_config()
    html = live.render_page(visual)

    assert seen_encodings == ["utf-8"]
    # Real UTF-8 characters from cesium.html survive intact without cp1252 mojibake
    assert "\u2014" in html
    assert "\u00d7" in html
    assert "\u00b7" in html
    assert "\u2026" in html
    assert "\u00e2\u20ac\u201d" not in html
    assert "\u00c3\u2014" not in html


def test_every_text_io_call_in_live_and_replay_specifies_utf8():
    """Guard against read_text()/write_text()/open() without encoding='utf-8'."""
    from naigos.demo import replay

    missing = []
    for module in (live, replay):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("read_text", "write_text"):
                name = node.func.attr
            elif module is replay and isinstance(node.func, ast.Name) and node.func.id == "open":
                name = "open"
            else:
                continue
            enc = [kw.value for kw in node.keywords if kw.arg == "encoding"]
            if not enc or (name != "open" and not (
                    isinstance(enc[0], ast.Constant) and str(enc[0].value).lower() == "utf-8")):
                missing.append((module.__name__, node.lineno, name))
    assert missing == [], f"text IO without encoding='utf-8': {missing}"


# --- Disconnect handling regressions -------------------------------------------------------


def test_handler_writes_survive_every_disconnect_error():
    """/ (_send), an unknown path (send_error) and /stream (during headers and
    during the SSE payload), for each way a client disappears."""
    handler_cls = live.make_handler(_DummySim(), {}, None)
    for exc in (BrokenPipeError(32, "Broken pipe"),
                ConnectionResetError(10054, "Connection reset by peer"),
                ConnectionAbortedError(10053, "Software caused connection abort")):
        calls = {
            "send": ("/", 0, lambda h: h._send(b"<html>ok</html>", "text/html; charset=utf-8")),
            "send_error": ("/does-not-exist", 0, lambda h: h.do_GET()),
            "stream_headers": ("/stream", 0, lambda h: h._stream()),
            "stream_payload": ("/stream", 1, lambda h: h._stream()),
        }
        for label, (path, fail_after, call) in calls.items():
            h = _make_bare_handler(handler_cls, _FailingWriter(exc, fail_after_writes=fail_after), path=path)
            call(h)   # must not raise
            assert h.close_connection is True, f"{label}: {type(exc).__name__}"


def test_http_server_survives_abrupt_client_disconnect_without_tracebacks(capsys):
    """Abrupt TCP reset on /stream and / leaves the server healthy and stderr quiet."""
    sim = _DummySim({"t": 1.0, "aircraft": [], "threats": []})
    handler_cls = live.make_handler(sim, {}, None)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. Connect to /stream, read first chunk, then hard-abort with RST (SO_LINGER 1,0)
        s = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        s.sendall(b"GET /stream HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        chunk = s.recv(512)
        assert b"text/event-stream" in chunk
        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        s.close()

        # Advance snapshot so the stream handler attempts a write to the reset socket
        with sim._cond:
            sim.snapshot = {"t": 3.0, "aircraft": [], "threats": []}
            sim._cond.notify_all()

        # 2. Connect to /, send request, hard-abort before reading body
        s2 = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        s2.sendall(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        s2.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        s2.close()

        # 3. Verify a subsequent clean GET / still serves full UTF-8 HTML
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5.0) as resp:
            assert resp.status == 200
            body = resp.read().decode("utf-8")
            assert "\u2014" in body and "Cesium" in body
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)

    stderr = capsys.readouterr().err
    assert "Traceback" not in stderr, f"unexpected stderr traceback:\n{stderr}"
    assert "ConnectionAbortedError" not in stderr
    assert "ConnectionResetError" not in stderr
    assert "BrokenPipeError" not in stderr
