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

import pytest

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


def test_render_page_decodes_cp1252_unmappable_utf8_bytes(monkeypatch, tmp_path):
    """UTF-8 right double quote (U+201D -> 0xE2 0x80 0x9D) fails with
    UnicodeDecodeError under cp1252 because byte 0x9D is undefined in cp1252."""
    template = (
        '<!doctype html><script>'
        'const T = /*__ION_TOKEN__*/null;'
        'const G = /*__GOOGLE_API_KEY__*/null;'
        'const I = /*__IMAGERY__*/{mode: "osm", osm_url: "https://tile.openstreetmap.org/"};'
        'const V = /*__VISUAL__*/{mode: "physics", evidence_grade: true};'
        'const LABEL = "\u201cNaigos \u2014 3D\u201d";'
        '</script>'
    )
    (tmp_path / "cesium.html").write_bytes(template.encode("utf-8"))

    # Confirm the bytes genuinely fail under cp1252
    with pytest.raises(UnicodeDecodeError):
        (tmp_path / "cesium.html").read_bytes().decode("cp1252")

    orig_read_text = Path.read_text

    def cp1252_default_read_text(self: Path, encoding=None, errors=None):
        return orig_read_text(self, encoding=encoding or "cp1252", errors=errors)

    monkeypatch.setattr(live, "ASSETS", tmp_path)
    monkeypatch.setattr(Path, "read_text", cp1252_default_read_text)

    html = live.render_page(imagery.resolve_visual_config())
    assert "\u201cNaigos \u2014 3D\u201d" in html


def test_every_read_text_call_in_live_py_specifies_utf8():
    """Guard against future read_text() calls in live.py omitting encoding='utf-8'."""
    live_path = Path(live.__file__)
    tree = ast.parse(live_path.read_text(encoding="utf-8"))
    missing = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "read_text":
                enc_kw = [kw for kw in node.keywords if kw.arg == "encoding"]
                if not enc_kw or not (
                    isinstance(enc_kw[0].value, ast.Constant)
                    and str(enc_kw[0].value.value).lower() == "utf-8"
                ):
                    missing.append(node.lineno)
    assert missing == [], f"read_text() without encoding='utf-8' at lines {missing}"


# --- Disconnect handling regressions -------------------------------------------------------


@pytest.mark.parametrize(
    "exc",
    [
        BrokenPipeError(32, "Broken pipe"),
        ConnectionResetError(10054, "Connection reset by peer"),
        ConnectionAbortedError(10053, "Software caused connection abort"),
    ],
    ids=["BrokenPipeError", "ConnectionResetError", "ConnectionAbortedError"],
)
def test_handler_send_handles_connection_errors_cleanly(exc):
    handler_cls = live.make_handler(_DummySim(), {}, None)
    h = _make_bare_handler(handler_cls, _FailingWriter(exc), path="/")

    h._send(b"<html>ok</html>", "text/html; charset=utf-8")
    assert h.close_connection is True


@pytest.mark.parametrize(
    "exc",
    [
        BrokenPipeError(32, "Broken pipe"),
        ConnectionResetError(10054, "Connection reset by peer"),
        ConnectionAbortedError(10053, "Software caused connection abort"),
    ],
    ids=["BrokenPipeError", "ConnectionResetError", "ConnectionAbortedError"],
)
@pytest.mark.parametrize("fail_after", [0, 1], ids=["during_headers", "during_sse_payload"])
def test_handler_stream_handles_connection_errors_cleanly(exc, fail_after):
    handler_cls = live.make_handler(_DummySim(), {}, None)
    h = _make_bare_handler(handler_cls, _FailingWriter(exc, fail_after_writes=fail_after), path="/stream")

    h._stream()
    assert h.close_connection is True


@pytest.mark.parametrize(
    "exc",
    [
        BrokenPipeError(32, "Broken pipe"),
        ConnectionResetError(10054, "Connection reset by peer"),
        ConnectionAbortedError(10053, "Software caused connection abort"),
    ],
    ids=["BrokenPipeError", "ConnectionResetError", "ConnectionAbortedError"],
)
def test_handler_send_error_handles_connection_errors_cleanly(exc):
    handler_cls = live.make_handler(_DummySim(), {}, None)
    h = _make_bare_handler(handler_cls, _FailingWriter(exc), path="/does-not-exist")

    h.do_GET()
    assert h.close_connection is True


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
