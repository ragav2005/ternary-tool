from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

import export.export_gguf as export_gguf
import eval.run_whiteboard as run_wb
from train.dev_eval import score_prediction


def test_verify_tq2_gguf_accepts_q6k_and_q80(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    gguf_file = tmp_path / "dummy.gguf"
    gguf_file.write_bytes(b"GGUF")

    fake_tensors = [
        SimpleNamespace(name="token_embd.weight", tensor_type=SimpleNamespace(name="Q8_0")),
        SimpleNamespace(name="blk.0.attn_sub_norm.weight", tensor_type=SimpleNamespace(name="F32")),
        SimpleNamespace(name="blk.0.attn_q.weight", tensor_type=SimpleNamespace(name="TQ2_0")),
    ]

    class FakeGGUFReader:
        def __init__(self, _path: str) -> None:
            self.tensors = fake_tensors

    fake_gguf_mod = SimpleNamespace(GGUFReader=FakeGGUFReader)
    monkeypatch.setitem(sys.modules, "gguf", fake_gguf_mod)

    export_gguf.verify_tq2_gguf(gguf_file, tmp_path, expected_emb="Q8_0")

    with pytest.raises(AssertionError, match="Expected Q6_K"):
        export_gguf.verify_tq2_gguf(gguf_file, tmp_path, expected_emb="Q6_K")


def test_call_completion_sends_grammar_only_when_requested() -> None:
    seen_bodies: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            body = json.loads(raw)
            seen_bodies.append(body)
            out = json.dumps({"choices": [{"text": '<tool_call>\n{"name": "add_rectangle", "arguments": {"x": 1, "y": 2, "width": 3, "height": 4}}\n</tool_call>'}]})
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out.encode("utf-8"))

        def log_message(self, _format: str, *_args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base = f"http://127.0.0.1:{port}/v1"
        txt_no_g = run_wb.call_completion(base, "test-model", "hello", grammar=None)
        txt_g = run_wb.call_completion(base, "test-model", "hello", grammar='root ::= "x"')
    finally:
        server.shutdown()
        server.server_close()

    assert len(seen_bodies) == 2
    assert "grammar" not in seen_bodies[0]
    assert seen_bodies[1]["grammar"] == 'root ::= "x"'
    sc = score_prediction(
        txt_g,
        [{"name": "add_rectangle", "arguments": {"x": 1, "y": 2, "width": 3, "height": 4}}],
        is_irrelevance=False,
    )
    assert sc["exact"] is True
    assert sc["malformed"] is False
    assert "<tool_call>" in txt_no_g
