import argparse
import json
import re
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from eval.gbnf_builder import build_qwen_tool_gbnf

TOOLS_RE = re.compile(r"<tools>\s*(.*?)\s*</tools>", re.DOTALL)


def extract_tools(body: dict) -> list[dict] | None:
    if body.get("tools"):
        return body["tools"]
    text = body.get("prompt")
    if isinstance(text, list):
        text = "\n".join(str(x) for x in text)
    if not text and isinstance(body.get("messages"), list):
        text = "\n".join(
            m["content"] for m in body["messages"] if isinstance(m.get("content"), str)
        )
    if not text:
        return None
    tools = []
    for m in TOOLS_RE.finditer(text):
        block = m.group(1).strip()
        if not block:
            continue
        for line in block.splitlines():
            line = line.strip()
            if line:
                tools.append(json.loads(line))
    return tools or None


def make_handler(upstream: str, log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = log_path.open("a", encoding="utf-8")

    class ProxyHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            req = urllib.request.Request(upstream + self.path, method="GET")
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
                self.send_response(r.status)
                self.send_header("Content-Type", r.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        def do_POST(self):
            t0 = time.time()
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            body = json.loads(raw.decode("utf-8"))
            tools = extract_tools(body)
            grammar_set = False
            if tools is not None:
                body["grammar"] = build_qwen_tool_gbnf(tools)
                grammar_set = True

            req = urllib.request.Request(
                upstream + self.path,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=600) as r:
                data = r.read()
                status = r.status

            finish_reason = None
            try:
                parsed = json.loads(data.decode("utf-8"))
                choices = parsed.get("choices") or []
                if choices:
                    finish_reason = choices[0].get("finish_reason")
            except Exception:
                pass

            log_fh.write(json.dumps({
                "path": self.path,
                "n_tools": None if tools is None else len(tools),
                "grammar_set": grammar_set,
                "finish_reason": finish_reason,
                "truncated": finish_reason == "length",
                "elapsed_s": round(time.time() - t0, 3),
            }) + "\n")
            log_fh.flush()

            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return ProxyHandler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", default="http://127.0.0.1:8080")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--log", type=Path, default=Path("eval/bfcl_runs/grammar_proxy.jsonl"))
    args = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.upstream, args.log))
    print(f"[grammar_proxy] listening on 127.0.0.1:{args.port} -> {args.upstream} (log={args.log})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
