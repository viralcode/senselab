"""Minimal local retrieval and generation bridge for the live browser experiment."""

import sys, webbrowser, argparse, json
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer

root = Path(__file__).resolve().parent
release = (root / "v13").is_dir()
base = root if release else root.parent
sys.path.insert(0, str(base / "v13"))
from language import Language
from memory import prompt


def ask(model, req):
    q = req["q"]
    pairs = req["facts"]
    if (
        not isinstance(q, str)
        or not q.strip()
        or len(q) > 180
        or not isinstance(pairs, list)
        or not 1 <= len(pairs) <= 12
    ):
        raise ValueError("Check question and facts.")
    if not all(
        isinstance(p, list)
        and len(p) == 2
        and all(isinstance(s, str) and len(s) <= 220 for s in p)
        for p in pairs
    ):
        raise ValueError("Malformed fact.")
    x = model.encode([q] + [row[0] for row in pairs])
    score = x[1:] @ x[0]
    i = int(score.argmax())
    text, value = pairs[i]
    evidence = text + " " + value
    if score[i] < 0.5:
        return dict(answer="No close match in this experiment.", evidence=evidence)
    answer = model.generate([prompt(q, [dict(question=text, answer=value)])], 40)[0]
    return dict(answer=answer, evidence=evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8150)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    host = "127.0.0.1:" + str(args.port)
    if release:
        page = (root / "SenseLab15.html").read_bytes()
    else:
        from build import html

        page = html().encode()
    model = Language(adapt=True)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, typ="application/json", code=200):
            if typ == "application/json":
                data = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", typ)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.headers.get("Host") != host or self.path != "/":
                return self.send_error(404)
            self.reply(page, "text/html; charset=utf-8")

        def do_POST(self):
            if (
                self.path != "/ask"
                or self.headers.get("Host") != host
                or self.headers.get("Origin") != "http://" + host
                or self.headers.get_content_type() != "application/json"
            ):
                return self.send_error(403)
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 12000:
                    raise ValueError("Invalid request size.")
                self.reply(ask(model, json.loads(self.rfile.read(n))))
            except (ValueError, TypeError, KeyError) as e:
                self.reply({"error": str(e)}, code=400)

    server = HTTPServer(("127.0.0.1", args.port), Handler)
    print("Open http://" + host, flush=True)
    if args.open:
        webbrowser.open("http://" + host)
    server.serve_forever()
