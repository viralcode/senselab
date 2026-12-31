"""Loopback service for local evidence ranking, extractive QA and verified quotes."""

from http.server import HTTPServer, BaseHTTPRequestHandler
import json, argparse, webbrowser, gzip, re
from reader import ROOT, load, generate, valid, instruction
from language import Language
from build import CORPUS, html


def ask(req):
    if not isinstance(req, dict):
        raise ValueError("Invalid request")

    def passage(i):
        if type(i) != int or not 0 <= i < len(rows):
            raise ValueError("Invalid index")
        return " ".join(rows[i][4:])

    action = req["action"]
    if action == "extract":
        line = passage(req["id"])
        cue = req["cue"]
        if not isinstance(cue, str) or cue not in line.split():
            raise ValueError("Unknown word")
        answer = generate(*reader, [instruction(cue, line)])[0]
        return {"text": answer if valid(answer, line, cue) else ""}
    q = req["q"]
    ids = req["ids"]
    if (
        not isinstance(q, str)
        or not q.strip()
        or len(q) > 720
        or not isinstance(ids, list)
        or not 1 <= len(ids) <= 128
    ):
        raise ValueError("Invalid question")
    lines = list(map(passage, ids))
    if action == "rerank":
        x = lm.encode([q, *lines])
        return {"scores": (x[1:] @ x[0]).tolist()}
    if action != "answer" or len(ids) > 22:
        raise ValueError("Unknown operation")
    # Keep generated words only when they occur as an exact span of an actual displayed excerpt.
    prompts = [
        f"Answer the question using the passage. Copy the answer from the passage. Question: {q} Passage: {s}"
        for s in lines[:6]
    ]
    answers = lm.generate(prompts, limit=36)
    for i, (s, answer) in enumerate(zip(lines, answers)):
        a = answer.strip(' .,"')
        if (
            len(a) < 2
            or a.lower()
            in ["no", "yes", "none", "unknown", "unanswerable", "true", "false"]
            or a.casefold() in q.casefold()
        ):
            continue
        match = re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", s, re.I)
        if not match:
            continue
        if q.strip().lower().startswith("who "):
            # Require a second distinct window containing the proposed name.
            if (
                sum(
                    bool(re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", line, re.I))
                    for line in lines
                )
                < 2
            ):
                continue
        return {"text": match.group(), "position": i}
    return {"text": ""}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8160)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    host = "127.0.0.1:" + str(args.port)
    page = html().encode()
    rows = json.load(gzip.open(CORPUS / "passages.json.gz"))
    reader = load()
    lm = Language(adapt=False)
    lm.generate(["Hello"], limit=2)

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
                "default-src 'self'; img-src 'self' data: blob:; media-src 'self' data: blob:; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'",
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
                self.reply(ask(json.loads(self.rfile.read(n))))
            except (ValueError, TypeError, KeyError) as e:
                self.reply({"error": str(e)}, code=400)

    server = HTTPServer(("127.0.0.1", args.port), Handler)
    print("Open http://" + host, flush=True)
    if args.open:
        webbrowser.open("http://" + host)
    server.serve_forever()
