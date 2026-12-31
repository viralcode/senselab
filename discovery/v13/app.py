"""Single-user loopback application. No remote inference, telemetry or file server."""

from http.server import HTTPServer, BaseHTTPRequestHandler
from language import Language
import webbrowser
import argparse, json
from language import HERE, W, mask, torch
from memory import Memory, prompt
from relations import Project, relation_scores, F
import re


def compare(memory, query, examples):
    def marked(s):
        if len(s) > 500 or not re.fullmatch(
            r"[^\[\]]*\[[^\[\]]+\][^\[\]]*\[[^\[\]]+\][^\[\]]*", s
        ):
            raise ValueError("Mark exactly two endpoints in each sentence.")
        tokens = iter(["@first@", "@second@"])
        return mask(re.sub(r"\[[^\[\]]+\]", lambda m: next(tokens), s))

    if not 2 <= len(examples) <= 50:
        raise ValueError("Use two to fifty examples.")
    labels = {}
    texts = [marked(query)]
    for row in examples:
        group, sep, sentence = row.partition("|")
        if not sep or not group.strip():
            raise ValueError("Start each line with a local name followed by |")
        labels.setdefault(group.strip(), []).append(len(texts))
        texts.append(marked(sentence.strip()))
    if len(labels) < 2 or len(set(map(len, labels.values()))) > 1:
        raise ValueError(
            "Use at least two local groups with equal numbers of examples."
        )
    vectors = torch.from_numpy(memory.language.encode(texts))
    q = vectors[:1]
    support = vectors[torch.tensor(list(labels.values()))][None]
    net = Project.read()
    cosine = (F.normalize(support.mean(2), dim=-1) * q[:, None]).sum(-1)
    original = relation_scores(q, support, net, False)
    updated = relation_scores(q, support, net, True)
    return sorted(
        [
            dict(
                group=k,
                centroid=float(cosine[0, i]),
                projected=float(original[0, i]),
                adapted=float(updated[0, i]),
            )
            for i, k in enumerate(labels)
        ],
        key=lambda x: -x["adapted"],
    )


def process(m, req):
    op = req.get("op")
    if op == "history":
        return m.history()
    if op == "teach":
        return m.teach(
            req["question"],
            req["answer"],
            req["source"],
            float(req["trust"]),
            req["correct"],
        )
    if op == "ask":
        q = req["question"]
        if req.get("second"):
            return {"chain": m.chain(q, req["second"])}
        result = m.ask(q)
        scores = m.matrix @ m.language.encode([q])[0]
        notes = []
        for i in scores.argsort()[::-1][:3]:
            notes.extend(m.records(m.keys[i])[::-1])
        alone, rag = m.language.generate([prompt(q), prompt(q, notes[:3])], 48)
        result.update(alone=alone, retrieval=rag)
        return result
    if op == "compare":
        return compare(m, req["query"], req["examples"])
    raise ValueError("Unknown operation.")


def run(memory, port, launch=False):
    host = "127.0.0.1:" + str(port)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, mime="application/json", status=200):
            if mime == "application/json":
                data = json.dumps(data, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            routes = {
                "/": (HERE / "index.html", "text/html; charset=utf-8"),
                "/ui.js": (HERE / "ui.js", "text/javascript"),
            }
            for f in ["adapted.js", "input.js", "predict.js"]:
                routes["/" + f] = (HERE.parent / "next" / f, "text/javascript")
            if self.headers.get("Host") != host or self.path not in routes:
                return self.send_error(404)
            path, typ = routes[self.path]
            self.reply(path.read_bytes(), typ)

        def do_POST(self):
            if (
                self.path != "/api"
                or self.headers.get("Host") != host
                or self.headers.get("Origin") != "http://" + host
                or self.headers.get_content_type() != "application/json"
            ):
                return self.send_error(403)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 65536:
                    raise ValueError("Request too large.")
                self.reply(process(memory, json.loads(self.rfile.read(size))))
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                self.reply({"error": str(e)}, status=400)
            except Exception:
                import traceback

                traceback.print_exc()
                self.reply(
                    {"error": "Local inference failed. Check the terminal."}, status=500
                )

    server = HTTPServer(("127.0.0.1", port), Handler)
    print("Open http://" + host, flush=True)
    if launch:
        webbrowser.open("http://" + host)
    server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8130)
    parser.add_argument("--db", default=str(W / "private-v13.sqlite"))
    parser.add_argument("--open", action="store_true")
    parser.add_argument(
        "--base", action="store_true", help="Use original FLAN decoder weights"
    )
    args = parser.parse_args()
    run(Memory(args.db, Language(adapt=not args.base)), args.port, args.open)
