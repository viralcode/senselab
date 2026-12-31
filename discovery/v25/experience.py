"""Durable outcomes and similarity-weighted replay for training. No stored answers at inference."""

import json
import math
import sqlite3


class Memory:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("""CREATE TABLE IF NOT EXISTS attempts (
          id INTEGER PRIMARY KEY, prompt TEXT, draft TEXT, episode INTEGER,
          features TEXT, outcome TEXT, example TEXT)""")
        self.db.execute(
            "CREATE INDEX IF NOT EXISTS matching ON attempts(outcome,episode)"
        )

    def record(self, prompt, draft, episode, features, status, example):
        self.db.execute(
            "INSERT INTO attempts VALUES(NULL,?,?,?,?,?,?)",
            (prompt, draft, episode, json.dumps(features), status, json.dumps(example)),
        )

    def related(self, features, rng, k=2):
        # Similarity is computed on frozen, normalized prompt embeddings. Replay
        # chooses completed attempts from other episodes, with no test prompts.
        pool = self.db.execute(
            "SELECT features,example FROM attempts WHERE outcome='pass' ORDER BY id DESC LIMIT 1024"
        ).fetchall()
        if not pool:
            return []
        links = []
        for f, code in pool:
            sim = sum(a * b for a, b in zip(json.loads(f), features, strict=True))
            links.append((math.exp(5 * sim), code))
        return [
            json.loads(c)
            for c in rng.choices(
                [c for w, c in links], weights=[w for w, c in links], k=k
            )
        ]

    def rewind(self, episode):
        with self.db:
            self.db.execute("DELETE FROM attempts WHERE episode>=?", (episode,))

    def stats(self):
        return dict(
            self.db.execute("SELECT outcome,count(*) FROM attempts GROUP BY outcome")
        )

    def close(self):
        self.db.close()
