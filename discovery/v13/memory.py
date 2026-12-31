"""An append-only local store. Separate evidence by question and source lineage."""

import re
from collections import Counter
import sqlite3, threading
from language import Language, W, torch, np
from beliefs import Vote, graph


def key(text):
    return " ".join(text.casefold().strip().rstrip("?.!").split())


def prompt(question, notes=()):
    context = " ".join(
        "Q: " + x["question"] + " A: " + x["answer"] + "." for x in notes
    )
    return (
        ("Context: " + context + "\n" if context else "")
        + "Question: "
        + question
        + "\nAnswer:"
    )


class Memory:
    def __init__(self, path=None, language=None):
        self.db = sqlite3.connect(
            str(path or W / "private-v13.sqlite"), check_same_thread=False
        )
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        self.language = language or Language()
        self.vote = Vote.load()
        self.db.executescript("""
          CREATE TABLE IF NOT EXISTS reports(
           id INTEGER PRIMARY KEY, topic TEXT, question TEXT, answer TEXT,
           source TEXT, trust REAL, active INTEGER, correction INTEGER,
           theta BLOB, created TEXT DEFAULT CURRENT_TIMESTAMP
          );
          CREATE INDEX IF NOT EXISTS active_reports ON reports(topic,active);
          CREATE TABLE IF NOT EXISTS topics(topic TEXT PRIMARY KEY, embedding BLOB);
        """)
        self.refresh()

    @staticmethod
    def tokens(q):
        generic = set(
            "a an and are at by did do does for from has have how in is it of on or the to was were what which who where when whose name please tell me belongs assigned serves leads station number access code".split()
        )
        return {
            w
            for w in re.findall(r"\w+", key(q))
            if (len(w) >= 2 or w.isnumeric()) and w not in generic
        }

    def anchored(self, question, topic):
        if key(question) == topic:
            return True
        overlap = self.tokens(question) & self.tokens(topic)
        return any(
            self.counts[word] <= max(1, len(self.keys) * 0.02) for word in overlap
        )

    def refresh(self):
        rows = self.db.execute(
            "SELECT topic,embedding FROM topics ORDER BY rowid"
        ).fetchall()
        self.keys = [r[0] for r in rows]
        self.counts = Counter(word for k in self.keys for word in self.tokens(k))
        self.matrix = (
            np.stack([np.frombuffer(r[1], np.float32) for r in rows])
            if rows
            else np.empty((0, 384), np.float32)
        )

    def records(self, k):
        return [
            dict(r)
            for r in self.db.execute(
                "SELECT * FROM reports WHERE topic=? AND active=1 ORDER BY id", (k,)
            )
        ]

    def history(self):
        with self.lock:
            return [
                dict(r)
                for r in self.db.execute(
                    "SELECT id,question,answer,source,trust,active,correction,created FROM reports ORDER BY id DESC"
                )
            ]

    def tensors(self, rows):
        names = {key(r["answer"]) for r in rows}
        ids = {a: i for i, a in enumerate(sorted(names))}
        v = torch.tensor([[ids[key(r["answer"])] for r in rows]])
        p = torch.tensor([[r["trust"] for r in rows]], dtype=torch.float)
        w = torch.stack(
            [
                torch.from_numpy(np.frombuffer(r["theta"], np.float32).copy())
                for r in rows
            ]
        )[None]
        return p, v, w

    def teach(self, question, answer, source="me", trust=0.8, correct=False):
        return self.batch([(question, answer, source, trust, correct)])[0]

    def batch(self, items):
        with self.lock:
            if not items:
                return []
            pending = {}
            known = set(self.keys)
            for q, a, s, t, c in items:
                if (
                    not all(isinstance(v, str) and key(v) for v in [q, a, s])
                    or len(q) > 300
                    or len(a) > 160
                    or len(s) > 80
                ):
                    raise ValueError("Check question, answer or source.")
                if not 0.5 <= float(t) <= 1 or not isinstance(c, bool):
                    raise ValueError(
                        "Trust must be between 0.5 and 1 and correction must be boolean."
                    )
                if key(q) not in known:
                    pending[key(q)] = q.strip()
            embeddings = self.language.encode(list(pending.values())) if pending else []
            ids = []
            changed = set()
            with self.db:
                self.db.executemany(
                    "INSERT INTO topics VALUES(?,?)",
                    [(k, e.tobytes()) for k, e in zip(pending, embeddings)],
                )
                for q, a, s, t, c in items:
                    k = key(q)
                    s = key(s)
                    if c:
                        self.db.execute(
                            "UPDATE reports SET active=0 WHERE topic=?", (k,)
                        )
                    else:
                        prev = self.db.execute(
                            "SELECT * FROM reports WHERE topic=? AND source=? AND active=1",
                            (k, s),
                        ).fetchone()
                        if (
                            prev
                            and key(prev["answer"]) == key(a)
                            and prev["trust"] == float(t)
                        ):
                            ids.append(prev["id"])
                            continue
                        self.db.execute(
                            "UPDATE reports SET active=0 WHERE topic=? AND source=?",
                            (k, s),
                        )
                    cur = self.db.execute(
                        "INSERT INTO reports(topic,question,answer,source,trust,active,correction,theta) VALUES(?,?,?,?,?,1,?,?)",
                        (
                            k,
                            q.strip(),
                            a.strip(),
                            s,
                            float(t),
                            int(c),
                            self.vote.seed.numpy().tobytes(),
                        ),
                    )
                    ids.append(cur.lastrowid)
                    changed.add(k)
                # Batch independent keys with equal numbers of reports. No padding or cross-topic gradients.
                groups = {}
                for k in sorted(changed):
                    r = self.records(k)
                    if len(r) > 64:
                        raise ValueError(
                            "At most 64 active independent sources per question."
                        )
                    groups.setdefault(len(r), []).append(r)
                for group in groups.values():
                    p, v, w = [
                        torch.cat(seq) for seq in zip(*(self.tensors(r) for r in group))
                    ]
                    learned = self.vote.tune(p, v, w)
                    self.db.executemany(
                        "UPDATE reports SET theta=? WHERE id=?",
                        [
                            (state.numpy().tobytes(), r["id"])
                            for rows, states in zip(group, learned)
                            for r, state in zip(rows, states)
                        ],
                    )
            if pending:
                self.refresh()
            return ids

    def resolve(self, k, mode="graph"):
        rows = self.records(k)
        p, v, w = self.tensors(rows)
        if mode == "shared":
            w = self.vote.seed.expand_as(w)
        if mode == "vote":
            scores = (graph(v).clamp(min=0) @ p.unsqueeze(-1)).squeeze(-1)[0].tolist()
        else:
            scores = self.vote(w, p, graph(v), mode != "isolated")[0].sigmoid().tolist()
        for r, score in zip(rows, scores):
            del r["theta"]
            r["score"] = round(score, 6)
        ranked = sorted(rows, key=lambda r: (r["score"], r["id"]), reverse=True)
        top = ranked[0]
        rival = next(
            (r for r in ranked if key(r["answer"]) != key(top["answer"])), None
        )
        tie = bool(rival and top["score"] - rival["score"] < 0.1)
        return top, ranked, tie

    def lookup(self, vector, mode="graph", minimum=0.48):
        if not self.keys:
            return None, [], 0.0, "empty memory"
        sim = self.matrix @ vector
        i = int(sim.argmax())
        k = self.keys[i]
        top, ranked, tie = self.resolve(k, mode)
        reason = (
            "weak match" if sim[i] < minimum else "conflicting reports" if tie else None
        )
        return top, ranked, float(sim[i]), reason

    def ask(self, question):
        with self.lock:
            if (
                not isinstance(question, str)
                or not key(question)
                or len(question) > 300
            ):
                raise ValueError("Use a question up to 300 characters.")
            v = self.language.encode([question])[0]
            top, ranked, sim, reason = self.lookup(v)
            if not reason and not self.anchored(question, top["topic"]):
                reason = "no distinctive shared term"
            result = {
                "question": question,
                "evidence": ranked,
                "similarity": round(sim, 4),
                "abstained": reason,
            }
            if reason:
                result["answer"] = None
                return result
            answer = self.language.generate([prompt(question, [top])], 48)[0]
            # Never silently substitute an evidence string for the actual decoded text.
            result.update(
                answer=answer, agrees_with_record=key(answer) == key(top["answer"])
            )
            return result

    def chain(self, first, second):
        if second.count("{}") != 1:
            raise ValueError("The second question needs one {} placeholder.")
        with self.lock:
            steps = [self.ask(first)]
            if steps[0].get("agrees_with_record"):
                steps.append(self.ask(second.replace("{}", steps[0]["answer"])))
            return steps
