"""Small checks for release provenance, decoder equivalence and peer gradients."""

import unittest, json, subprocess
from pathlib import Path
import torch
from data29 import ROOT, features, build, fingerprint
from runtime29 import infer, load
from train29 import Writer
from transfer import grid


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.meta = load(ROOT / "writer29")

    def test_data(self):
        rows, _ = build()
        self.assertEqual(fingerprint(rows), self.meta["statistics"]["sha256"])
        self.assertFalse({c for q, c in rows} & {c for _, c, _ in grid(True)})
        self.assertEqual(len(set(c for q, c in rows)), 2337)

    def test_peer_gradient(self):
        m = Writer(15, 15)
        x = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
        y = torch.tensor([[1, 3, 0], [2, 4, 0]])
        m(x, y)[0].backward()
        self.assertTrue(torch.all(m.links.grad.abs().sum(0) > 0))
        self.assertGreater(m.peers.weight.grad.norm().item(), 0)
        self.assertGreater(m.route.weight.grad.norm().item(), 0)

    def test_tokens(self):
        import numpy as np

        m = Writer(len(self.meta["words"]), len(self.meta["tokens"])).eval()
        with np.load(ROOT / "writer29.npz") as arrays:
            state = {
                k: torch.tensor(v, dtype=torch.float32) * self.meta["scales"].get(k, 1)
                for k, v in arrays.items()
            }
            m.load_state_dict(state, strict=False)
        # A teacher-forced pass in PyTorch must reproduce every greedy JS token.
        wi = {w: i + 1 for i, w in enumerate(self.meta["words"])}
        qs = [
            "create a search for a 2d array",
            "create a while loop",
            "reverse a string",
            "sum of numbers",
            "take the first column then exclude zeros then sort in descending order",
        ]
        from data29 import pieces

        with torch.no_grad():
            for q, output in zip(qs, infer(ROOT / "writer29", qs), strict=True):
                x = torch.tensor([[wi[w] for w in features(q) if w in wi]])
                y = torch.tensor(
                    [
                        [
                            self.meta["tokens"].index(t)
                            for t in pieces(output[0]["code"])
                        ]
                        + [0]
                    ]
                )
                self.assertEqual(m(x, y)[1].item(), 0, q)

    def test_adaptation(self):
        result = json.loads(
            subprocess.check_output(
                ["node", str(ROOT / "learning.cjs")],
                text=True,
                input=json.dumps(self.meta),
            )
        )
        self.assertEqual(result, json.loads((ROOT / "learning.json").read_text()))
        self.assertTrue(
            all(r["after"] and r["end"] < r["start"] for r in result["history"])
        )

    def test_reports(self):
        for f in ["control", "results"]:
            report = json.loads((ROOT / (f + ".json")).read_text())
            for group, count in [
                ("grid", 36),
                ("human", 164),
                ("mbpp", 500),
                ("fresh", 40),
            ]:
                self.assertEqual(len(report[group]["records"]), count)
                self.assertEqual(
                    sum(report[group]["first"]["outcomes"].values()), count
                )
                if f == "results" and group in ["fresh", "mbpp"]:
                    self.assertEqual(
                        sum(report[group]["assisted"]["outcomes"].values()), count
                    )


if __name__ == "__main__":
    unittest.main()
