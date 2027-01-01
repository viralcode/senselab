"""Checks for segmentation, literal independence, output validation and test separation."""

import unittest

from paths26 import ROOT
from prompts import normalize, restore, split

# isort: split
from benchmark26 import groups
from tune import examples
from variants import expand
from writer26 import assemble


class TestWorkflow(unittest.TestCase):
    def test_slots(self):
        self.assertEqual(
            normalize("Keep numbers above -37"), ("keep numbers above @1@", "-37")
        )
        self.assertEqual(
            normalize("strip K from both ends"), ("strip @1@ from both ends", "K")
        )
        self.assertEqual(restore("v = v[:@1@]", "57"), "v = v[:57]")
        self.assertEqual(restore('s.replace("@1@", "")', "a"), 's.replace("a", "")')
        for text in ["@1@", "keep 2 to 7", "take 01 entries"]:
            with self.assertRaises(ValueError):
                normalize(text)
        with self.assertRaises(ValueError):
            restore("v = v[:@1@]", "a")
        with self.assertRaises(ValueError):
            restore("v = v[:@1@]", None)

    def test_steps(self):
        self.assertEqual(
            split("Copy numbers, THEN sort; count"), ["Copy numbers", "sort", "count"]
        )
        for text in ["sum", "first then then last", ";last", ";".join(["a"] * 17)]:
            with self.assertRaises(ValueError):
                split(text)

    def test_reject_incomplete(self):
        steps = [("a", None), ("b", None)]
        for code in ["", "    return 0", "    v = 1\n", "    return 7 // 0\n"]:
            with self.assertRaises(ValueError):
                assemble(
                    steps,
                    {
                        "a": ("def f(x):\n    v = x\n", 0.9),
                        "b": (code, 0.9 if code != "    return 0" else 0.1),
                    },
                )

    def test_held_out(self):
        suite = dict(groups())
        orig = {r[0] for r in suite["original"]}
        new = {r[0] for r in suite["fresh"]}
        self.assertEqual((len(orig), len(new), len(orig & new)), (16, 128, 0))
        self.assertGreater(min(new), 6_110_000)
        training = dict(expand(examples()))
        for label, rows in suite.items():
            for _, q, _, _ in rows:
                steps = [normalize(p)[0] for p in split(q)]
                self.assertNotIn(q, training)
                if label == "reworded":
                    self.assertTrue(set(steps) - training.keys())
                elif label in ("original", "fresh"):
                    self.assertFalse(set(steps) - training.keys())

    def test_stored_release(self):
        import hashlib
        import json

        report = json.loads((ROOT / "results.json").read_text())
        self.assertEqual(
            report["weights_sha256"],
            hashlib.sha256((ROOT / "workflow.npz").read_bytes()).hexdigest(),
        )
        for key in ["original", "fresh", "independent"]:
            self.assertTrue(all(t["status"] == "pass" for t in report[key]["rows"]))


if __name__ == "__main__":
    unittest.main()
