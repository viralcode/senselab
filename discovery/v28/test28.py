"""Fast release invariants and regression tests, without downloading any data."""

import unittest
import json
import subprocess
import torch
from direct import ROOT, open_writer, generate
from instructions import combos, instructions
from score import batch_drafts
from policy import Policy


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model, cls.codec = open_writer(ROOT / "direct")

    def test_no_canonical_code_leak(self):
        answers = {c for _, c in instructions()}
        held = {c for _, c, _ in combos(True)}
        self.assertEqual(len(held), 41)
        self.assertFalse(answers & held)

    def test_batch(self):
        qs = [
            "create a while loop",
            "create a search for a 2d array",
            "create a factorial function",
            "keep even numbers then triple each then sort ascending",
        ]
        self.assertEqual(
            batch_drafts(self.model, self.codec, qs),
            [generate(self.model, self.codec, q)[0] for q in qs],
        )
        with self.assertRaises(ValueError):
            generate(self.model, self.codec, "x " * 500)

    def test_expert_gradients(self):
        m = Policy(79)
        h = torch.randn(8, 79)
        m(h).square().sum().backward()
        self.assertTrue(torch.all(m.links.grad.abs().sum(0) > 0))
        self.assertTrue(torch.all(m.up.weight.grad.reshape(4, -1).abs().sum(1) > 0))

    def test_js(self):
        subprocess.run(["node", "test28.cjs"], check=True, cwd=ROOT)


if __name__ == "__main__":
    unittest.main()
