"""Tests of the complete neural path, including which gradients cross experts."""

import unittest
from pathlib import Path

import torch

from examples24 import HOLD, collection, corrections, fill, lex, records, slots
from measure import predict, suite
from model import Block, Sense
from train import load


class Core(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.net, cls.codec = load(Path(__file__).resolve().parent / "adapted")

    def test_reversible(self):
        for s in [
            "x>= -3.50 and x != 0",
            'a+b  a-b\n   变量 = "λ"',
            "a\tb ☕",
            "5 != 10; 3 <= 4",
        ]:
            self.assertEqual(self.codec.decode(self.codec.encode(s)), s)
        s = "x >= -10.5 and y != 23"
        q, n = slots(s)
        self.assertEqual(fill(q, n), s)
        self.assertIn("-", lex(q)[2])

    def test_no_future_access(self):
        a = torch.tensor([[1, 100, 120, 130], [1, 100, 150, 149]])
        with torch.inference_mode():
            y = self.net(a)
        torch.testing.assert_close(y[0, :2], y[1, :2])

    def test_peer_credit(self):
        for mode in ("connected", "stopped", "independent"):
            model = Block(32, mode)
            hidden = torch.randn(2, 3, 128, requires_grad=True)
            y = model.combine(torch.randn(2, 3, 32), hidden)
            y[:, :, :32].sum().backward()
            self.assertGreater(hidden.grad[:, :, :32].abs().sum().item(), 0)
            self.assertEqual(
                bool(hidden.grad[:, :, 32:].abs().sum() > 0), mode == "connected"
            )

    def test_all_experts_update(self):
        net = Sense(512)
        scores = net(torch.tensor([[1, 280, 311, 2, 300]]))
        torch.nn.functional.cross_entropy(scores[:, -1], torch.tensor([304])).backward()
        for block in net.blocks:
            for grad in block.up.weight.grad.chunk(4):
                self.assertGreater(grad.abs().sum().item(), 0)
            self.assertGreater(block.links.grad.abs().sum().item(), 0)

    def test_separation(self):
        train = records()
        self.assertEqual(len(list(corrections())), 160)
        targets = {y for _, y in train}
        prompts = {q for q, _ in train}
        for i, j in HOLD:
            for sign in [False, True]:
                for wrap in ["list", "sum", "sorted", "min", "max"]:
                    _, c = collection(i, j, wrap, sign, 0)
                    self.assertNotIn(c, targets)
        for q, _ in suite():
            self.assertNotIn(slots(q)[0], prompts)

    def test_discriminate_threshold_directions(self):
        from benchmark import execute, preload

        lib = preload()
        checks = dict(suite())[
            "find the minimum of incremented values of values != -17"
        ]
        wrong = "def solve(values):\n    return min((x + 1 for x in values if x < -17), default=None)\n"
        right = wrong.replace("< -17", "!= -17")
        task = {"test_setup_code": "", "test_list": checks}
        self.assertEqual(len(checks), 15)
        self.assertEqual(execute(lib, wrong, task), "assertion")
        self.assertEqual(execute(lib, right, task), "pass")

    def test_adaptation_separation(self):
        from adapt import augmented

        base_targets = {code for _, code in records()}
        extra = list(augmented())
        self.assertTrue(all(c in base_targets for q, c in extra))
        seen = {q for q, c in extra}
        for style in range(3):
            self.assertFalse(any(slots(q)[0] in seen for q, _ in suite(style)))

    def test_cached_predictions(self):
        for q, op in [
            ("keep values > 5 then sum them", ">"),
            ("keep values < -5 then sum them", "<"),
            ("return a - b", "-"),
        ]:
            code = predict(self.net, self.codec, [q])[0]
            self.assertIn(op, code)
            ids, _ = self.codec.row(slots(q)[0], slots(code)[0])
            with torch.no_grad():
                for i in range(ids.index(2) + 1, len(ids)):
                    token = int(self.net(torch.tensor([ids[:i]]))[0, -1].argmax())
                    self.assertEqual(token, ids[i])


if __name__ == "__main__":
    unittest.main()
