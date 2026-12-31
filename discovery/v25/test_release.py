"""CPU regression tests for the learning and restart paths."""

import random
import tempfile
import unittest
from pathlib import Path

import torch

from corpus import encode_program, prepare, program, render
from engine import parser, train
from experience import Memory
from inference import increment, open_writer
from network import Network
from reinforce import policy_loss
from stream import Stream


class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.work = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.work.name)
        cls.data = cls.folder / "data"
        prepare(cls.data, 25000, 2, 1)

    @classmethod
    def tearDownClass(cls):
        cls.work.cleanup()

    def test_growth_cache_and_gradients(self):
        torch.manual_seed(12)
        m = Network(30, 32, 2)
        x = torch.randint(0, 30, (1, 15))
        start = m(x)
        m.grow()
        torch.testing.assert_close(m(x), start, rtol=0, atol=0)
        m(x).square().mean().backward()
        for layer in m.blocks:
            for p in [layer.links, layer.branches[0].write.weight, layer.route.weight]:
                self.assertGreater(p.grad.abs().sum().item(), 0)
            with torch.no_grad():
                layer.branches[0].write.weight.normal_(0, 0.01)
        out = m(x)
        cache = [None] * 2
        torch.testing.assert_close(
            increment(m, x[:, :14], cache), out[:, 13], atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            increment(m, x[:, 14:], cache), out[:, -1], atol=1e-5, rtol=1e-5
        )
        changed = x.clone()
        changed[:, -1] = (changed[:, -1] + 1) % 30
        torch.testing.assert_close(m(changed)[:, :-1], out[:, :-1])
        with torch.no_grad():
            self.assertEqual(
                m(torch.zeros((1, 2048), dtype=torch.long)).shape, (1, 2048, 30)
            )

    def test_policy_direction(self):
        torch.manual_seed(8)
        m = Network(16, 32, 1)
        inp = torch.tensor([[1, 2]])

        def margin():
            logits = m(inp)[0, -1]
            return (logits[9] - logits[8]).item()

        before = margin()
        paths = [("", [1, 2], [9]), ("", [1, 2], [8])]
        self.assertEqual(policy_loss(m, paths, [1, 1], 1).item(), 0)
        policy_loss(m, paths, [1, 0], 1).backward()
        torch.optim.SGD(m.parameters(), lr=0.0001).step()
        self.assertGreater(margin(), before)

    def test_memory(self):
        db = self.folder / "memory.sqlite"
        mem = Memory(db)
        with mem.db:
            mem.record("a", "good", 0, [1, 0], "pass", [[8], 0])
            mem.record("b", "bad", 1, [1, 0], "runtime", [[9], 0])
        mem.close()
        mem = Memory(db)
        self.assertEqual(mem.related([1, 0], random.Random(2), 1), [[[8], 0]])
        mem.rewind(1)
        self.assertEqual(mem.stats(), {"pass": 1})
        mem.close()

    def test_data(self):
        stream = Stream(self.data, 113, 12)
        fast = encode_program(stream.codec)
        for uid in range(250):
            parts = program(uid)
            self.assertEqual(fast(parts), stream.codec.row(*render(parts)))
        supervised = sum(
            int((stream.window(i)[1] != -100).sum()) for i in range(stream.size)
        )
        self.assertEqual(supervised, stream.manifest["targets"])
        for i in range(stream.size):
            x, y = stream.window(i)
            self.assertFalse(((x == 2) & (y == -100)).any())
            self.assertFalse(((x == 3) & (y != -100)).any())
        path = self.data / "block-000.ids"
        content = path.read_bytes()
        try:
            path.write_bytes(content[:-4])
            with self.assertRaisesRegex(ValueError, "Damaged"):
                Stream(self.data, 113, 12)
        finally:
            path.write_bytes(content)

    def test_restart(self):
        def run(name, *extra, steps=5):
            args = parser().parse_args(
                [
                    str(self.data),
                    str(self.folder / name),
                    "--length",
                    "256",
                    "--width",
                    "32",
                    "--layers",
                    "1",
                    "--steps",
                    str(steps),
                    "--batch",
                    "2",
                    "--threads",
                    "1",
                    "--accumulate",
                    "2",
                    "--replay",
                    "1",
                    "--threshold",
                    "0",
                    "--patience",
                    "1",
                    "--interval",
                    "1",
                    "--validate",
                    "2",
                    *extra,
                ]
            )
            return train(args)

        a = run("full")
        run("part", "--stop-at", "2")
        b = run("part", "--resume")
        self.assertEqual(a, b)
        self.assertEqual(a["replays"], 4)
        self.assertEqual(len(a["events"]), 1)

        def load(name):
            return torch.load(
                self.folder / name / "resume.pt", map_location="cpu", weights_only=True
            )

        whole = load("full")
        resumed = load("part")
        for key in ["weights", "optimizer", "torch_rng"]:
            torch.testing.assert_close(whole[key], resumed[key], rtol=0, atol=0)
        m, vocab = open_writer(self.folder / "part" / "writer")
        self.assertEqual(m.config["vocab"], len(vocab.words))
        with self.assertRaisesRegex(ValueError, "differs"):
            run("part", "--resume", steps=6)
        state = run("part", "--resume", "--extend", steps=6)
        self.assertEqual(state["step"], 6)
        self.assertEqual(state["cursor"], 24)
        with self.assertRaises(FileExistsError):
            run("part")


if __name__ == "__main__":
    unittest.main()
