import unittest, tempfile
from pathlib import Path
from memory import Memory
from language import np, torch, W, json
from beliefs import Vote, graph, samples


class Tiny:
    def encode(self, texts):
        z = np.zeros((len(texts), 384), np.float32)
        for i, t in enumerate(texts):
            z[i, ord(t[0])] = 1
        return z

    def generate(self, *args):
        return ["deliberately different"]


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "temp.sqlite"
        self.m = Memory(self.path, Tiny())

    def tearDown(self):
        self.m.db.close()
        self.temp.cleanup()

    def test_empty_and_mismatch(self):
        self.assertIsNotNone(self.m.ask("Where?")["abstained"])
        self.m.teach("Where?", "Paris")
        self.assertFalse(self.m.ask("Where?")["agrees_with_record"])
        self.assertEqual(self.m.ask("Where?")["answer"], "deliberately different")
        self.assertEqual(self.m.ask("How?")["abstained"], "weak match")
        self.assertEqual(len(self.m.chain("Where?", "Who is in {}?")), 1)

    def test_duplicate_and_conflict(self):
        m = self.m
        q = "Station?"
        a = m.teach(q, "North", "one")
        self.assertEqual(m.teach(q, "North", "ONE"), a)
        self.assertEqual(len(m.history()), 1)
        m.teach(q, "South", "two")
        self.assertEqual(m.ask(q)["abstained"], "conflicting reports")
        m.teach(q, "North", "two")
        self.assertEqual(len(m.records("station")), 2)
        self.assertFalse(m.ask(q)["abstained"])

    def test_training_and_reload(self):
        m = self.m
        m.teach("Who?", "Bob", "first", 0.94)
        state = m.records("who")[0]["theta"]
        self.assertNotEqual(state, m.vote.seed.numpy().tobytes())
        m.teach("Who?", "Sam", "second", 0.56)
        self.assertNotEqual(state, m.records("who")[0]["theta"])
        m.teach("Who?", "Nina", "curator", 0.95, True)
        m.db.close()
        self.m = Memory(self.path, Tiny())
        self.assertEqual(len(self.m.history()), 3)
        self.assertEqual([r["answer"] for r in self.m.records("who")], ["Nina"])
        self.assertEqual(self.m.history()[0]["correction"], 1)

    def test_transaction(self):
        with self.assertRaises(ValueError):
            self.m.batch([("Q", "A", str(i), 0.9, False) for i in range(65)])
        self.assertEqual(self.m.history(), [])
        self.assertEqual(self.m.keys, [])

    def test_peer_gradients(self):
        net = Vote.load()
        z = net.seed.repeat(1, 3, 1).requires_grad_()
        p = torch.tensor([[0.88, 0.71, 0.61]])
        edges = graph(torch.tensor([[0, 0, 1]]))
        for link in [False, True]:
            g = torch.autograd.grad(net(z, p, edges, link)[0, 0], z)[0]
            self.assertEqual(bool((g[0, 1:].norm(dim=1) > 0).all()), link)


if __name__ == "__main__":
    unittest.main()
