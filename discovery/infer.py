"""Unlabelled inference on the validation pool. Do not load the score file here."""

from train import W, torch, Memory, inputs, np
import json
import re
from scipy.sparse import csr_matrix


def neighbors(label, a, extra=None):
    n = a.shape[0]
    pairs = []
    foreign = []
    for i in range(0, n, 256):
        s = a[i : i + 256] @ a.T
        if hasattr(s, "toarray"):
            s = s.toarray()
        if extra is not None:
            s = 0.5 * s + 0.5 * (extra[i : i + 256] @ extra.T)
        rows = np.arange(len(s))
        s[rows, i + rows] = -np.inf
        idx = np.argpartition(-s, 14, axis=1)[:, :15]
        idx = np.take_along_axis(
            idx, (-np.take_along_axis(s, idx, axis=1)).argsort(axis=1), axis=1
        )
        pair = np.stack((idx, np.take_along_axis(s, idx, axis=1)), axis=-1)
        pairs.append(pair)
        s[phrases[i : i + len(s), None] == phrases[None, :]] = -np.inf
        foreign.append(s.argmax(axis=1))
    np.vstack(pairs).astype("f").tofile(W / (label + ".knn"))
    np.save(W / (label + ".novel.npy"), np.concatenate(foreign))
    print(label, "calculated", n, "neighbors", flush=True)


def phrase(text):
    parts = re.split(r"@first@|@second@", text.lower())
    return " ".join(re.findall("[a-z]+", parts[1]))


for split, prefix in [("blind", ""), ("auto", "auto_")]:
    texts = json.load(open(W / (split + ".json")))
    _, phrases = np.unique([phrase(x) for x in texts], return_inverse=True)
    data = inputs(split)
    i, v, r, s = [x.numpy() for x in data]
    a = csr_matrix(
        (v.ravel().copy(), i.ravel().copy(), np.arange(0, (len(i) + 1) * 64, 64)),
        shape=(len(i), 16384),
    )
    a.eliminate_zeros()
    assert not np.shares_memory(a.data, v) and not np.shares_memory(a.indices, i)
    neighbors(prefix + "lexical", a)
    for label in ["connected", "isolated"]:
        model = Memory(label == "connected")
        model.load_state_dict(
            {k: torch.from_numpy(v) for k, v in np.load(label + ".npz").items()}
        )
        z = model.infer(data).numpy()
        neighbors(prefix + label, z)
        if label == "connected":
            neighbors(prefix + "hybrid", a, z)
            if split == "blind":
                neighbors("cut", model.infer(data, True).numpy())
                np.save(W / "blind.npy", z)
                json.dump(
                    {"first": z[:6].tolist(), "neighbors": r[:6].tolist()},
                    open("reference.json", "w"),
                    separators=(",", ":"),
                )
