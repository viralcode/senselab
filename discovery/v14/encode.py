"""Prepare only the unseen-relation pool. Training data are not used here."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v13"))
from language import Language, W, mask, np, torch, json, time
from relations import Project

if __name__ == "__main__":
    model = Language()
    texts = [mask(s) for s in json.loads((W / "blind.json").read_text())]
    chunks = []
    start = time.time()
    for i in range(0, len(texts), 960):
        chunks.append(model.encode(texts[i : i + 960]))
        print(i + len(chunks[-1]), round(time.time() - start, 1), flush=True)
    x = np.vstack(chunks)
    np.save(W / "blind.mini.npy", x)
    with torch.no_grad():
        np.save(W / "blind.project.npy", Project.read()(torch.from_numpy(x)).numpy())
