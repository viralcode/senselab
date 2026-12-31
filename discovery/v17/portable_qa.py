"""Export BERT-Tiny to portable row-wise int8 and run the exact dequantized model."""

import base64, gzip, json, sys
from pathlib import Path
import torch
import numpy as np
from safetensors.torch import load_file
from transformers import BertConfig, BertForQuestionAnswering
from tokenizers import BertWordPieceTokenizer

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent / "work/v17"


def export(src, dest):
    d = dict(
        vocab=(WORK / "tiny/vocab.txt").read_text().splitlines(),
        config=json.loads((WORK / "tiny/config.json").read_text()),
        weights={},
    )
    for name, p in load_file(src).items():
        a = p.numpy()
        if a.ndim == 1:
            d["weights"][name] = a.tolist()
        else:
            scale = np.maximum(np.abs(a).max(1, keepdims=True), 1e-8) / 127
            q = np.rint(a / scale).clip(-127, 127).astype(np.int8)
            d["weights"][name] = dict(
                cols=a.shape[1],
                scale=scale[:, 0].tolist(),
                data=base64.b64encode(q.tobytes()).decode(),
            )
    assert len(d["vocab"]) == 30522
    dest.write_bytes(
        gzip.compress(
            json.dumps(d, separators=(",", ":")).encode(), mtime=0, compresslevel=5
        )
    )
    print(dest, dest.stat().st_size)


class TinyQA:
    def __init__(self, path=ROOT / "qa.gz"):
        d = json.load(gzip.open(path))
        self.tok = BertWordPieceTokenizer(
            {w: i for i, w in enumerate(d["vocab"])}, lowercase=True
        )
        self.model = BertForQuestionAnswering(BertConfig.from_dict(d["config"])).eval()
        state = {}
        for name, p in d["weights"].items():
            if isinstance(p, list):
                a = np.array(p, dtype=np.float32)
            else:
                a = (
                    np.frombuffer(base64.b64decode(p["data"]), np.int8).reshape(
                        -1, p["cols"]
                    )
                    * np.array(p["scale"], np.float32)[:, None]
                )
            state[name] = torch.from_numpy(a)
        self.model.load_state_dict(state, strict=True)

    @torch.inference_mode()
    def read(self, question, lines):
        prefix = (
            [101] + self.tok.encode(question, add_special_tokens=False).ids[:46] + [102]
        )
        enc = self.tok.encode_batch(lines, add_special_tokens=False)
        n = len(prefix)
        ids = [prefix + p.ids[: 191 - n] + [102] for p in enc]
        size = max(map(len, ids))
        x = torch.tensor([r + [0] * (size - len(r)) for r in ids])
        y = self.model(
            input_ids=x,
            attention_mask=x.ne(0),
            token_type_ids=(torch.arange(size)[None, :] >= n).long().expand_as(x),
        )
        out = []
        for k, (s, p, u) in enumerate(zip(lines, enc, ids)):
            start = y.start_logits[k].numpy()
            end = y.end_logits[k].numpy()
            length = len(u) - 1 - n
            if length <= 0:
                out.append(dict(text="", margin=-1e4))
                continue
            # Maximize the joint score of a contiguous answer up to 30 pieces.
            pos = np.arange(length)
            scores = start[n : n + length, None] + end[None, n : n + length]
            delta = pos[None, :] - pos[:, None]
            scores[(delta < 0) | (delta >= 30)] = -np.inf
            i, j = np.unravel_index(scores.argmax(), scores.shape)
            out.append(
                dict(
                    text=s[p.offsets[i][0] : p.offsets[j][1]],
                    margin=float(scores[i, j] - start[0] - end[0]),
                )
            )
        return out


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else WORK / "qa-2.safetensors"
    dest = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "qa.gz"
    export(src, dest)
    TinyQA(dest)
