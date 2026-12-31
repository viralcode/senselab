"""The two frozen language components, shared by all experimental conditions."""

from pathlib import Path
import os, json, time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoModelForSeq2SeqLM, AutoTokenizer

torch.set_num_threads(int(os.getenv("SENSE_THREADS", "4")))
HERE = Path(__file__).resolve().parent
W = HERE.parent / "work"


class Language:
    def __init__(self, adapt=False):
        self.adapt = adapt
        self.token = AutoTokenizer.from_pretrained(W / "mini", local_files_only=True)
        self.encoder = AutoModel.from_pretrained(
            W / "mini", local_files_only=True
        ).eval()
        self.decoder = None

    @torch.inference_mode()
    def encode(self, lines):
        chunks = []
        for i in range(0, len(lines), 96):
            b = self.token(
                lines[i : i + 96],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=96,
            )
            z = self.encoder(**b).last_hidden_state
            chunks.append(F.normalize((z * b.attention_mask.unsqueeze(-1)).sum(1)))
        return torch.cat(chunks).numpy()

    @torch.inference_mode()
    def generate(self, prompts, limit=20):
        if self.decoder is None:
            self.out = AutoTokenizer.from_pretrained(W / "flan", local_files_only=True)
            self.decoder = AutoModelForSeq2SeqLM.from_pretrained(
                W / "flan", local_files_only=True
            ).eval()
            if self.adapt:
                from adapter import attach

                attach(self.decoder)
        result = []
        for i in range(0, len(prompts), 16):
            x = self.out(
                prompts[i : i + 16],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )
            y = self.decoder.generate(
                **x, max_new_tokens=limit, do_sample=False, num_beams=1
            )
            result += self.out.batch_decode(y, skip_special_tokens=True)
        return [v.strip() for v in result]


def mask(s):
    return " ".join(
        s.replace("@first@", " entity A ").replace("@second@", " entity B ").split()
    )


if __name__ == "__main__":
    model = Language()
    for split in ["learn", "blind"]:
        start = time.time()
        text = [mask(s) for s in json.loads((W / (split + ".json")).read_text())]
        chunks = []
        for i in range(0, len(text), 1920):
            chunks.append(model.encode(text[i : i + 1920]))
            print(split, i + len(chunks[-1]), round(time.time() - start, 1), flush=True)
        np.save(W / (split + ".mini.npy"), np.vstack(chunks))
