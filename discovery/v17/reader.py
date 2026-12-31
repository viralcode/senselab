"""Train and test an optional grounded quotation adapter for the desktop app."""

import sys, json, gzip, random, re, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "v13"))
from language import AutoModelForSeq2SeqLM, AutoTokenizer, torch, W
from adapter import attach
from safetensors.torch import save_file, load_file


def instruction(cue, text):
    return f"Copy 14 words starting with {cue} from the passage. Passage: {text}"


def corpus():
    rows = json.load(gzip.open(ROOT.parents[1] / "readings/passages.json.gz"))
    groups = {}
    for row in rows:
        groups.setdefault(row[0], []).append(" ".join(row[4:]))
    rng = random.Random(681)
    train = []
    test = []
    for group, values in groups.items():
        rng.shuffle(values)
        for i, line in enumerate(values[:64]):
            words = line.split()
            starts = [
                k
                for k, w in enumerate(words[:51])
                if len(w) > 4 and words.count(w) == 1 and w.isalpha()
            ]
            if not starts:
                continue
            k = rng.choice(starts)
            item = (
                instruction(words[k], line),
                " ".join(words[k : k + 14]),
                line,
                words[k],
            )
            (test if i < 6 else train).append(item)
    rng.shuffle(train)
    return train, test


def make():
    tok = AutoTokenizer.from_pretrained(W / "flan", local_files_only=True)
    model = attach(
        AutoModelForSeq2SeqLM.from_pretrained(W / "flan", local_files_only=True), True
    )
    return tok, model


def load():
    tok, model = make()
    data = load_file(ROOT / "reader.safetensors")
    with torch.no_grad():
        for k, p in model.named_parameters():
            if p.requires_grad:
                p.copy_(data.pop(k))
    assert not data
    return tok, model.eval()


def valid(output, line, cue):
    return (
        len(output.split()) >= 6
        and output.split()[0].casefold() == cue.casefold()
        and (" " + output.casefold() + " ") in (" " + line.casefold() + " ")
    )


@torch.inference_mode()
def generate(tok, model, prompts):
    x = tok(prompts, padding=True, truncation=True, max_length=192, return_tensors="pt")
    out = model.generate(**x, max_new_tokens=35, num_beams=1, do_sample=False)
    return [v.strip() for v in tok.batch_decode(out, skip_special_tokens=True)]


def evaluate(tok, model, rows):
    stats = dict(n=len(rows), exact=0, verified=0)
    for i in range(0, len(rows), 16):
        batch = rows[i : i + 16]
        results = generate(tok, model, [r[0] for r in batch])
        for output, (_, gold, line, cue) in zip(results, batch):
            stats["exact"] += int(gold == output)
            stats["verified"] += int(valid(output, line, cue))
    print(stats, flush=True)
    return stats


if __name__ == "__main__":
    torch.manual_seed(18)
    train, test = corpus()
    tok, model = make()
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    stats = {
        "train": len(train),
        "parameters": sum(p.numel() for p in params.values()),
        "base": evaluate(tok, model, test),
    }
    opt = torch.optim.AdamW(params.values(), lr=0.002)
    start = time.time()
    for i in range(0, len(train), 16):
        batch = train[i : i + 16]
        x = tok([r[0] for r in batch], padding=True, return_tensors="pt")
        y = tok([r[1] for r in batch], padding=True, return_tensors="pt").input_ids
        loss = model(**x, labels=y.masked_fill(y == 0, -100), use_cache=False).loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
        opt.step()
        if i % 128 == 0:
            print(i, loss.item(), time.time() - start, flush=True)
    save_file({k: p.detach() for k, p in params.items()}, ROOT / "reader.safetensors")
    stats["adapted"] = evaluate(tok, model, test)
    (ROOT / "reader.json").write_text(json.dumps(stats, indent=2) + "\n")
