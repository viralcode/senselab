"""Fine-tune Google BERT Tiny on SQuAD 2.0. CPU, no remote code."""

import os, json, time, re, string, random, math
from pathlib import Path
from collections import Counter
import numpy as np

os.environ["TOKENIZERS_PARALLELISM"] = "true"
os.environ.setdefault("RAYON_NUM_THREADS", "3")
import torch
from transformers import BertForQuestionAnswering, BertTokenizerFast
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent
W = ROOT.parent / "work/v17"
torch.set_num_threads(int(os.getenv("QA_THREADS", "4")))
torch.set_num_interop_threads(1)
SEED = 4717


def examples(tokenizer, name, cap=192):
    raw = json.loads((W / name).read_bytes())["data"]
    items = []
    contexts = []
    for article in raw:
        for para in article["paragraphs"]:
            idx = len(contexts)
            contexts.append(para["context"])
            for q in para["qas"]:
                items.append((idx, q["question"], q["answers"]))
    core = tokenizer.backend_tokenizer
    core.no_truncation()
    core.no_padding()
    pars = core.encode_batch(contexts, add_special_tokens=False)
    out = []
    rng = random.Random(SEED)
    skipped = 0
    for start in range(0, len(items), 2048):
        small = items[start : start + 2048]
        qtok = core.encode_batch([q for _, q, _ in small], add_special_tokens=False)
        for (p, q, answers), t in zip(small, qtok):
            enc = pars[p]
            question = t.ids[:46]
            cut = len(question) + 2
            window = cap - cut - 1
            source = enc.ids
            a = b = 0
            offset = 0
            if answers and name.startswith("train"):
                gold = answers[0]
                i = gold["answer_start"]
                lo = enc.char_to_token(i)
                hi = enc.char_to_token(i + len(gold["text"]) - 1)
                if lo is None or hi is None or hi - lo >= window:
                    skipped += 1
                    continue
                if len(source) > window:
                    offset = rng.randint(
                        max(0, hi - window + 1), min(len(source) - window, lo)
                    )
                a = lo - offset + cut
                b = hi - offset + cut
            elif name.startswith("train"):
                offset = rng.randint(0, max(0, len(source) - window))
            tokens = [101] + question + [102] + source[offset : offset + window] + [102]
            extra = (
                None
                if name.startswith("train")
                else (contexts[p], enc.offsets[:window], [a["text"] for a in answers])
            )
            out.append((tokens, cut, a, b, extra))
    print(name, "loaded", len(out), "skipped", skipped, flush=True)
    return out


def batch(data):
    n = max(len(v[0]) for v in data)
    array = np.zeros((len(data), n), dtype=np.int64)
    for i, item in enumerate(data):
        array[i, : len(item[0])] = item[0]
    x = torch.from_numpy(array)
    seg = (torch.arange(n) >= torch.tensor([v[1] for v in data])[:, None]).long()
    return dict(input_ids=x, token_type_ids=seg, attention_mask=x.ne(0)), torch.tensor(
        [[v[2], v[3]] for v in data]
    )


def get_scores(net, x):
    y = net(**x)
    logits = torch.stack((y.start_logits, y.end_logits), 1)
    bad = x["token_type_ids"].eq(0) | x["input_ids"].eq(102) | (~x["attention_mask"])
    bad[:, 0] = False
    return logits.masked_fill(bad[:, None], -1e4)


def normalize(a):
    return re.sub(
        r"\b(a|an|the)\b",
        " ",
        a.lower().translate(str.maketrans("", "", string.punctuation)),
    ).split()


def score(pred, answers):
    a = normalize(pred)
    em = f1 = 0.0
    for gold in answers or [""]:
        b = normalize(gold)
        em = max(em, float(a == b))
        f1 = max(
            f1,
            (
                2 * sum((Counter(a) & Counter(b)).values()) / (len(a) + len(b))
                if a or b
                else 1.0
            ),
        )
    return em, f1


@torch.inference_mode()
def evaluate(net, data):
    net.eval()
    answerable = []
    negative = []
    forced = []
    correct = []
    attempt = 0
    for start in range(0, len(data), 64):
        part = data[start : start + 64]
        x, _ = batch(part)
        logits = get_scores(net, x)
        vals, inds = logits[:, :, 1:].topk(12)
        spans = inds[:, 1, None, :] - inds[:, 0, :, None]
        pair = (vals[:, 0, :, None] + vals[:, 1, None, :]).masked_fill(
            (spans < 0) | (spans > 29), -1e4
        )
        best, loc = pair.flatten(1).max(1)
        confidence = best - logits[:, :, 0].sum(1)
        for j, (_, cut, _, _, (context, offsets, answers)) in enumerate(part):
            left = int(inds[j, 0, loc[j] // 12]) + 1 - cut
            right = int(inds[j, 1, loc[j] % 12]) + 1 - cut
            pred = (
                context[offsets[left][0] : offsets[right][1]]
                if 0 <= left <= right < len(offsets)
                else ""
            )
            if answers:
                forced.append(score(pred, answers))
            if confidence[j] <= 0:
                pred = ""
            else:
                attempt += 1
            metrics = score(pred, answers)
            (answerable if answers else negative).append(metrics)
            correct.append(metrics)
    return {
        "n": len(data),
        "answered": attempt,
        "answerable": len(answerable),
        "em_f1": np.mean(correct, 0).tolist(),
        "answerable_em_f1": np.mean(answerable, 0).tolist(),
        "forced_answerable_em_f1": np.mean(forced, 0).tolist(),
        "abstain_on_unanswerable": float(np.mean(negative, 0)[0]) if negative else None,
    }


if __name__ == "__main__":
    torch.manual_seed(SEED)
    random.seed(SEED)
    tok = BertTokenizerFast(vocab_file=str(W / "tiny/vocab.txt"), do_lower_case=True)
    model = BertForQuestionAnswering.from_pretrained(W / "tiny", local_files_only=True)
    print("params", sum(p.numel() for p in model.parameters()))
    t = time.monotonic()
    train = examples(tok, "train-v2.0.json")
    dev = examples(tok, "dev-v2.0.json", 384)
    print("ready", time.monotonic() - t, flush=True)
    order = sorted(range(len(train)), key=lambda i: len(train[i][0]))
    bs = 64
    epochs = int(os.getenv("QA_EPOCHS", "2"))
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.00024, weight_decay=0.01, fused=True
    )
    total = math.ceil(len(train) / bs) * epochs
    stats = {
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_n": len(train),
        "epochs": [],
    }
    step = 0
    for epoch in range(epochs):
        batches = []
        for i in range(0, len(order), bs * 12):
            chunk = order[i : i + bs * 12]
            random.shuffle(chunk)
            batches.extend([chunk[j : j + bs] for j in range(0, len(chunk), bs)])
        random.shuffle(batches)
        model.train()
        losses = []
        for indices in batches:
            step += 1
            lr = 0.00020 * min(1, step / 125, max(0.12, (total - step) / (total - 125)))
            opt.param_groups[0]["lr"] = lr
            x, y = batch([train[i] for i in indices])
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(
                get_scores(model, x).flatten(0, 1), y.flatten()
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
            if step in (1, 10, 30) or step % 125 == 0:
                print(
                    "step",
                    step,
                    "of",
                    total,
                    "loss",
                    round(np.mean(losses[-100:]), 4),
                    "sec",
                    round(time.monotonic() - t, 1),
                    flush=True,
                )
        save_file(model.state_dict(), W / f"qa-{epoch+1}.safetensors")
        print("epoch complete", epoch + 1, time.monotonic() - t, flush=True)
        metrics = evaluate(model, dev)
        stats["epochs"].append({"mean_train_loss": np.mean(losses), "dev": metrics})
        print("metrics", metrics, flush=True)
        (W / "qa.json").write_text(json.dumps(stats, indent=2) + "\n")
