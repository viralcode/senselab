"""A separate reading specialist trained on noisy in-domain questions plus rehearsal."""

from corpus import rows
from train_reader import W, ROOT, examples, get_scores, batch
from portable_qa import export
from transformers import BertForQuestionAnswering, BertTokenizerFast, BertConfig
from safetensors.torch import load_file, save_file
import torch, random, re, json, collections
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

NAMES = re.compile(r"\b[A-Z][a-z]{2,}\b")
TIME = re.compile(
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand)(?: [a-z]+)? (?:days?|weeks?|months?|hours?|years?|nights?)(?: and \w+ (?:days?|nights?|months?|years?))?\b",
    re.I,
)
VERBS = set(
    "said saw told called went came gave met took had heard stood sat sent did brought spoke spake taught slew began answered made asked saw wrote knew led found put gave lived kept built chose became grew hath spoke sent went killed laid left fell knew turned set struck sang came cried offered called went brought cut began loved caused rose took threw bore gathered gave walked fed made commanded entered placed dwelt sent died read fled begged rose died became saw".split()
)
EXCLUDE = set(ENGLISH_STOP_WORDS) | set(
    "the thy thou then thee thine shall thy unto when for one thus they where book chapter god lord behold nor our all his son day holy your now such sir how and that father king she but yet there said those you what verse will men man upon with".split()
)


def name(s):
    return NAMES.fullmatch(s) and s.lower() not in EXCLUDE


def propose(text, rng):
    w = text.split()
    for m in TIME.finditer(text):
        prior = text[: m.start()].split()[-8:]
        if len(prior) < 4:
            continue
        yield "How long " + " ".join(prior) + "?", m.start(), m.end(), "duration"
    for i in range(1, len(w) - 5):
        if not name(w[i]):
            continue
        left = w[:i]
        right = w[i + 1 :]
        a = len(" ".join(left)) + 1
        b = a + len(w[i])
        n = rng.randint(4, 9)
        if right[0] in VERBS or (right[0].islower() and right[0].endswith("ed")):
            clause = right[:n]
            if w[i] not in clause:
                yield "Who " + " ".join(clause) + "?", a, b, "subject"
        if right[0] in ("is", "was", "the") and (
            "of" in right[:5] or "who" in right[:4]
        ):
            yield "Who " + ("was " if right[0] == "the" else "") + " ".join(
                right[:n]
            ) + "?", a, b, "role"
        if (
            left[-1]
            in (
                "by",
                "from",
                "to",
                "in",
                "at",
                "near",
                "before",
                "against",
                "into",
                "with",
                "unto",
            )
            and len(left) > 4
        ):
            wh = "Where" if left[-1] in ("from", "in", "at", "near", "into") else "Who"
            yield wh + " " + " ".join(left[-n:]) + "?", a, b, "complement"
        if (
            left[-1] in ("of",)
            and len(left) > 3
            and left[-2].lower()
            in (
                "son",
                "mother",
                "brother",
                "child",
                "daughter",
                "wife",
                "father",
                "king",
                "uncle",
                "servant",
                "name",
                "sister",
            )
        ):
            for j in range(i - 3, max(-1, i - 8), -1):
                if name(w[j]) and w[j] != w[i]:
                    prefix = len(" ".join(w[:j])) + int(j > 0)
                    yield "Who was the " + w[i - 2] + " of " + w[
                        i
                    ] + "?", prefix, prefix + len(w[j]), "relation"
                    break


def make():
    data = rows()
    rng = random.Random(623)
    # Guard neighboring source windows and exclude the other evaluation IDs.
    ban = {
        i + j
        for i, _, _ in json.loads((ROOT / "probes.json").read_text())
        for j in range(-5, 6)
    }
    indices = [i for i in range(len(data)) if i not in ban and i % 5 != 1]
    rng.shuffle(indices)
    positives = []
    types = collections.Counter()
    seen = set()
    for i in indices:
        line = " ".join(data[i][4:])
        proposals = list(propose(line, rng))
        if not proposals:
            continue
        rng.shuffle(proposals)
        for q, a, b, k in proposals:
            if q.lower() in seen or line[a:b].lower() in q.lower().split():
                continue
            if (
                types[k]
                >= dict(
                    subject=5500,
                    role=1300,
                    complement=3000,
                    duration=1250,
                    relation=1450,
                )[k]
            ):
                continue
            positives.append((i, q, line[a:b], a))
            types[k] += 1
            seen.add(q.lower())
            break
        if len(positives) >= 11500:
            break
    pool = collections.defaultdict(list)
    for i, _, _, _ in positives:
        pool[data[i][0]].append(i)
    negatives = []
    for i, q, answer, _ in rng.sample(positives, len(positives) // 3):
        options = pool[data[i][0]]
        for _ in range(10):
            j = rng.choice(options)
            if j != i and answer.lower() not in " ".join(data[j][4:]).lower():
                negatives.append((j, q, "", 0))
                break
    records = []
    for i, q, answer, start in positives + negatives:
        records.append(
            dict(
                context=" ".join(data[i][4:]),
                qas=[
                    dict(
                        question=q,
                        answers=(
                            [dict(text=answer, answer_start=start)] if answer else []
                        ),
                    )
                ],
            )
        )
    filename = "train-domain.json"
    (W / filename).write_text(json.dumps(dict(data=[dict(paragraphs=records)])))
    return filename, dict(
        templates=dict(types), positive=len(positives), negative=len(negatives)
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.manual_seed(401)
    rng = random.Random(408)
    filename, stats = make()
    print(stats, flush=True)
    tok = BertTokenizerFast(vocab_file=str(W / "tiny/vocab.txt"), do_lower_case=True)
    train = examples(tok, filename)
    stats["domain_used"] = len(train)
    replay = rng.sample(examples(tok, "train-v2.0.json"), 5500)
    stats["replay"] = len(replay)
    train += replay
    net = BertForQuestionAnswering(
        BertConfig.from_json_file(str(W / "tiny/config.json"))
    )
    net.load_state_dict(load_file(W / "qa-1.safetensors"))
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.00008, fused=True)
    losses = []
    for epoch in range(2):
        rng.shuffle(train)
        loss_epoch = []
        for i in range(0, len(train), 64):
            x, y = batch(train[i : i + 64])
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(
                get_scores(net, x).flatten(0, 1), y.flatten()
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.param_groups[0]["lr"] = 0.00008 if epoch == 0 else 0.000035
            opt.step()
            loss_epoch.append(loss.item())
            if i % 6400 == 0:
                print(epoch, i, loss.item(), flush=True)
        losses.append(sum(loss_epoch) / len(loss_epoch))
        print("mean", losses[-1], flush=True)
    stats["loss"] = losses
    save_file(net.state_dict(), W / "domain.safetensors")
    export(W / "domain.safetensors", ROOT / "domain.gz")
    (ROOT / "domain.json").write_text(json.dumps(stats, indent=2) + "\n")
