"""Evaluate the shipped quantized weights with the browser's 192-token window."""

import json
from train_reader import batch, get_scores, examples, score
from portable_qa import TinyQA, ROOT, WORK
import torch
import numpy as np
from transformers import BertTokenizerFast


@torch.inference_mode()
def run():
    reader = TinyQA()
    tokenizer = BertTokenizerFast(
        vocab_file=str(WORK / "tiny/vocab.txt"), do_lower_case=True
    )
    dev = examples(tokenizer, "dev-v2.0.json", 192)
    correct = []
    neg = []
    pos = []
    forced = []
    attempted = []
    for i in range(0, len(dev), 64):
        part = dev[i : i + 64]
        x, _ = batch(part)
        logits = get_scores(reader.model, x)
        st, end = logits[:, :, 1:].unbind(1)
        # For every start token consider 30 end offsets, including the start.
        joint = st[:, :, None] + torch.nn.functional.pad(
            end, (0, 29), value=-1e4
        ).unfold(1, 30, 1)
        best, idx = joint.flatten(1).max(1)
        margin = best - logits[:, :, 0].sum(1)
        for j, (_, cut, _, _, (text, offsets, gold)) in enumerate(part):
            a = int(idx[j] // 30) + 1 - cut
            b = a + int(idx[j] % 30)
            guess = (
                text[offsets[a][0] : offsets[b][1]]
                if 0 <= a <= b < len(offsets)
                else ""
            )
            if gold:
                forced.append(score(guess, gold))
            if margin[j] <= 0:
                guess = ""
            result = score(guess, gold)
            if guess:
                attempted.append(result)
            correct.append(result)
            (pos if gold else neg).append(result)
    result = dict(
        n=len(dev),
        answerable=len(pos),
        unanswerable=len(neg),
        predicted_nonempty=len(attempted),
        em_f1=np.mean(correct, 0).tolist(),
        answerable_em_f1=np.mean(pos, 0).tolist(),
        forced_answerable_em_f1=np.mean(forced, 0).tolist(),
        abstain_on_unanswerable=float(np.mean(neg, 0)[0]),
        correct_refusals=sum(int(x[0]) for x in neg),
        answered_correctly=sum(int(x[0]) for x in attempted),
    )
    print(result)
    (ROOT / "quantized_qa.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
