"""On-policy program sampling and execution rewards. Train only on internal challenges."""

import argparse
import copy
import json
import operator
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from common import V24

# isort: split
from adapt import augmented
from examples24 import HOLD, NAMES, WORDS, records
from measure import execute, preload
from train import export, load

from corpus import digest
from engine import atomic_save
from experience import Memory
from inference import decode, open_writer
from workflows import pipelines


def challenge(rng):
    i, t = rng.choice(
        [(i, t) for i in range(6) for t in range(1, 8) if (i, t) not in HOLD]
    )
    threshold = rng.choice([-22, -8, -4, 6, 11, 29])
    op = [operator.gt, operator.lt, operator.ge, operator.le, operator.eq, operator.ne][
        i
    ]
    fn = [
        lambda x: x,
        lambda x: x**2,
        lambda x: x**3,
        abs,
        lambda x: 2 * x,
        lambda x: x + 1,
        lambda x: x - 1,
        operator.neg,
    ][t]
    action, combine = rng.choice(
        [
            ("return", list),
            ("sort", sorted),
            ("sum", sum),
            ("find the minimum of", lambda v: min(v, default=None)),
            ("find the maximum of", lambda v: max(v, default=None)),
        ]
    )
    prefix = rng.choice(
        [
            "consider all numbers",
            "given only numbers",
            "use the values",
            "for input numbers",
            "looking at numbers",
            "keep only numbers",
            "select numbers",
        ]
    )
    join = rng.choice([", please ", " then ", " and ", " and then "])
    prompt = f"{prefix} {WORDS[i]} {threshold}{join}{action} their {NAMES[t]}"
    n = threshold
    arrays = [
        [],
        [n],
        [n + 1, n + 3],
        [n - 2, n - 1],
        [n - 1, n, n + 1],
        [0, n, 2 * n, -n, 1, n],
    ]
    arrays.extend([[n] + [rng.randint(-50, 50) for _ in range(10)] for j in range(6)])
    checks = []
    for xs in arrays:
        y = combine([fn(x) for x in xs if op(x, n)])
        checks.append(f"assert solve({xs!r}) == {y!r}")
    return prompt, {"test_setup_code": "", "test_list": checks}


def replay_loss(model, rows):
    n = max(len(x) for x, a in rows)
    batch = torch.tensor(
        [x + [0] * (n - len(x)) for x, a in rows], device=model.token.weight.device
    )
    valid = (batch[:, 1:] != 0) & (
        torch.arange(n - 1, device=batch.device)[None, :]
        >= torch.tensor([a for x, a in rows], device=batch.device)[:, None]
    )
    return F.cross_entropy(model(batch[:, :-1], valid), batch[:, 1:][valid])


def policy_loss(model, paths, rewards, temperature):
    # Recompute exact log probabilities of actions in the sampled trajectories.
    # All positions after the first end token are excluded.
    weight = model.token.weight
    advantages = weight.new_tensor(rewards)
    advantages = advantages - advantages.mean()
    n = max(len(q) + len(seq) for _, q, seq in paths)
    batch = torch.tensor(
        [q + seq + [0] * (n - len(q) - len(seq)) for _, q, seq in paths],
        device=weight.device,
    )
    steps = torch.arange(1, n, device=weight.device)
    mask = torch.stack(
        [(steps >= len(q)) & (steps < len(q) + len(seq)) for _, q, seq in paths]
    )
    ce = F.cross_entropy(
        model(batch[:, :-1], mask) / temperature, batch[:, 1:][mask], reduction="none"
    )
    return (ce * advantages[mask.nonzero()[:, 0]]).sum() / len(paths)


def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    rng = random.Random(args.seed)
    large = args.writer is not None
    net, codec = open_writer(args.writer) if large else load(V24 / "adapted")
    if large and "branches" not in net.config:
        raise ValueError("Expected a long-context writer checkpoint")
    if large and args.episodes > 300000:
        raise ValueError("Exhausted reserved workflow range")
    reference = copy.deepcopy(net)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0)
    pool = [] if large else [codec.row(q, c) for q, c in records() + list(augmented())]
    args.run.mkdir(parents=True, exist_ok=True)
    statefile = args.run / "policy.pt"
    if not args.resume and (
        statefile.exists() or (args.run / "events.sqlite").exists()
    ):
        raise FileExistsError("Use a fresh directory or --resume")
    config = {
        k: v
        for k, v in vars(args).items()
        if k not in ("run", "resume", "episodes", "writer")
    }
    if large:
        config["writer"] = [
            digest(args.writer.with_suffix(ext)) for ext in (".npz", ".json")
        ]
    history = []
    if args.resume:
        state = torch.load(statefile, map_location="cpu", weights_only=True)
        if config != state["config"]:
            raise ValueError("Incompatible RL configuration")
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["opt"])
        rng.setstate(state["rng"])
        torch.set_rng_state(state["torch"])
        history = state["history"]
    if args.resume and not (args.run / "events.sqlite").is_file():
        raise FileNotFoundError("Missing experience database")
    memory = Memory(args.run / "events.sqlite")
    memory.rewind(len(history))
    if sum(memory.stats().values()) != len(history) * args.group:
        memory.close()
        raise ValueError("History and experience database disagree")
    lib = preload()
    for ep in range(len(history), args.episodes):
        if large:
            prompt, checks, teacher = pipelines(5_700_000 + ep)
            test = {"test_list": checks, "test_setup_code": ""}
            if execute(lib, teacher, test) != "pass":
                raise RuntimeError("Bad training reference")
        else:
            prompt, test = challenge(rng)
        paths = list(
            decode(
                net,
                codec,
                prompt,
                args.group,
                args.temperature,
                limit=160 if large else 52,
                copy=not large,
            )
        )
        with torch.no_grad():
            vec = F.normalize(
                reference.token(torch.tensor(paths[0][1][1:-1])).mean(0), dim=0
            ).tolist()
        replay = memory.related(vec, rng)
        cache = {}
        rewards = []
        with memory.db:
            for code, q, seq in paths:
                if code not in cache:
                    cache[code] = execute(lib, code, test)
                outcome = cache[code]
                rewards.append(float(outcome == "pass"))
                memory.record(prompt, code, ep, vec, outcome, [q + seq, len(q) - 1])
        mixed = min(rewards) != max(rewards)
        correction = large and not any(rewards)
        if mixed or correction:
            optimizer.zero_grad(set_to_none=True)
            # Only groups with a reward contrast carry a policy gradient.
            # If the long-context writer has no success, supervise a separate correction.
            loss = (
                replay_loss(net, [codec.row(prompt, teacher)])
                if correction
                else policy_loss(net, paths, rewards, args.temperature)
            )
            if not args.no_replay:
                anchors = replay if large else replay + rng.sample(pool, 8)
                if anchors:
                    loss = loss + 0.45 * replay_loss(net, anchors)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 0.5, error_if_nonfinite=True
            )
            optimizer.step()
        history.append(
            {
                "episode": ep + 1,
                "reward": sum(rewards),
                "updated": mixed,
                "recalled": len(replay)
                if (mixed or correction) and not args.no_replay
                else 0,
            }
        )
        if large:
            history[-1]["correction"] = correction
        if (ep + 1) % 25 == 0 or ep + 1 == args.episodes:
            atomic_save(
                {
                    "config": config,
                    "model": net.state_dict(),
                    "opt": optimizer.state_dict(),
                    "history": history,
                    "rng": rng.getstate(),
                    "torch": torch.get_rng_state(),
                },
                statefile,
            )
            print(
                ep + 1, memory.stats(), sum(x["updated"] for x in history), flush=True
            )
    summary = {
        "config": config,
        "episodes": len(history),
        "outcomes": memory.stats(),
        "updates": sum(x["updated"] for x in history),
        "recalls": sum(x["recalled"] for x in history),
    }
    if large:
        summary["supervised_corrections"] = sum(x["correction"] for x in history)
    memory.close()
    export(net, codec, history, args.run / "policy")
    (args.run / "learning.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--episodes", type=int, default=250)
    p.add_argument(
        "--writer",
        type=Path,
        help="Use an exported large writer instead of the compact policy",
    )
    p.add_argument("--group", type=int, default=6)
    p.add_argument("--temperature", type=float, default=1.5)
    p.add_argument("--lr", type=float, default=0.000035)
    p.add_argument("--seed", type=int, default=2539)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-replay", action="store_true")
    args = p.parse_args()
    if args.group < 2 or args.temperature <= 0 or args.episodes < 1:
        raise ValueError("Invalid sampling settings")
    run(args)
