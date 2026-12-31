"""Restartable CPU / CUDA trainer. Checkpoints are private to a run directory."""

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from network import Network

# isort: split
from train import export

from stream import Stream
from validation import check_split, validate


def atomic_save(payload, path):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def train(args):
    positive = (
        args.length,
        args.width,
        args.layers,
        args.batch,
        args.accumulate,
        args.threads,
        args.interval,
        args.patience,
    )
    if (
        min(positive) < 1
        or args.width % 32
        or args.length > 2048
        or not 0 <= args.replay <= 1
        or min(args.capacity, args.max_branches) < 0
        or args.lr <= 0
        or args.seed < 0
    ):
        raise ValueError("Invalid model, batch, or training configuration")
    if args.steps is not None and args.steps < 1:
        raise ValueError("Steps must be positive")
    if args.extend and not args.resume:
        raise ValueError("Extension requires --resume")
    if args.warm and (args.layers, args.width) != (6, 512):
        raise ValueError("Warm start requires six layers of width 512")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No visible CUDA device")
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    stream = Stream(args.data, args.length, args.seed)
    if args.validate:
        check_split(stream.manifest)
        if not 1 <= args.validate <= 10000:
            raise ValueError("Validation size out of range")
    out = args.run
    out.mkdir(parents=True, exist_ok=True)
    path = out / "resume.pt"
    if path.exists() and not args.resume:
        raise FileExistsError("Choose a fresh run directory or use --resume")
    checkpoint = (
        torch.load(path, map_location="cpu", weights_only=True) if args.resume else None
    )
    config = {
        "vocab": len(stream.codec.words),
        "d": args.width,
        "layers": args.layers,
        "context": 2048,
        "branches": 0,
    }
    plan = {
        "fingerprint": stream.fingerprint,
        "config": config,
        "seed": args.seed,
        "length": args.length,
        "batch": args.batch,
        "accumulate": args.accumulate,
        "lr": args.lr,
        "warm": args.warm,
        "total": args.steps or math.ceil(stream.size / (args.batch * args.accumulate)),
        "max_branches": args.max_branches,
        "threshold": args.threshold,
        "patience": args.patience,
        "capacity": args.capacity,
        "replay": args.replay,
    }
    if args.extend:
        if plan["total"] <= checkpoint["plan"]["total"]:
            raise ValueError("Specify a longer schedule to extend the run")
        checkpoint["plan"]["total"] = plan["total"]
    if checkpoint and checkpoint["plan"] != plan:
        raise ValueError("Resume data or training configuration differs")
    model = Network(**config)
    if args.warm and not checkpoint:
        model.warm_start(stream.codec)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.97),
        weight_decay=0.01,
        fused=device.type == "cuda",
    )

    def grow():
        optimizer.add_param_group({"params": model.grow()})

    state = {
        "step": 0,
        "cursor": 0,
        "targets": 0,
        "replays": 0,
        "slots": 0,
        "streak": 0,
        "events": [],
        "memory": [],
        "history": [],
    }
    if checkpoint:
        for _ in range(checkpoint["branches"]):
            grow()
        model.load_state_dict(checkpoint["weights"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        for group in optimizer.param_groups:
            group["fused"] = device.type == "cuda"
        state = checkpoint["state"]
        torch.set_rng_state(checkpoint["torch_rng"])
        if device.type == "cuda" and checkpoint["gpu_rng"] is not None:
            torch.cuda.set_rng_state(checkpoint["gpu_rng"])
        rng.setstate(checkpoint["python_rng"])
        del checkpoint

    def save():
        atomic_save(
            {
                "plan": plan,
                "weights": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "branches": model.config["branches"],
                "state": state,
                "torch_rng": torch.get_rng_state(),
                "python_rng": rng.getstate(),
                "gpu_rng": torch.cuda.get_rng_state()
                if device.type == "cuda"
                else None,
            },
            path,
        )
        summary = dict(
            plan=plan,
            device=str(device),
            bf16=bf16,
            parameters=sum(p.numel() for p in model.parameters()),
            model=model.config,
            **{k: v for k, v in state.items() if k != "memory"},
            memory_count=len(state["memory"]),
        )
        (out / "progress.json").write_text(json.dumps(summary, indent=2) + "\n")

    n = plan["total"]
    if args.stop_at is not None and not state["step"] < args.stop_at <= n:
        raise ValueError("Stop must follow restored step")
    start = time.monotonic()
    print("windows", stream.size, "steps", n, "resume", state["step"], flush=True)
    while state["step"] < n:
        i = state["step"]
        lr = (
            args.lr
            * min(1, (i + 1) / min(n, 20))
            * (0.2 + 0.8 * (1 + math.cos(math.pi * i / n)) / 2)
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0
        supervised = 0
        # An additional replay batch never replaces an unseen training window.
        replay = bool(state["memory"] and rng.random() < args.replay)
        for j in range(args.accumulate + int(replay)):
            if j == args.accumulate:
                memory = state["memory"]
                cur = rng.choices(
                    [a for a, b in memory], weights=[b for a, b in memory]
                )[0]
                state["replays"] += 1
            else:
                cur = state["cursor"]
                state["cursor"] += args.batch
            x, y = stream.batch(cur, args.batch, device)
            mask = y.ne(-100)
            if not mask.any():
                continue
            with torch.autocast(
                device_type=device.type, enabled=bf16, dtype=torch.bfloat16
            ):
                logits = model(x, mask)
                loss = F.cross_entropy(logits, y[mask], reduction="sum")
            loss.backward()
            num = int(mask.sum())
            supervised += num
            loss_sum += loss.item()
            state["slots"] += x.numel()
            if j < args.accumulate and args.capacity:
                item = (cur, max(0.001, loss.item() / num))
                seen = state["cursor"] // args.batch
                if len(state["memory"]) < args.capacity:
                    state["memory"].append(item)
                else:
                    pos = rng.randrange(seen)
                    if pos < args.capacity:
                        state["memory"][pos] = item
        if not supervised:
            raise ValueError("Batch has no targets. Increase --length or --batch")
        for p in model.parameters():
            if p.grad is not None:
                p.grad.div_(supervised)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        metric = loss_sum / supervised
        state["step"] += 1
        state["targets"] += supervised
        state["streak"] = state["streak"] + 1 if metric > args.threshold else 0
        if (
            state["streak"] >= args.patience
            and model.config["branches"] < args.max_branches
            and i + 1 < n
        ):
            grow()
            state["events"].append(
                {"step": i + 1, "loss": metric, "branches": model.config["branches"]}
            )
            state["streak"] = 0
        stop = args.stop_at == i + 1
        if (i + 1) % args.interval == 0 or i + 1 == n or stop:
            if not stop or (i + 1) % args.interval == 0 or i + 1 == n:
                state["history"].append(
                    {"step": i + 1, "loss": metric, "targets": state["targets"]}
                )
            if (
                args.validate
                and state["history"]
                and state["history"][-1]["step"] == i + 1
            ):
                state["history"][-1]["validation"] = validate(
                    model, stream.codec, args.validate
                )
            print(
                i + 1,
                round(metric, 4),
                state["targets"],
                model.config["branches"],
                round(time.monotonic() - start, 1),
                flush=True,
            )
            save()
            if stop:
                break
    if state["step"] == n:
        export(model, stream.codec, state["history"], out / "writer")
    return state


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("run", type=Path)
    for k, v in [
        ("length", 2048),
        ("width", 512),
        ("layers", 6),
        ("batch", 1),
        ("accumulate", 1),
        ("seed", 2501),
        ("threads", 5),
        ("interval", 100),
        ("patience", 4),
        ("max-branches", 1),
        ("capacity", 256),
    ]:
        p.add_argument("--" + k, type=int, default=v)
    p.add_argument("--lr", type=float, default=0.00025)
    p.add_argument("--threshold", type=float, default=2.0)
    p.add_argument("--replay", type=float, default=0.15)
    p.add_argument("--steps", type=int)
    p.add_argument(
        "--validate",
        type=int,
        default=0,
        help="Run held-out code loss diagnostics at checkpoints",
    )
    p.add_argument("--stop-at", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--warm", action="store_true")
    p.add_argument(
        "--extend",
        action="store_true",
        help="Allow increasing the schedule length when resuming",
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    train(args)
