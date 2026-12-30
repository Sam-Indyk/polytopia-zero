"""Size a training run for this machine, by running it.

    python scripts/size_run.py --config configs/run7.json --write configs/run7-here.json

Finds how many games at once play fastest, then tries bigger networks at that
number and picks the biggest that learns no slower than the games are played.
Past that point a bigger network costs samples, and docs/TRAINING_LOG.md records
what that did to earlier runs. Boards are the largest the curriculum reaches, so
the picked sizes still fit in memory at the end of the run.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from polyengine.core.rules import load_ruleset
from polytrain import curriculum
from polytrain.parallel import ParallelCollector, default_workers
from polytrain.ppo import PPOConfig, PPOLearner
from polytrain.train import build_policy

NETS = [(96, 8), (160, 12), (256, 16), (384, 20)]


def attempt(name, net, games, workers, size, a, learn) -> dict | None:
    device = torch.device(a.device)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    torch.manual_seed(0)
    try:
        policy, _ = build_policy(load_ruleset(), device, False, *net)
        with ParallelCollector(games, workers) as col:
            go = lambda n: col.collect(policy, n, size=size, seed=0, max_turns=None)
            go(a.warm)
            t = time.perf_counter()
            roll, stats = go(a.steps)
            batch = roll.stack(device)
            sync()
            r = {"net": net, "games": games, "play": len(roll) / (time.perf_counter() - t),
                 "weights": sum(p.numel() for p in policy.net.parameters())}
        if learn:
            learner = PPOLearner(policy, PPOConfig(minibatch=a.minibatch, epochs=a.epochs,
                                                   precision=a.precision))
            t = time.perf_counter()
            learner.update(batch, stats["adv"], stats["ret"])
            sync()
            r["learn"] = len(roll) / (time.perf_counter() - t)
    except torch.OutOfMemoryError:
        print(f"  {name}: does not fit on the GPU", flush=True)
        return None
    text = f"plays {r['play']:.0f} steps/s"
    if learn:
        text += f", learns {r['learn']:.0f}/s, {r['weights'] / 1e6:.1f}M weights"
    if cuda:
        text += f", {torch.cuda.max_memory_allocated() / 1e9:.1f} GB"
    print(f"  {name}: {text}", flush=True)
    return r


def choose(results: list[dict]) -> dict:
    """The biggest network that keeps up with play, or else the smallest."""
    keeps_up = [r for r in results if r["learn"] >= r["play"]]
    return (max if keeps_up else min)(keeps_up or results, key=lambda r: r["weights"])


def main() -> None:
    cuda = torch.cuda.is_available()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--write", help="save the config with the sizes it picked")
    ap.add_argument("--games", type=int, nargs="+", default=[48, 128, 256, 512, 1024])
    ap.add_argument("--nets", type=int, default=len(NETS), help="how many to try, smallest first")
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--warm", type=int, default=30)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--minibatch", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--precision", choices=("fp32", "bf16"), default="bf16" if cuda else "fp32")
    ap.add_argument("--device", default="cuda" if cuda else "cpu")
    a = ap.parse_args()
    config = json.loads(Path(a.config).read_text())
    size = config.get("size", 9)
    if config.get("curriculum"):
        size = max(max(s.sizes) for s in curriculum.parse(config["curriculum"]).stages)
    print(f"{a.workers} workers, {size}x{size} boards, network on "
          f"{torch.cuda.get_device_name() if cuda else 'the CPU'}\n"
          "Games at once, with the smallest network:")
    best = None
    for games in a.games:
        r = attempt(f"{games} games", NETS[0], games, a.workers, size, a, False)
        if r is None or (best and r["play"] < 1.05 * best["play"]):
            break
        best = r
    if best is None:
        raise SystemExit("no size fits on this machine; try fewer --games")
    print(f"Networks, with {best['games']} games:")
    results = []
    for net in NETS[:a.nets]:
        r = attempt(f"{net[0]}x{net[1]}", net, best["games"], a.workers, size, a, True)
        if r is None:
            break
        results.append(r)
        if r["learn"] < r["play"] / 4:
            break                        # bigger ones can only be slower
    if not results:
        raise SystemExit("no network fits with that many games; try fewer --games")
    pick = choose(results)
    rate = 1 / (1 / pick["play"] + 1 / pick["learn"])
    print(f"Picked: {pick['net'][0]}x{pick['net'][1]}, {pick['games']} games, about "
          f"{rate * 3600 / 1e6:.1f} million steps an hour on the largest boards")
    if a.write:
        config.update({"channels": pick["net"][0], "blocks": pick["net"][1],
                       "games": pick["games"], "workers": a.workers,
                       "minibatch": a.minibatch, "epochs": a.epochs,
                       "precision": a.precision})
        Path(a.write).write_text(json.dumps(config, indent=2) + "\n")
        print(f"wrote {a.write}")


if __name__ == "__main__":
    main()
