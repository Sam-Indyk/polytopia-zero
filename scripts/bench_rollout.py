"""Benchmark PPO rollout throughput: one process against parallel workers.

    python scripts/bench_rollout.py                             # run 7's shape
    python scripts/bench_rollout.py --channels 256 --blocks 16 --games 256

Both loops play the *same games* from the same seed (parallel self-play is
bit-identical to single-process), so the ratio is a like-for-like speedup. The
time includes `stack`, the copy of the batch onto the training device, because
the trainer pays for it every iteration.

Games are played forward for `--warm` steps before the clock starts. Opening
positions have one unit and one city, and are much cheaper than the middle of a
game, so timing from turn 0 flatters every number here.
"""
from __future__ import annotations

import argparse
import time

import torch

from polyengine.core.rules import load_ruleset
from polytrain.parallel import ParallelCollector, default_workers
from polytrain.rollout import collect
from polytrain.train import build_policy


def timed(segment, device, warm: int, steps: int) -> float:
    """Micro-steps per second over one segment, after `warm` untimed steps."""
    torch.manual_seed(0)
    segment(warm)
    t0 = time.perf_counter()
    roll = segment(steps)
    roll.stack(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return len(roll) / (time.perf_counter() - t0)


def bench_single(policy, games, warm, steps, size) -> float:
    held = [None]

    def segment(n):
        roll, _, held[0] = collect(policy, games, n, size=size, seed=0,
                                   max_turns=None, games=held[0])
        return roll
    return timed(segment, policy.device, warm, steps)


def bench_parallel(policy, games, warm, steps, size, workers) -> float:
    with ParallelCollector(games, workers) as col:
        return timed(lambda n: col.collect(policy, n, size=size, seed=0,
                                           max_turns=None)[0],
                     policy.device, warm, steps)


def main() -> None:
    cores = default_workers()
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=11)
    ap.add_argument("--games", type=int, default=48)
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--warm", type=int, default=100)
    ap.add_argument("--channels", type=int, default=96)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--workers", type=int, nargs="+",
                    default=sorted({max(1, cores // 4), max(1, cores // 2), cores}))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    policy, cfg = build_policy(load_ruleset(), torch.device(args.device), False,
                               args.channels, args.blocks)
    policy.net.eval()
    print(f"{args.games} games on {args.size}x{args.size}, {args.steps} steps, "
          f"net {cfg.channels}x{cfg.blocks} on {args.device}, {cores + 1} cores")
    shape = (args.games, args.warm, args.steps, args.size)
    base = bench_single(policy, *shape)
    print(f"  single process : {base:7.0f} micro-steps/s")
    for w in args.workers:
        rate = bench_parallel(policy, *shape, w)
        print(f"  {w:3d} workers    : {rate:7.0f} micro-steps/s  ({rate / base:.2f}x)")


if __name__ == "__main__":
    main()
