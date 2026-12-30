"""Parallel rollout: many cores run games, one process runs the network.

Rollout time is CPU time. Stepping the engine, building masks and encoding
observations is Python and NumPy on one core while the GPU waits, so the league
trainer used one core of sixteen. This module puts exactly that work on worker
processes and leaves the network where it was: in the trainer, one batched
forward pass per step.

    worker processes (no network)          trainer process (no games)
    -----------------------------          --------------------------
    encode state, type + source masks  ->  trunk, sample type, sample source
    target + sub-type masks           <-   (type, source)
                                       ->  sample target, sample sub-type
    step the engine, encode next state <-  (target, sub-type)

Two round trips per step rather than four, because `ActionMasks.types()` already
computes every source mask on its way to the type mask; shipping them all up
front costs a few kilobytes and saves the trainer a question.

**Bulk data never crosses a pipe.** Observations and masks live in one shared
memory block laid out as `[step, game, ...]`, which is also the rollout buffer:
a worker writes an observation once, the network reads it, and the PPO update
reads the same bytes at the end. Pipes carry only short commands and the results
of finished games.

**Sampling is central, so the worker count cannot change the result.** All random
draws happen in the trainer, in game order. Mirror self-play is bit-identical to
`rollout.collect` from the same seed (`tests/test_parallel.py` asserts it), and
that is the property to preserve when editing either one. Games against frozen
opponents follow the same distribution but not the same draws, because here the
learner and every opponent are sampled in lockstep, head by head, rather than
one after another.

What this replaced: a pool in which every worker held its own copy of the policy.
That was fast for toy networks and slower than a single process for real ones
(660 against 2,660 steps/s at 160x12), since N processes either ran convolutions
on one core each or contended for one GPU.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import shutil
import signal
import traceback
from collections import defaultdict
from multiprocessing import shared_memory

import numpy as np
import torch

from polyengine import masks as M
from polyengine import obs as O
from polyengine.agents.heuristic import evaluate
from polyengine.core import constants as C
from polyengine.core.rules import load_ruleset
from polynet.policy import (HeadSampler, decode_action, write_choice_masks,
                            write_tile_mask)
from polytrain.rollout import (DEFAULT_MAP_TYPES, _advantages, _book, _chains,
                               _credit, _hit_limit, _make_game, _open_chains,
                               _replacement_seed, episode_outcome)

# Who decides for a game this step.
IDLE, LEARNER, NET_OPPONENT, SCRIPTED = 0, 1, 2, 3

SRC_TYPES, TGT_TYPES, SUB_TYPES = (
    np.array(sorted(s), dtype=np.int64)
    for s in (M.NEEDS_SOURCE, M.NEEDS_TARGET, M.NEEDS_SUBTYPE))


def default_workers() -> int:
    """One per core, less one for the trainer that feeds them."""
    return max(1, (os.cpu_count() or 2) - 1)


class WorkerError(RuntimeError):
    """A rollout worker raised or died. The collector is closed by then."""


# --- shared memory ---------------------------------------------------------------
def _layout(rules, steps: int, games: int, pad: int) -> dict[str, tuple]:
    planes, gdim = O.n_planes(rules), O.global_dim(rules)
    tiles, subs, types = pad * pad, M.subtype_dim(rules), C.N_ACTION_TYPES
    boot = 2 * games          # a duel has at most two open chains per game
    f, b, i = np.float32, np.bool_, np.int64
    return {
        # The rollout itself. One row per game per step, whoever is to move;
        # the learner's rows are picked out at the end.
        "spatial": ((steps, games, planes, pad, pad), f),
        "global": ((steps, games, gdim), f),
        "valid": ((steps, games, 1, pad, pad), f),
        "type_mask": ((steps, games, types), b),
        "src_mask": ((steps, games, tiles), b),
        "tgt_mask": ((steps, games, tiles), b),
        "sub_mask": ((steps, games, subs), b),
        # The current decision only, overwritten every step.
        "sources": ((games, types, tiles), b),
        "role": ((games,), i),
        "player": ((games,), i),
        "phi": ((games,), np.float64),
        "atype": ((games,), i),
        "src": ((games,), i),
        "tgt": ((games,), i),
        "sub": ((games,), i),
        # States to bootstrap from at the segment boundary.
        "boot_spatial": ((boot, planes, pad, pad), f),
        "boot_global": ((boot, gdim), f),
        "boot_valid": ((boot, 1, pad, pad), f),
    }


class _Block:
    """One shared memory segment holding every array in a layout."""

    def __init__(self, layout: dict, name: str | None = None):
        offsets, total = {}, 0
        for key, (shape, dtype) in layout.items():
            offsets[key] = total
            nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
            total += -(-nbytes // 64) * 64            # keep arrays aligned
        self.owner = name is None
        if self.owner:
            _check_shm_space(total)
        self.shm = (shared_memory.SharedMemory(create=True, size=total)
                    if self.owner else shared_memory.SharedMemory(name=name))
        self.arrays = {
            key: np.ndarray(shape, dtype, buffer=self.shm.buf, offset=offsets[key])
            for key, (shape, dtype) in layout.items()}

    def release(self) -> None:
        # Every view has to die before the segment can close, which is why
        # `ParallelRollout` holds the block and never an array out of it.
        self.arrays.clear()
        try:
            self.shm.close()
        except BufferError:
            pass        # unwinding from an error whose traceback still holds a view
        if self.owner:
            self.shm.unlink()


def _check_shm_space(need: int) -> None:
    """Linux only: an over-full /dev/shm kills the writer with SIGBUS, silently."""
    if not os.path.isdir("/dev/shm"):
        return
    free = shutil.disk_usage("/dev/shm").free
    if need > free:
        raise MemoryError(
            f"rollout needs {need / 1e9:.1f} GB of shared memory but /dev/shm has "
            f"{free / 1e9:.1f} GB free. Lower --games or --rollout, or in Docker "
            f"raise --shm-size.")


# --- worker side -------------------------------------------------------------------
class _Worker:
    """Owns a contiguous shard of the games. Never touches a network."""

    def __init__(self, ruleset_name: str, shard: range):
        self.rules = load_ruleset(ruleset_name)
        self.shard = shard
        self.sets: dict[str, list] = {}       # persistent games, by set name
        self.bots: dict[tuple, object] = {}   # scripted agents, one per game
        self.block: _Block | None = None
        self.shm_name = None

    # Commands. Each is one pipe message and gets exactly one reply.
    def begin(self, job: dict) -> None:
        self.job = job
        if job["shm"] != self.shm_name:
            if self.block is not None:
                self.block.release()
            self.block = _Block(_layout(self.rules, *job["shape"]), job["shm"])
            self.shm_name = job["shm"]
        self.pad = job["shape"][2]
        specs = job["specs"]
        if job["fresh"]:
            self.sets[job["games"]] = [
                _make_game(job["size"], job["seed"] + gi, job["map_types"],
                           specs[gi] if specs else None) for gi in self.shard]
        self.games = self.sets[job["games"]]
        self.masks: list = [None] * len(self.games)
        for k in range(len(self.games)):
            self._observe(k, 0)

    def choices(self, t: int) -> None:
        """Target and sub-type masks for the sampled types and sources."""
        a = self.block.arrays
        for k, gi in enumerate(self.shard):
            if a["role"][gi] not in (LEARNER, NET_OPPONENT):
                continue
            a["tgt_mask"][t, gi] = False
            a["sub_mask"][t, gi] = False
            write_choice_masks(self.masks[k], int(a["atype"][gi]), int(a["src"][gi]),
                               self.games[k].state.size, self.pad,
                               a["tgt_mask"][t, gi], a["sub_mask"][t, gi])

    def step(self, t: int) -> list:
        """Play the chosen actions; returns `(game, outcome)` for finished games."""
        a, job, finished = self.block.arrays, self.job, []
        for k, gi in enumerate(self.shard):
            role, game = a["role"][gi], self.games[k]
            if role == IDLE:
                continue
            if role == SCRIPTED:
                action = self._bot(gi, game.current_player).act(game)
            else:
                action = decode_action(int(a["atype"][gi]), int(a["src"][gi]),
                                       int(a["tgt"][gi]), int(a["sub"][gi]),
                                       game.state.size, self.pad)
            game.step(action)
            if _hit_limit(game, job["max_turns"]):
                finished.append((gi, episode_outcome(game, self._seat(gi, game))))
            else:
                self._observe(k, t + 1)
        return finished

    def replace(self, arg: tuple) -> None:
        """Deal new games in place of finished ones."""
        t, seeds = arg
        job = self.job
        for gi, seed in seeds:
            k = gi - self.shard.start
            self.games[k] = _make_game(job["size"], seed, job["map_types"],
                                       job["specs"][gi] if job["specs"] else None)
            self._observe(k, t + 1)

    def bootstrap(self, wanted: list) -> None:
        """Encode `(slot, game, player)` states for the value head."""
        a = self.block.arrays
        for slot, gi, player in wanted:
            self._encode(self.games[gi - self.shard.start].state, player,
                         a["boot_spatial"][slot], a["boot_global"][slot],
                         a["boot_valid"][slot])

    # Helpers.
    def _seat(self, gi: int, game) -> int | None:
        """The learner's seat, or None in self-play where it holds them all."""
        return gi % game.state.n_players if self.job["versus"] else None

    def _opponent(self, gi: int, player: int) -> str:
        seats = self.job["seat_members"]
        return (seats[gi] if seats else {}).get(player, self.job["primary"])

    def _bot(self, gi: int, player: int):
        name = self._opponent(gi, player)
        key = (self.job["games"], name, gi)
        if key not in self.bots:
            # Seeded by game, not by worker, so that the worker count cannot
            # change how a scripted opponent plays.
            self.bots[key] = self.job["scripted"][name](gi)
        return self.bots[key]

    def _observe(self, k: int, t: int) -> None:
        """Publish game `k`'s next decision as row `t` of the rollout."""
        a, game, gi = self.block.arrays, self.games[k], self.shard[k]
        if t >= self.job["steps"]:
            return                         # the segment is over; nobody will read it
        if game.is_terminal():             # a freshly dealt game can be dead already
            a["role"][gi] = IDLE
            return
        state, player = game.state, game.current_player
        a["player"][gi] = player
        seat = self._seat(gi, game)
        if seat is None or player == seat:
            a["role"][gi] = LEARNER
            if self.job["shaping"]:
                a["phi"][gi] = evaluate(game, player) / C.SHAPING_SCALE
        elif self._opponent(gi, player) in self.job["scripted"]:
            a["role"][gi] = SCRIPTED
            return
        else:
            a["role"][gi] = NET_OPPONENT

        self._encode(state, player, a["spatial"][t, gi], a["global"][t, gi],
                     a["valid"][t, gi])
        am = self.masks[k] = M.ActionMasks(state, player, self.rules)
        types = a["type_mask"][t, gi] = am.types()
        for at in SRC_TYPES[types[SRC_TYPES]]:
            row = a["sources"][gi, at]
            row[:] = False
            write_tile_mask(row, am.sources(int(at)), state.size, self.pad)

    def _encode(self, state, player, spatial, glob, valid) -> None:
        spatial[:] = O.encode_spatial(state, player, self.rules, pad_to=self.pad)
        glob[:] = O.encode_global(state, player, self.rules)
        valid[:] = 0.0
        valid[0, :state.size, :state.size] = 1.0


def _worker_main(conn, ruleset_name: str, shard: range) -> None:
    # Ctrl-C reaches the whole process group; the trainer decides what it means.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    torch.set_num_threads(1)
    worker = _Worker(ruleset_name, shard)
    try:
        while True:
            command, arg = conn.recv()
            try:
                conn.send((True, getattr(worker, command)(arg)))
            except Exception:
                conn.send((False, traceback.format_exc()))
    except (EOFError, OSError):
        pass                               # the trainer closed the pipe, or died
    finally:
        if worker.block is not None:
            worker.block.release()


# --- trainer side --------------------------------------------------------------------
class ParallelRollout:
    """The learner's transitions, with the interface of `rollout.Rollout`.

    Observations and masks are still in the collector's shared memory, so this is
    only valid until the next `collect` or `close`. `stack` copies them out.
    """

    def __init__(self, block: _Block, steps: int, games: int):
        self._block = block
        self._own = {
            "atype": np.zeros((steps, games), np.int64),
            "src_idx": np.zeros((steps, games), np.int64),
            "tgt_idx": np.zeros((steps, games), np.int64),
            "sub_idx": np.zeros((steps, games), np.int64),
            "old_logp": np.zeros((steps, games), np.float32),
            "old_value": np.zeros((steps, games), np.float32),
        }
        self._rows: list[np.ndarray] = []      # flat (step, game) index, per step
        self.traj: list = []
        self.reward: list = []
        self.terminal: list = []

    def __len__(self) -> int:
        return len(self.traj)

    @property
    def value(self) -> np.ndarray:
        return self._pick(self._own["old_value"])

    def _pick(self, arr: np.ndarray) -> np.ndarray:
        flat = arr.reshape(-1, *arr.shape[2:])
        n = len(self)
        rows = np.concatenate(self._rows) if self._rows else np.zeros(0, np.int64)
        # Self-play keeps every row in order, so the buffer already is the batch.
        return flat[:n] if n and rows[-1] == n - 1 else flat[rows]

    def to_numpy(self) -> dict:
        """The PPO batch. Arrays may be views of shared memory; see the class."""
        out = {k: self._pick(self._block.arrays[k])
               for k in ("spatial", "global", "valid", "type_mask", "src_mask",
                         "tgt_mask", "sub_mask")}
        out.update({k: self._pick(v) for k, v in self._own.items()})
        for k, types in (("source", SRC_TYPES), ("target", TGT_TYPES),
                         ("subtype", SUB_TYPES)):
            out[f"applies_{k}"] = np.isin(out["atype"], types)
        return out

    def stack(self, device) -> dict:
        return {k: torch.from_numpy(v).to(device, copy=True)
                for k, v in self.to_numpy().items()}


class ParallelCollector:
    """A persistent set of rollout workers. Use as a context manager or `close()`."""

    def __init__(self, n_games: int, workers: int = 0,
                 ruleset_name: str = "current"):
        """`workers=0` picks one per core, less one. Games are dealt to workers in
        contiguous runs, because map types rotate with the game index and a
        strided deal could hand one worker nothing but archipelagos."""
        self.n_games = n_games
        self.rules = load_ruleset(ruleset_name)
        self.workers = min(workers or default_workers(), n_games)
        self._block: _Block | None = None
        self._shape = None
        self._known: set[str] = set()          # game sets the workers hold
        self._procs, self._conns = [], []
        ctx = mp.get_context("spawn")          # CUDA does not survive a fork
        cuts = [n_games * w // self.workers for w in range(self.workers + 1)]
        self.shards = [range(a, b) for a, b in zip(cuts, cuts[1:])]
        self._owner = np.repeat(np.arange(self.workers),
                                [len(s) for s in self.shards])
        try:
            for shard in self.shards:
                ours, theirs = ctx.Pipe()
                proc = ctx.Process(target=_worker_main, daemon=True,
                                   args=(theirs, ruleset_name, shard))
                proc.start()
                # Drop our copy of the worker's end, so that a dead worker reads
                # as end-of-file instead of a hang.
                theirs.close()
                self._procs.append(proc)
                self._conns.append(ours)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def forget_games(self) -> None:
        """Deal fresh games next time, e.g. because the board size changed."""
        self._known.clear()

    def close(self) -> None:
        for conn in self._conns:
            conn.close()                       # workers exit on end-of-file
        for proc in self._procs:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()
                proc.join()
        self._procs, self._conns = [], []
        if self._block is not None:
            self._block.release()
            self._block = None

    # --- messaging -----------------------------------------------------------------
    def _send(self, command: str, arg=None, only: dict | None = None) -> list[int]:
        """Send `arg` to every worker, or `only[w]` to just the workers it names."""
        if not self._conns:
            raise WorkerError("the collector is closed")
        jobs = only if only is not None else dict.fromkeys(range(self.workers), arg)
        for w, arg in jobs.items():
            try:
                self._conns[w].send((command, arg))
            except OSError:
                self._fail(w)
        return list(jobs)

    def _wait(self, sent: list[int]) -> list:
        replies = []
        for w in sent:
            try:
                ok, value = self._conns[w].recv()
            except (EOFError, OSError):
                self._fail(w)
            if not ok:
                self._fail(w, value)
            replies.append(value)
        return replies

    def _fail(self, w: int, trace: str | None = None):
        proc = self._procs[w]
        if trace is None:
            proc.join(timeout=5)
            trace = f"the process died with exit code {proc.exitcode}"
        self.close()
        raise WorkerError(f"rollout worker {w} failed: {trace}")

    def _call(self, command: str, arg=None, only: dict | None = None) -> list:
        return self._wait(self._send(command, arg, only))

    # --- collection ----------------------------------------------------------------
    def collect(self, policy, rollout_steps: int, size: int = 9, seed: int = 0,
                gamma: float = 0.999, lam: float = 0.95, shaping: float = 0.0,
                max_turns: int | None = 100, games: str = "self",
                opponents: dict | None = None, seat_members: list | None = None,
                primary: str | None = None, map_types=DEFAULT_MAP_TYPES,
                specs=None, novelty=None) -> tuple[ParallelRollout, dict]:
        """`rollout.collect`, spread over the workers.

        `games` names a persistent set of games; each set carries on where its
        last segment stopped. The trainer keeps one for self-play and another for
        league play, exactly as it kept two lists.

        `opponents` maps a name to who plays under it: an `ARPolicy`, batched
        here, or a picklable `factory(seed) -> agent`, run inside the workers.
        `seat_members[game]` maps seats to those names and `primary` fills any
        seat it leaves out. With no opponents this is mirror self-play.
        """
        G, T = self.n_games, rollout_steps
        opponents = opponents or {}
        nets = {n: o for n, o in opponents.items() if hasattr(o, "net")}
        pad = max([s.size for s in specs[:G]] if specs else [size])
        self._reserve(T, G, pad)
        self._call("begin", {
            "shm": self._block.shm.name, "shape": self._shape, "steps": T,
            "games": games, "fresh": games not in self._known, "size": size,
            "seed": seed, "map_types": map_types, "specs": specs,
            "max_turns": max_turns, "shaping": bool(shaping),
            "versus": bool(opponents), "seat_members": seat_members,
            "primary": primary,
            "scripted": {n: o for n, o in opponents.items() if n not in nets},
        })
        self._known.add(games)

        a = self._block.arrays
        roll = ParallelRollout(self._block, T, G)
        last_idx: dict[tuple[int, int], int] = {}
        prev_material: dict[tuple[int, int], float] = {}
        stats = {"episodes": 0, "wins": defaultdict(int), "lengths": [],
                 "type_counts": defaultdict(int)}
        steps_played = [0] * G

        for t in range(T):
            role, player = a["role"].copy(), a["player"].copy()
            phi = a["phi"].copy()
            live = np.flatnonzero(role != IDLE)
            if not live.size:
                break
            mine = np.flatnonzero(role == LEARNER)
            groups = [(policy, mine)] if mine.size else []
            theirs = defaultdict(list)
            for gi in np.flatnonzero(role == NET_OPPONENT):
                seats = seat_members[gi] if seat_members else {}
                theirs[seats.get(int(player[gi]), primary)].append(gi)
            groups += [(nets[n], np.array(gis)) for n, gis in theirs.items()]
            info = self._decide(t, groups)

            # Workers play the actions while the trainer does its book-keeping.
            sent = self._send("step", t)
            if mine.size:
                for key, src in (("atype", "atype"), ("src_idx", "src_idx"),
                                 ("tgt_idx", "tgt_idx"), ("sub_idx", "sub_idx"),
                                 ("old_logp", "logp"), ("old_value", "value")):
                    roll._own[key][t, mine] = info[src].cpu().numpy()
                roll._rows.append(t * G + mine)
                for gi in mine.tolist():
                    _book(roll, stats, last_idx, prev_material,
                          (gi, int(player[gi])), int(roll._own["atype"][t, gi]),
                          novelty, shaping, gamma, float(phi[gi]))
            for gi in live:
                steps_played[gi] += 1

            replacements = defaultdict(list)
            for finished in self._wait(sent):          # shards are in game order
                for gi, outcome in finished:
                    _credit(outcome, gi, roll, last_idx, stats, steps_played[gi],
                            seat_members[gi] if seat_members else None)
                    replacements[int(self._owner[gi])].append(
                        (gi, _replacement_seed(seed, gi, stats["episodes"])))
                    steps_played[gi] = 0
                    for p in range(outcome["n_players"]):
                        last_idx.pop((gi, p), None)
                        prev_material.pop((gi, p), None)
            if replacements:
                self._call("replace", only={
                    w: (t, seeds) for w, seeds in replacements.items()})

        chains = _chains(roll)
        boot = self._bootstrap(policy, _open_chains(roll, chains))
        adv, ret = _advantages(roll, chains, boot, gamma, lam)
        return roll, {**stats, "adv": adv, "ret": ret}

    def _reserve(self, steps: int, games: int, pad: int) -> None:
        """Make sure the shared block is the right shape, reallocating if not."""
        shape = (steps, games, pad)
        if self._block is not None and shape == self._shape:
            return
        if self._block is not None:
            self._block.release()
            self._block = None
        self._block = _Block(_layout(self.rules, *shape))
        self._shape = shape

    def _decide(self, t: int, groups: list) -> dict | None:
        """Sample one action per game; returns the first group's `info`.

        Every policy advances one head at a time together, so a step costs one
        exchange of masks however many distinct opponents are on the boards.
        """
        a, turns = self._block.arrays, []
        for policy, gis in groups:
            rows = _rows(gis, self.n_games)
            batch = {k: torch.from_numpy(a[k][t][rows]).to(policy.device)
                     for k in ("spatial", "global", "valid", "type_mask")}
            turn = HeadSampler(policy, batch)
            src_mask = a["sources"][gis, turn.atype]
            src_mask[~np.isin(turn.atype, SRC_TYPES)] = False
            a["src_mask"][t, gis] = src_mask
            turn.choose_source(src_mask)
            a["atype"][gis], a["src"][gis] = turn.atype, turn.src
            turns.append((turn, gis, rows))
        if not turns:
            return None                    # every seat to move is scripted
        self._call("choices", t)
        infos = []
        for turn, gis, rows in turns:
            infos.append(turn.finish(a["tgt_mask"][t][rows], a["sub_mask"][t][rows]))
            a["tgt"][gis], a["sub"][gis] = turn.tgt, turn.sub
        return infos[0]

    def _bootstrap(self, policy, keys: list) -> dict:
        """V(s) of the state each cut-off chain continues from."""
        a, boot = self._block.arrays, {}
        room = len(a["boot_spatial"])
        for start in range(0, len(keys), room):
            chunk = keys[start:start + room]
            wanted = defaultdict(list)
            for slot, (gi, p) in enumerate(chunk):
                wanted[int(self._owner[gi])].append((slot, gi, p))
            self._call("bootstrap", only=wanted)
            values = policy.batch_value({
                k: torch.from_numpy(a[f"boot_{k}"][:len(chunk)]).to(policy.device)
                for k in ("spatial", "global", "valid")})
            boot.update(zip(chunk, map(float, values)))
        return boot


def _rows(gis: np.ndarray, n: int):
    """An index for `gis`: a slice, and so no copy, when it is every game."""
    return slice(None) if len(gis) == n else gis
