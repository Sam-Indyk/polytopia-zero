"""Parallel rollout: workers run the games, the trainer runs the network.

The claim worth testing is that going parallel changes *nothing* but the time it
takes. Self-play is therefore compared bit for bit against `rollout.collect`,
which is a much stronger check than looking at shapes: a mask read one step late,
two games swapped, or a reward credited to the wrong seat all show up in it.

These spawn real processes, because the failure modes that matter (a stale
buffer, a worker that dies and leaves the trainer waiting forever) do not exist
without them.
"""
from __future__ import annotations

from functools import partial

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from polyengine import masks as M
from polyengine import obs as O
from polyengine.agents.scripted import ScriptedBot
from polyengine.core import constants as C
from polyengine.core.rules import load_ruleset
from polynet import ARPolicy, NetConfig, PolyNet
from polytrain import curriculum
from polytrain.parallel import ParallelCollector, WorkerError
from polytrain.rollout import TypeNovelty, collect

R = load_ruleset()
G = 6
BOT = partial(ScriptedBot, never_peace=True)

pytestmark = pytest.mark.slow


def make_policy(seed: int = 0) -> ARPolicy:
    torch.manual_seed(seed)
    net = PolyNet(NetConfig.small(
        n_planes=O.n_planes(R), global_dim=O.global_dim(R),
        n_action_types=C.N_ACTION_TYPES, subtype_dim=M.subtype_dim(R),
        n_techs=R.n_techs, channels=16, blocks=1, head_hidden=32))
    return ARPolicy(net.eval(), R, device="cpu")


@pytest.fixture(scope="module")
def collector():
    with ParallelCollector(G, workers=2) as col:
        yield col


@pytest.fixture(autouse=True)
def fresh_games(request):
    if "collector" in request.fixturenames:
        request.getfixturevalue("collector").forget_games()


def assert_same_batch(a: dict, b: dict):
    assert set(a) == set(b)
    for k in a:
        assert a[k].dtype == b[k].dtype, k
        assert torch.equal(a[k], b[k]), k


def specs_for(kind: str):
    if kind == "mixed":        # seat counts, map types, tribes and *sizes* differ
        cur = curriculum.parse("6:2,9:2/3")
        return [cur.spec(it, i, 3) for i, it in enumerate([1, 9999] * (G // 2))]
    return None


# --- the main claim ------------------------------------------------------------------
@pytest.mark.parametrize("specs", ["plain", "mixed"])
def test_self_play_is_bit_identical_to_the_single_process_loop(collector, specs):
    """Two segments, so carried-over games and mid-rollout replacements both count."""
    policy, sp = make_policy(), specs_for(specs)
    kw = dict(size=6, max_turns=4, shaping=0.05, specs=sp)

    def run(step):
        torch.manual_seed(7)
        nov, out, episodes = TypeNovelty(), [], 0
        for seg in range(2):
            roll, stats = step(seg, nov)
            episodes += stats["episodes"]
            out.append((roll.stack("cpu"), stats, list(roll.traj)))
        assert episodes > 0, "no game ended; the replacement path went untested"
        return out, nov.counts

    games = [None]

    def single(seg, nov):
        roll, stats, games[0] = collect(policy, G, 60, seed=seg * 1000,
                                        games=games[0], novelty=nov, **kw)
        return roll, stats

    want, want_counts = run(single)
    got, got_counts = run(lambda seg, nov: collector.collect(
        policy, 60, seed=seg * 1000, novelty=nov, **kw))

    for (wb, ws, wt), (gb, gs, gt) in zip(want, got):
        assert wt == gt
        assert_same_batch(wb, gb)
        assert set(ws) == set(gs)
        for k in ws:
            if k in ("adv", "ret"):
                # The bootstrap values may be batched differently.
                np.testing.assert_allclose(gs[k], ws[k], rtol=0, atol=1e-5)
            else:
                assert ws[k] == gs[k], k
    np.testing.assert_array_equal(want_counts, got_counts)


# --- league play -----------------------------------------------------------------------
def league_segment(col, policy, opponents, members, seed=5):
    torch.manual_seed(seed)
    roll, stats = col.collect(policy, 80, size=6, seed=seed, max_turns=4,
                              games="league", opponents=opponents,
                              seat_members=members, primary="old")
    return roll, stats


def test_league_games_do_not_depend_on_the_worker_count(collector):
    """Frozen nets and scripted bots together, dealt over 2 workers and over 3."""
    policy = make_policy(0)
    opponents = {"old": make_policy(1), "older": make_policy(2), "bot": BOT}
    members = [{q: ("old", "older", "bot")[(gi + q) % 3] for q in range(2)}
               for gi in range(G)]
    a, sa = league_segment(collector, policy, opponents, members)
    a = a.stack("cpu")
    with ParallelCollector(G, workers=3) as other:
        b, sb = league_segment(other, policy, opponents, members)
        assert_same_batch(a, b.stack("cpu"))
    np.testing.assert_array_equal(sa["adv"], sb["adv"])
    assert sa["member_results"] == sb["member_results"]
    assert set(sa["member_results"]) == {"old", "older", "bot"}


def test_only_the_learners_own_decisions_are_stored(collector):
    policy = make_policy(0)
    roll, stats = league_segment(collector, policy, {"old": make_policy(1)}, None)
    assert 0 < len(roll) < 80 * G
    assert all(p == gi % 2 for gi, p in roll.traj)
    assert len(stats["learner_result"]) == stats["episodes"] > 0
    assert "member_results" not in stats


def test_stored_choices_are_what_the_learner_would_score(collector):
    """Re-scoring the batch must reproduce the log-probs it was sampled with.

    PPO's ratio starts from this equality. It breaks if a stored mask or
    observation belongs to a different decision than the stored action.
    """
    policy = make_policy(0)
    opponents = {"old": make_policy(1), "bot": BOT}
    members = [{0: "bot", 1: "old"}, {0: "old", 1: "bot"}] * (G // 2)
    roll, _ = league_segment(collector, policy, opponents, members)
    batch = roll.stack("cpu")
    with torch.no_grad():
        out = policy.evaluate(batch)
    torch.testing.assert_close(out["logp"], batch["old_logp"], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out["value"], batch["old_value"], atol=1e-4, rtol=1e-4)


def test_a_board_size_change_reallocates(collector):
    policy = make_policy()
    small, _ = collector.collect(policy, 6, size=6)
    kept = small.stack("cpu")["spatial"].clone()
    collector.forget_games()
    big, _ = collector.collect(policy, 6, size=8)
    assert kept.shape[-1] == 6 and big.stack("cpu")["spatial"].shape[-1] == 8


# --- failure ------------------------------------------------------------------------------
def broken_bot(seed):
    raise ValueError("this bot is broken")


def test_an_error_in_a_worker_reaches_the_trainer():
    with ParallelCollector(2, workers=2) as col:
        with pytest.raises(WorkerError, match="this bot is broken"):
            col.collect(make_policy(), 40, size=6, opponents={"b": broken_bot},
                        primary="b")
        with pytest.raises(WorkerError, match="closed"):
            col.collect(make_policy(), 4, size=6)


def test_a_dead_worker_is_an_error_not_a_hang():
    """The overnight supervisor restarts a trainer that exits. It cannot help one
    that waits forever."""
    with ParallelCollector(2, workers=2) as col:
        col.collect(make_policy(), 4, size=6)
        name = col._block.shm.name
        col._procs[1].kill()
        with pytest.raises(WorkerError, match="worker 1 failed: the process died"):
            for _ in range(3):
                col.collect(make_policy(), 4, size=6)
        assert not col._procs
    from multiprocessing import shared_memory
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=name)
