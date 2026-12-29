"""Batched auto-regressive policy: engine states in, actions + log-probs out.

This is the bridge between `polyengine` (NumPy states, boolean masks) and
`PolyNet` (torch tensors). It walks the four heads in order, applying each
head's mask, and carries the per-head choices forward as conditioning.

Two entry points, sharing one implementation so training and acting can never
disagree about the factorisation:

* `act(states)` — sample actions for a batch of live games (rollout).
* `evaluate(batch, actions)` — recompute log-probs/entropy/value for stored
  actions (the PPO update).

Heads that don't apply to the sampled action type (e.g. no source for RESEARCH)
contribute exactly zero log-prob and zero entropy, so the joint log-prob is a
proper distribution over the legal action set.
"""
from __future__ import annotations

import numpy as np
import torch

from polyengine import masks as M
from polyengine import obs as O
from polyengine.core import constants as C
from polyengine.core.actions import Action
from polynet.net import masked_log_softmax, sample_masked

HEADS = ("type", "source", "target", "subtype")


def _t(x, device, dtype=torch.float32):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=dtype, device=device)


class BatchEncoder:
    """Encodes a list of (state, player) into padded tensors + masks."""

    def __init__(self, rules, device, pad_to: int | None = None):
        self.rules = rules
        self.device = device
        self.pad_to = pad_to
        self.n_planes = O.n_planes(rules)
        self.subtype_dim = M.subtype_dim(rules)

    def encode(self, pairs: list[tuple[object, int]],
               with_masks: bool = True) -> dict:
        """`with_masks=False` skips building `ActionMasks`, which is most of the
        cost here. Only the value head needs encoding without them — it has no
        action to constrain."""
        rules = self.rules
        sizes = [s.size for s, _ in pairs]
        pad = self.pad_to or max(sizes)
        spatial = np.stack([O.encode_spatial(s, p, rules, pad_to=pad)
                            for s, p in pairs])
        glob = np.stack([O.encode_global(s, p, rules) for s, p in pairs])

        valid = np.zeros((len(pairs), 1, pad, pad), dtype=np.float32)
        type_mask = np.zeros((len(pairs), C.N_ACTION_TYPES), dtype=bool)
        all_masks = []
        for i, (state, player) in enumerate(pairs):
            valid[i, 0, :state.size, :state.size] = 1.0
            if not with_masks:
                continue
            am = M.ActionMasks(state, player, rules)
            type_mask[i] = am.types()
            all_masks.append(am)
        return {
            "spatial": _t(spatial, self.device),
            "global": _t(glob, self.device),
            "valid": _t(valid, self.device),
            "type_mask": _t(type_mask, self.device, torch.bool),
            "masks": all_masks,
            "pad": pad,
            "sizes": sizes,
        }


# --- padded <-> engine tile indices --------------------------------------------
# Module functions rather than encoder methods because two callers share them:
# `ARPolicy.act` below, and the rollout workers in `polytrain.parallel`, which
# have an engine but no network.
def write_tile_mask(out_row: np.ndarray, flat_mask: np.ndarray,
                    size: int, pad: int) -> None:
    """Write an engine tile mask (size*size) into a padded row in place."""
    if size == pad:                    # indices coincide: a straight copy
        out_row[:] = flat_mask
    else:
        out_row.reshape(pad, pad)[:size, :size] = flat_mask.reshape(size, size)


def to_engine_tile(padded_idx: int, size: int, pad: int) -> int:
    if size == pad:
        return padded_idx
    y, x = divmod(padded_idx, pad)
    return y * size + x


def write_choice_masks(am, at: int, src: int, size: int, pad: int,
                       tgt_row: np.ndarray, sub_row: np.ndarray) -> None:
    """Target and sub-type masks for one game, given its type and (padded) source.

    Both rows must arrive zeroed; a head that does not apply is left all-False.
    """
    eng_src = to_engine_tile(src, size, pad) if at in M.NEEDS_SOURCE else -1
    if at in M.NEEDS_TARGET:
        write_tile_mask(tgt_row, am.targets(at, eng_src), size, pad)
    if at in M.NEEDS_SUBTYPE:
        # BUILD/REWARD sub-types depend on which source tile was picked.
        sub_row[:] = am.subtypes(at, eng_src)


def decode_action(at: int, src: int, tgt: int, sub: int, size: int,
                  pad: int) -> Action:
    """Turn the four (padded) head choices into an engine action."""
    eng_src = to_engine_tile(src, size, pad) if at in M.NEEDS_SOURCE else -1
    dst = -1
    if at in M.NEEDS_TARGET:
        dst = to_engine_tile(tgt, size, pad)
    elif at == C.A_CAPTURE:
        dst = eng_src
    return Action(at, eng_src, dst, sub if at in M.NEEDS_SUBTYPE else -1)


class HeadSampler:
    """One batch of decisions, sampled head by head.

    The heads are auto-regressive and each one's *mask* depends on the choice
    before it, so sampling has to stop twice and ask the engine a question. This
    class is the network half of that conversation; whoever holds the engine
    answers. `ARPolicy.act` answers in-process and `polytrain.parallel` answers
    from worker processes, and because both drive this one class the two cannot
    disagree about the factorisation or the order random numbers are drawn in.

        turn = HeadSampler(policy, batch)     # trunk, then the type head
        turn.choose_source(src_mask)          # reads turn.atype
        info = turn.finish(tgt_mask, sub_mask)  # reads turn.src

    `atype`, `src`, `tgt` and `sub` are host arrays, pulled once per head:
    indexing a CUDA tensor per game forces a device sync each time, which used
    to dominate rollout cost.
    """

    @torch.no_grad()
    def __init__(self, policy: "ARPolicy", batch: dict, greedy: bool = False,
                 generator=None):
        self.p, self.batch = policy, batch
        self.greedy, self.generator = greedy, generator
        self._feat, self._ctx = policy.net.trunk(
            batch["spatial"], batch["global"], batch["valid"])
        self._atype, self._lp_type = self._sample(
            policy.net.type_logits(self._ctx), batch["type_mask"])
        self.atype = self._atype.cpu().numpy()

    def _sample(self, logits, mask):
        idx, logp, _ = sample_masked(logits, mask, self.generator, self.greedy)
        return idx, logp

    @torch.no_grad()
    def choose_source(self, src_mask: np.ndarray) -> None:
        p = self.p
        self._src_mask = _t(src_mask, p.device, torch.bool)
        src, self._lp_src = self._sample(
            p.net.source_logits(self._feat, self._atype), self._src_mask)
        self._src_applies = _t(np.isin(self.atype, p._src_types), p.device, torch.bool)
        self._src = torch.where(self._src_applies, src, torch.zeros_like(src))
        self.src = self._src.cpu().numpy()

    @torch.no_grad()
    def finish(self, tgt_mask: np.ndarray, sub_mask: np.ndarray) -> dict:
        p, net = self.p, self.p.net
        tgt_mask_t = _t(tgt_mask, p.device, torch.bool)
        tgt, lp_tgt = self._sample(
            net.target_logits(self._feat, self._atype, self._src), tgt_mask_t)
        sub_mask_t = _t(sub_mask, p.device, torch.bool)
        src_for_sub = torch.where(self._src_applies, self._src,
                                  torch.full_like(self._src, -1))
        sub, lp_sub = self._sample(
            net.subtype_logits(self._feat, self._ctx, self._atype, src_for_sub),
            sub_mask_t)
        value, _, _ = net.value_and_aux(self._ctx)
        self.tgt, self.sub = tgt.cpu().numpy(), sub.cpu().numpy()

        tgt_applies = _t(np.isin(self.atype, p._tgt_types), p.device, torch.bool)
        sub_applies = _t(np.isin(self.atype, p._sub_types), p.device, torch.bool)
        logp = (self._lp_type + self._lp_src * self._src_applies
                + lp_tgt * tgt_applies + lp_sub * sub_applies)
        return {
            "logp": logp,
            "value": value,
            "atype": self._atype,
            "src_idx": self._src,
            "tgt_idx": tgt,
            "sub_idx": sub,
            "type_mask": self.batch["type_mask"],
            "src_mask": self._src_mask,
            "tgt_mask": tgt_mask_t,
            "sub_mask": sub_mask_t,
            "spatial": self.batch["spatial"],
            "global": self.batch["global"],
            "valid": self.batch["valid"],
        }


class ARPolicy:
    """Auto-regressive policy over the four masked heads."""

    def __init__(self, net, rules, device="cpu", pad_to: int | None = None):
        self.net = net
        self.rules = rules
        self.device = torch.device(device)
        self.enc = BatchEncoder(rules, self.device, pad_to)
        # Sorted arrays for vectorised head-applicability tests.
        self._src_types = np.array(sorted(M.NEEDS_SOURCE), dtype=np.int64)
        self._tgt_types = np.array(sorted(M.NEEDS_TARGET), dtype=np.int64)
        self._sub_types = np.array(sorted(M.NEEDS_SUBTYPE), dtype=np.int64)

    # --- acting ---------------------------------------------------------------
    @torch.no_grad()
    def state_value(self, pairs: list[tuple[object, int]]) -> np.ndarray:
        """V(s) for each (state, player), without sampling an action.

        GAE needs this at a rollout boundary: the episode continues into the
        next segment, so the bootstrap has to come from the value of the state
        the player will act from next. Going through `act` would work but pays
        for four masked head samples per game to throw them all away, and the
        masks are the expensive part.
        """
        if not pairs:
            return np.zeros(0, dtype=np.float32)
        return self.batch_value(self.enc.encode(pairs, with_masks=False))

    @torch.no_grad()
    def batch_value(self, batch: dict) -> np.ndarray:
        """V(s) for an already-encoded batch."""
        _, ctx = self.net.trunk(batch["spatial"], batch["global"], batch["valid"])
        return self.net.value(ctx).detach().cpu().numpy().reshape(-1)

    @torch.no_grad()
    def act(self, pairs: list[tuple[object, int]], greedy: bool = False,
            generator=None) -> tuple[list[Action], dict]:
        batch = self.enc.encode(pairs)
        pad, sizes, masks = batch["pad"], batch["sizes"], batch["masks"]
        b = len(pairs)

        turn = HeadSampler(self, batch, greedy, generator)
        src_mask = np.zeros((b, pad * pad), dtype=bool)
        for i in range(b):
            at = int(turn.atype[i])
            if at in M.NEEDS_SOURCE:
                write_tile_mask(src_mask[i], masks[i].sources(at), sizes[i], pad)
        turn.choose_source(src_mask)

        tgt_mask = np.zeros((b, pad * pad), dtype=bool)
        sub_mask = np.zeros((b, self.enc.subtype_dim), dtype=bool)
        for i in range(b):
            write_choice_masks(masks[i], int(turn.atype[i]), int(turn.src[i]),
                               sizes[i], pad, tgt_mask[i], sub_mask[i])
        info = turn.finish(tgt_mask, sub_mask)

        actions = [decode_action(int(turn.atype[i]), int(turn.src[i]),
                                 int(turn.tgt[i]), int(turn.sub[i]), sizes[i], pad)
                   for i in range(b)]
        return actions, info

    # --- training -------------------------------------------------------------
    def evaluate(self, stored: dict) -> dict:
        """Recompute log-prob / entropy / value for stored transitions."""
        feat, ctx = self.net.trunk(stored["spatial"], stored["global"],
                                   stored["valid"])
        atype = stored["atype"]
        lp_type, ent_type, logp_type = _score(self.net.type_logits(ctx),
                                              stored["type_mask"], atype)
        lp_src, ent_src, _ = _score(self.net.source_logits(feat, atype),
                                    stored["src_mask"], stored["src_idx"])
        lp_tgt, ent_tgt, _ = _score(self.net.target_logits(feat, atype,
                                                          stored["src_idx"]),
                                    stored["tgt_mask"], stored["tgt_idx"])
        src_for_sub = torch.where(stored["applies_source"], stored["src_idx"],
                                  torch.full_like(stored["src_idx"], -1))
        lp_sub, ent_sub, _ = _score(
            self.net.subtype_logits(feat, ctx, atype, src_for_sub),
            stored["sub_mask"], stored["sub_idx"])

        a_src = stored["applies_source"].float()
        a_tgt = stored["applies_target"].float()
        a_sub = stored["applies_subtype"].float()
        logp = lp_type + lp_src * a_src + lp_tgt * a_tgt + lp_sub * a_sub
        entropy = ent_type + ent_src * a_src + ent_tgt * a_tgt + ent_sub * a_sub

        value, aux_score, aux_tech = self.net.value_and_aux(ctx)
        return {"logp": logp, "entropy": entropy, "value": value,
                "aux_score": aux_score, "aux_tech": aux_tech,
                # Per head as well as summed. One global entropy number cannot
                # distinguish "exploring movement richly" from "the action-type
                # head has collapsed onto one option", and those need opposite
                # responses. Measured on run 3 at iteration 1987: total entropy
                # 0.79 looked survivable while the *type* head was at 0.070 out
                # of a possible 2.30, putting P(research) at five in a million.
                "ent_type": ent_type,
                # The whole masked distribution over action types, not just the
                # chosen one's log-prob. A scalar entropy floor cannot tell
                # "spread evenly" from "hedging between MOVE and ATTACK while
                # RESEARCH dies", and those need opposite responses -- so the
                # per-action floor in `ppo` needs to see each option.
                "logp_type": logp_type,
                "ent_source": ent_src * a_src,
                "ent_target": ent_tgt * a_tgt,
                "ent_subtype": ent_sub * a_sub,
                "applies_source": a_src,
                "applies_target": a_tgt,
                "applies_subtype": a_sub}


def _score(logits, mask, index):
    """Log-prob and entropy of a stored choice under the current policy.

    `index` is clamped to the head's width: heads that didn't apply store -1,
    and a stored index can never legally exceed the head, but an out-of-range
    gather fails as an async CUDA assert far from its cause, so the clamp keeps
    any such bug debuggable instead of fatal.
    """
    logp = masked_log_softmax(logits, mask)
    probs = logp.exp()
    safe = index.clamp(0, logits.shape[-1] - 1)
    chosen = logp.gather(-1, safe[:, None]).squeeze(-1)
    entropy = -(probs * logp).sum(-1)
    return chosen, entropy, logp
