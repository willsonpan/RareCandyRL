"""Adaptive search bot (steps 2 and 5): works out during the game which kind of player it faces, and searches
against it.

Player types (each one an opponent model the search plays):
    greedy      Greedy                                        opp_mode=greedy
    maxdamage   MaxDamage                                     opp_mode=maxdamage
    human       step 5: the learned opponent model (model=)   opp_learned=<checkpoint>  (first replies, batched)
                step 2: the Phase 2 student (student=)        opp_model=<checkpoint>

Belief. After every opponent decision, each type's log-weight first decays by ``decay``, then adds log P_type(the
move the opponent made), averaged over ``belief_worlds`` guessed worlds; weights are softmax(log-weights) mixed with
``floor``. Heuristic types are softened (eps); the human type keeps student_eps spread.

Opponent history (v5 models). For each observed opponent decision the bot also records whether it was Greedy's and
MaxDamage's choice (majority over the belief worlds); a v5 learned model (config "flags") receives this history.

Search. The guessed worlds are split between the types in proportion to the weights (systematic sampling), and each
world's opponent plays its type. The leaf scorer follows the belief: V100k only when the Greedy weight is at least v_at;
otherwise the V2 network of ``v2_path`` (Phase 2, step 2B.4) if the spec sets one, else the HP rule (see leaf_for).

Spec (battle_bot.h2h.make_bot):  adaptive[@key=value,...]:<search spec>
    adaptive@model=PATH.pt:sharp:checkpoints/vq100k.pt                       + the step 5 human type (learned model)

Logging: with RARECANDY_BELIEF_LOG=<path> set, every belief update is appended to <path>.<pid>.

L7 decision log: with RARECANDY_DECISION_LOG=<dir> set, every decision is appended to <dir>/decisions.<pid>.rec (rowlog.py):
the full-information state from our side (state_features.encode_state: both teams, field and the rule vector), the legal
slots, the belief (type weights, agreement flags), the searched action, its value, and the game context the host gave
the bot with ``set_context`` (room, pair, swap, k: the sweep's assignment). The game's result is attached afterwards by
scripts/l7_join.py. Logging never changes a decision (it reads the battle and consumes no randomness).

L2 (own_top=K in the search options): the bot's own opponent model also proposes our K most likely moves; the options'
``own_model`` defaults to ``adaptive@model``.
"""
from __future__ import annotations

import json
import math
import os
import random
import uuid
from dataclasses import dataclass, fields, replace
from itertools import accumulate

from engine import observe
from engine.actions import Action
from engine.observe import public_move_id
from heuristics.score import score_legal_actions

from .determinize import determinize
from .hit_log import hit_from_turn
from .search import SearchConfig, config_from_spec, learned_model, search_action, student_model
from .spec_split import split_spec

SEED_MOD = 2_147_483_647
LOG_ENV = "RARECANDY_BELIEF_LOG"
DECISION_ENV = "RARECANDY_DECISION_LOG"      # L7: directory of the decision log shards
DECISION_LOG = "decisions"                   # shard name: <dir>/decisions.<pid>.rec
DECISION_VERSION = 1
PRIOR_ENV = "RARECANDY_PRIOR_LOG"           # L10: directory of the search-distillation shards
PRIOR_LOG = "prior"                          # shard name: <dir>/prior.<pid>.rec
N5_ENV = "RARECANDY_N5_LOG"                  # N5: directory of the rollout-policy shards
N5_LOG = "n5"                                # shard name: <dir>/n5.<pid>.rec
FLAG_K = 12                                  # = opp_model.FLAG_K (not imported: opp_record imports this module)


@dataclass
class AdaptiveConfig:
    student: str = ""
    model: str = ""
    model_all: int = 0
    eps: float = 0.10
    student_eps: float = 0.02
    floor: float = 0.05
    decay: float = 0.95
    v_at: float = 0.8
    belief_worlds: int = 4
    v2_path: str = ""      # Phase 2 2B.4: a V2 checkpoint scores the leaves of the beliefs below v_at ("" = the HP rule there)

    def __post_init__(self) -> None:
        if not 0.0 < self.eps < 1.0:
            raise ValueError(f"eps {self.eps}: must be in (0, 1)")
        if not 0.0 <= self.student_eps < 1.0:
            raise ValueError(f"student_eps {self.student_eps}: must be in [0, 1)")
        if not 0.0 <= self.floor <= 0.3:
            raise ValueError(f"floor {self.floor}: must be in [0, 0.3]")
        if not 0.0 < self.decay <= 1.0:
            raise ValueError(f"decay {self.decay}: must be in (0, 1]")
        if self.belief_worlds < 1:
            raise ValueError(f"belief_worlds {self.belief_worlds}: must be >= 1")
        if self.model_all not in (0, 1):
            raise ValueError(f"model_all {self.model_all}: 0 or 1")


def parse_spec(spec: str) -> tuple[AdaptiveConfig, SearchConfig]:
    """'adaptive[@key=value,...]:<search spec>' -> (AdaptiveConfig, SearchConfig)."""
    head, sep, rest = split_spec(spec)
    name, _, opts = head.partition("@")
    if name.strip() != "adaptive" or not sep or not rest:
        raise ValueError(f"{spec!r}: use adaptive[@key=value,...]:<search spec>")
    known = {f.name for f in fields(AdaptiveConfig)}
    defaults, over = AdaptiveConfig(), {}
    for part in filter(None, (x.strip() for x in opts.split(","))):
        key, eq, val = part.partition("=")
        key = key.strip()
        if not eq or key not in known:
            raise ValueError(f"{spec!r}: bad option {part!r}; options: {sorted(known)}")
        over[key] = type(getattr(defaults, key))(val.strip())
    for key in ("student", "model", "v2_path"):
        if over.get(key):
            over[key] = os.path.expanduser(over[key])
    return AdaptiveConfig(**over), config_from_spec(rest)


def match_action(battle, side: int, entry: tuple) -> Action | None:
    """The legal action of ``side`` in ``battle`` that an action_log entry ("move", turn, side, move_id) or
    ("switch", turn, side, team_index) records; None when it has no legal counterpart here."""
    req = battle.request(side)
    kind, what = entry[0], entry[3]
    if kind == "switch":
        a = Action.switch(what)
        return a if a in req.actions else None
    active = battle.sides[side].active
    if active is None:
        return None
    want = public_move_id(battle.dex, what)        # a guessed world names Hidden Power for its own guessed type
    for j, m in enumerate(active.moves):
        if m.id == what or public_move_id(battle.dex, m.id) == want == "hiddenpower":
            a = Action.move(j, m.id)
            return a if a in req.actions else None
    return None


class AdaptiveBot:
    """policy(battle, side, step) -> Action | None, one per game (it resets itself when the battle changes)."""

    def __init__(self, acfg: AdaptiveConfig, scfg: SearchConfig, seed: int):
        if scfg.own_top > 0 and not scfg.own_model:           # L2 uses the bot's own opponent model by default
            if not acfg.model:
                raise ValueError("own_top > 0 needs own_model=PATH or adaptive@model=PATH")
            scfg = replace(scfg, own_model=acfg.model)
        self.acfg, self.scfg, self.seed = acfg, scfg, int(seed)
        self.context: dict = {}                                # set_context: the host's record of this game
        self.decision_dir = os.environ.get(DECISION_ENV, "")
        self._decision_path = ""
        self.prior_dir = os.environ.get(PRIOR_ENV, "")         # L10: one row per searched decision (never read back)
        self._prior_path = ""
        self._prior_errors = 0
        self.n5_dir = os.environ.get(N5_ENV, "")               # N5: rows for the learned rollout policy (never read back)
        self._n5_path = ""
        self._n5_errors = 0
        self.types = ["greedy", "maxdamage"] + (["human"] if (acfg.model or acfg.student) else [])
        base = replace(scfg, opp_eps=0.0, opp_top=0, opp_model="", opp_learned="", opp_learned_all=False,
                       opp_flags=())
        # the modelled human's heuristic moves: Greedy, or MaxDamage for a MaxDamage search. Not the search's own base
        # mode: a greedy_lt search (A1) changes our side's choices only, not the opponent model.
        human_mode = "maxdamage" if scfg.base_mode == "maxdamage" else "greedy"
        if acfg.model:
            human = replace(base, opp_mode=human_mode, opp_learned=acfg.model, opp_learned_all=bool(acfg.model_all))
        else:
            human = replace(base, opp_mode=human_mode, opp_model=acfg.student)
        self.opp_cfgs = {"greedy": replace(base, opp_mode="greedy"), "maxdamage": replace(base, opp_mode="maxdamage"),
                         "human": human}
        self.flags_on = bool(acfg.model) and bool(learned_model(acfg.model).net.config.get("flags", False))
        self.hp_cfg = replace(scfg, vq_path="")
        self.v2_cfg = replace(scfg, vq_path=acfg.v2_path) if acfg.v2_path else self.hp_cfg
        self.v2_decisions = 0
        self.log_path = os.environ.get(LOG_ENV, "")
        if self.log_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
        self._battle_id = None
        self.reset()

    def reset(self) -> None:
        self.logw = [0.0] * len(self.types)
        self.snap, self.snap_log, self.last_turn = None, 0, -1
        self.hits: dict[int, list] = {}                  # N4 slice 2: opponent team position -> its HitRecords
        self.game = uuid.uuid4().hex[:12]
        self.updates = self.decisions = self.v_decisions = 0
        self.opp_flags: list[tuple[float, float]] = []
        self._last_agree = (0.0, 0.0)

    def weights(self) -> list[float]:
        m = max(self.logw)
        e = [math.exp(x - m) for x in self.logw]
        z, f, k = sum(e), self.acfg.floor, len(e)
        return [f + (1.0 - k * f) * x / z for x in e]

    def world_cfgs(self, w: list[float], seed: int, cfgs: dict | None = None) -> list[SearchConfig]:
        """One opponent model per guessed world, in proportion to the weights (systematic sampling, then shuffled)."""
        cfgs = cfgs or self.opp_cfgs
        n = max(1, self.scfg.rollouts)
        rng = random.Random(seed ^ 0x5BD1E995)
        u, cum = rng.random(), list(accumulate(w))
        out = []
        for j in range(n):
            x = (j + u) / n * cum[-1]
            i = next((i for i, c in enumerate(cum) if x < c), len(cum) - 1)
            out.append(cfgs[self.types[i]])
        rng.shuffle(out)
        return out

    def __call__(self, battle, side: int, step: int):
        if id(battle) != self._battle_id or battle.turn < self.last_turn:
            self.reset()
            self._battle_id = id(battle)
        self.last_turn = battle.turn
        self._update(battle, side, step)
        oreq = battle.request(1 - side)
        # whether the foe has a decision is public; how many legal actions it really has is not (_likelihoods checks
        # that in each guessed world)
        self.snap = battle.clone() if oreq.kind not in ("wait", "end") and oreq.actions else None
        self.snap_log = len(battle.action_log)
        req = battle.request(side)
        if req.kind in ("wait", "end") or not req.actions:
            return None
        w = self.weights()
        cfg, leaf = self.leaf_for(w)
        use_v = leaf == "v100k"
        self.decisions += 1
        self.v_decisions += int(use_v)
        self.v2_decisions += int(leaf == "v2")
        s = (self.seed * 7919 + step) % SEED_MOD
        cfgs = self.opp_cfgs
        if self.flags_on and "human" in self.types:
            cfgs = dict(self.opp_cfgs)
            cfgs["human"] = replace(cfgs["human"], opp_flags=tuple(self.opp_flags[-FLAG_K:]))
        action, res = search_action(battle, side, cfg, seed=s, opp_cfgs=self.world_cfgs(w, s, cfgs),
                                    hits=self.hits if cfg.hit_filter else None)
        self.last_result = res               # the search's result for this decision (I3: search-distillation targets)
        if self.decision_dir:
            self._log_decision(battle, side, step, req, w, use_v, action, res, leaf)
        if self.prior_dir and res is not None and not res.skipped:
            self._log_prior(battle, side, action)
        if self.n5_dir and res is not None and not res.skipped and self.acfg.model:
            self._log_n5(battle, side)
        return action

    def _log_n5(self, battle, me: int) -> None:
        """N5: rows for the learned rollout policy (battle_bot/n5_distill.py). For each side of this position (ours and
        the opponent's, since the rollouts play both): the engine features StudentPolicy reads, the options legal then, and
        the opponent model's distribution over those options (its target). The opponent model runs on its own rng, so
        no decision changes. Never raises."""
        try:
            import numpy as np

            from . import rowlog
            from .search import learned_model
            from .student_policy import N_OPTIONS, option_actions, raw_state
            model = learned_model(self.acfg.model)
            for s in (me, 1 - me):
                req = battle.request(s)
                if req.kind not in ("move", "switch") or len(req.actions) < 2:
                    continue
                options = option_actions(battle, s)
                if not options:
                    continue
                dist = model.distributions([(battle, s)], random.Random(0))[0]
                target = np.zeros(N_OPTIONS, dtype=np.float32)
                for k, a in options.items():
                    target[k] = float(dist.get(a, 0.0))
                mass = float(target.sum())
                if mass <= 0:
                    continue
                target /= mass
                if not self._n5_path:
                    self._n5_path = rowlog.shard_path(self.n5_dir, N5_LOG)
                rowlog.write_row(self._n5_path, {
                    "v": 1, "game": self.game, "turn": int(battle.turn), "side": int(s),
                    "raw": raw_state(battle, s).astype(np.float32), "legal": sorted(options), "target": target})
        except Exception as exc:
            self._n5_errors += 1
            if self._n5_errors <= 3:
                import sys
                print(f"[n5 log] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    def _log_prior(self, battle, side: int, action) -> None:
        """L10: one row per searched decision of ours, for the search-distilled prior (battle_bot/l10_prior.py): the
        engine features StudentPolicy reads (raw_state, float32), the options that are legal now, and the option the
        search chose, in StudentPolicy's numbering (-1 if the chosen action is not one of the options). Reads the
        battle only, so it never changes a decision. Never raises: logging must not stop or change a game."""
        try:
            import numpy as np

            from . import rowlog
            from .student_policy import option_actions, raw_state
            options = option_actions(battle, side)
            option = next((k for k, a in options.items() if a == action), -1)
            if not self._prior_path:
                self._prior_path = rowlog.shard_path(self.prior_dir, PRIOR_LOG)
            rowlog.write_row(self._prior_path, {
                "v": 1, "game": self.game, "turn": int(battle.turn), "side": int(side),
                "raw": raw_state(battle, side).astype(np.float32), "legal": sorted(options), "option": int(option)})
        except Exception as exc:
            self._prior_errors += 1
            if self._prior_errors <= 3:
                import sys
                print(f"[prior log] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    def leaf_for(self, w: list[float]) -> tuple:
        """(search config, leaf name) of one decision, from the belief ``w`` (w[0] = the Greedy weight):
        "v100k" when the Greedy weight is at least v_at and the spec has a V network (the V100k behaviour);
        "v2" for the other beliefs when ``v2_path`` is set (Phase 2 step 2B.4: the same leaf value convention, so the two
        networks' values are comparable); "hp" otherwise (the HP rule, as before)."""
        if self.scfg.vq_path and w[0] >= self.acfg.v_at:
            return self.scfg, "v100k"
        if self.acfg.v2_path:
            return self.v2_cfg, "v2"
        return self.hp_cfg, "hp"

    def set_context(self, context: dict) -> None:
        """The host's record of the game being played (room, pair, swap, k ...), written into every decision row."""
        self.context = dict(context or {})

    def _log_decision(self, battle, side: int, step: int, req, w: list[float], use_v: bool, action, res,
                      leaf: str = "hp") -> None:
        """L7: one row per decision (see the module docstring). Never raises: logging must not stop or change a game."""
        try:
            import numpy as np

            from . import rowlog
            from .state_features import action_slot, encode_state, legal_mask
            if not self._decision_path:
                self._decision_path = rowlog.shard_path(self.decision_dir, DECISION_LOG)
            num, ids, glob_ = encode_state(battle, side)
            slot = action_slot(action) if action is not None else None
            dslot = action_slot(res.default) if res is not None and res.default is not None else None
            rowlog.write_row(self._decision_path, {
                "v": DECISION_VERSION, "game": self.game, "step": int(step), "turn": int(battle.turn), "side": int(side),
                "kind": req.kind, "num": num.astype(np.float16), "ids": ids.astype(np.int32),
                "glob": glob_.astype(np.float32), "mask": legal_mask(battle, side),
                "types": list(self.types), "w": [float(x) for x in w],
                "flags": [tuple(float(x) for x in f) for f in self.opp_flags[-FLAG_K:]],
                "use_v": bool(use_v), "leaf": leaf, "chosen": slot, "default": dslot,
                "value": float(res.value) if res is not None else None,
                "searched": res is not None and not res.skipped, "ctx": dict(self.context)})
        except Exception as exc:
            self._log_errors = getattr(self, "_log_errors", 0) + 1
            if self._log_errors <= 3:
                import sys
                print(f"[decision log] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    def _update(self, battle, side: int, step: int) -> None:
        snap, self.snap = self.snap, None
        if snap is None:
            return
        opp = 1 - side
        entry = next((e for e in battle.action_log[self.snap_log:]
                      if len(e) >= 4 and e[0] in ("move", "switch") and e[2] == opp), None)
        if entry is None:
            return
        if self.scfg.hit_filter:                            # N4 slice 2: keep the damage the opponent dealt us
            rec = hit_from_turn(snap, battle, side, battle.action_log[self.snap_log:])
            if rec is not None:
                self.hits.setdefault(rec.pos, []).append(rec)
        liks = self._likelihoods(snap, side, entry, step)
        if liks is None:
            return
        d = self.acfg.decay
        self.logw = [d * lw + math.log(max(p, 1e-12)) for lw, p in zip(self.logw, liks)]
        self.updates += 1
        self.opp_flags.append(self._last_agree)
        del self.opp_flags[:-FLAG_K]
        if self.log_path:
            self._log(battle, entry, liks)

    def _likelihoods(self, snap, me: int, entry: tuple, step: int) -> list[float] | None:
        opp = 1 - me
        cases = []
        for k in range(self.acfg.belief_worlds if self.scfg.fair else 1):
            if self.scfg.fair:
                r = random.Random((self.seed * 1_000_003 + step * 1009 + k) % SEED_MOD)
                w = determinize(snap, me, r, keep=self.scfg.reveal)
            else:
                w = snap
            a = match_action(w, opp, entry)
            if a is None:
                continue
            req = w.request(opp)
            if len(req.actions) < 2:
                return None
            cases.append((w, req, a))
        if not cases:
            return None
        human = self._human_probs(cases, opp, step) if "human" in self.types else None
        sums = [0.0] * len(self.types)
        agree = {"greedy": 0, "maxdamage": 0}
        for c, (w, req, a) in enumerate(cases):
            n = len(req.actions)
            for i, t in enumerate(self.types):
                if t == "human":
                    p = human[c]
                else:
                    p = self._heuristic_prob(t, w, opp, req, a)
                    if p > self.acfg.eps / n * 1.0001 + 1e-12:              # the move is one of its top choices
                        agree[t] += 1
                sums[i] += p
        k = len(cases)
        self._last_agree = (float(2 * agree["greedy"] > k), float(2 * agree["maxdamage"] > k))
        return [s / k for s in sums]

    def _human_probs(self, cases: list, opp: int, step: int) -> list[float]:
        e = self.acfg.student_eps
        if self.acfg.model:
            rng = random.Random((self.seed * 31 + step * 7 + 3) % SEED_MOD)
            dists = learned_model(self.acfg.model).distributions([(w, opp) for w, _, _ in cases], rng,
                                                                 flags=self.opp_flags if self.flags_on else None)
        else:
            dists = [student_model(self.acfg.student).option_distribution(w, opp) for w, _, _ in cases]
        out = []
        for (w, req, a), dist in zip(cases, dists):
            n = len(req.actions)
            p = dist.get(a, 0.0) if dist else 1.0 / n
            out.append((1.0 - e) * p + e / n)
        return out

    def _heuristic_prob(self, kind: str, w, opp: int, req, a: Action) -> float:
        n = len(req.actions)
        scored = score_legal_actions(observe(w, opp), req, w.dex, mode=kind, rules=w.rules)
        best = max(s for _, s in scored)
        top = [x for x, s in scored if s >= best - 1e-9]
        return (1.0 - self.acfg.eps) * (1.0 / len(top) if a in top else 0.0) + self.acfg.eps / n

    def _log(self, battle, entry: tuple, liks: list[float]) -> None:
        row = {"game": self.game, "turn": battle.turn, "types": self.types,
               "w": [round(x, 4) for x in self.weights()], "lik": [round(x, 4) for x in liks],
               "obs": [entry[0], str(entry[3])], "updates": self.updates,
               "decisions": self.decisions, "v_decisions": self.v_decisions}
        try:
            with open(f"{self.log_path}.{os.getpid()}", "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        except OSError:
            pass


def make_adaptive(spec: str, seed: int) -> AdaptiveBot:
    acfg, scfg = parse_spec(spec)
    return AdaptiveBot(acfg, scfg, seed)