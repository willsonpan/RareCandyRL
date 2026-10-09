"""Step 3 - play games with any policies and record each decision as a ``Transition``.

Used by behaviour cloning (teacher games), PPO (self-play) and evaluation. Uses only the public engine API:
``Battle``, ``battle.request(side)``, ``observe(battle, side)``, ``battle.step(choices)``, ``battle.winner``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import torch

from engine import Action, Battle, Dex, Rules, observe, random_team
from engine.actions import Request as RequestType
from heuristics.bots import GreedyBot, MaxDamageBot

from .features import ActionIndexer, FeatureBatch, build_features

IGNORE_INDEX = -100          # label for "no belief target" (the default ignore_index of F.cross_entropy)


@dataclass
class Transition:
    """One decision by one side.

    Fields:
        obs, rules        what the side saw and the game's rules
        action            the Action it chose; action_index = its ActionIndexer index
        reward, done      reward is 0 except on the side's last decision; done marks that decision
        foe_action_index  what the opponent chose on the same step (belief-head label), or None
        log_prob, value   from BattleNet.act, PPO only
        features          the FeatureBatch used (saves re-encoding)
        advantage, return_  filled in by PPO before an update
    """

    obs: dict[str, Any]
    rules: Any
    action: Action
    action_index: int
    reward: float = 0.0
    done: bool = False
    foe_action_index: int | None = None
    log_prob: Any = None
    value: Any = None
    features: FeatureBatch | None = None
    advantage: float = 0.0
    return_: float = 0.0


@dataclass
class Episode:
    """All transitions of one side in one game, plus the game's winner (0, 1 or None for a draw)."""

    side: int
    transitions: list[Transition] = field(default_factory=list)
    winner: int | None = None


class PolicyFn(Protocol):
    """A policy as a function: (obs, request, side) -> an Action from request.actions."""

    def __call__(self, obs: dict[str, Any], request: RequestType, side: int) -> Action: ...


def dex_for(rules: Rules) -> Dex:
    """The dex (Pokemon pool + type chart) a rule set plays with; ``Dex.load`` caches, so this is cheap."""
    return Dex.load(rules.gen, rules.chart)


def make_battle(dex: Dex, rules: Rules, rng: Any,
                team0: list | None = None, team1: list | None = None,
                seed: int | None = None) -> Battle:
    """Create and start a battle; a team not given is drawn with ``random_team``."""
    t0 = team0 if team0 is not None else random_team(dex, rng=rng, rules=rules)
    t1 = team1 if team1 is not None else random_team(dex, rng=rng, rules=rules)
    battle = Battle(dex, t0, t1, seed=seed, rules=rules)
    battle.start()
    return battle


def play_episode(dex: Dex, rules: Rules, policies: dict[int, PolicyFn],
                 indexer: ActionIndexer, *, seed: int | None = None, record: tuple[int, ...] = (0, 1),
                 teams: tuple[list | None, list | None] = (None, None),
                 stash: dict | None = None) -> tuple[Battle, list[Episode]]:
    """Play one full game; return the battle and one Episode per side in ``record`` (in ``record`` order)."""
    rng = random.Random(seed)
    battle = make_battle(dex, rules, rng, teams[0], teams[1], seed=seed)
    episodes = {side: Episode(side) for side in record}
    while not battle.ended:
        choices: dict[int, Action] = {}
        pending: dict[int, Transition] = {}
        for side in (0, 1):
            request = battle.request(side)
            if request.kind in ("wait", "end"):
                continue
            obs = observe(battle, side)
            action = policies[side](obs, request, side)
            choices[side] = action
            extra = stash.pop(side, None) if stash is not None else None     # (log_prob, value[, features])
            index = indexer.try_index(action) if side in episodes else None
            if index is not None:
                # (an action the layout cannot express - a bag item without a slot - is played but not recorded)
                feats = extra[2] if extra is not None and len(extra) > 2 else build_features(obs, request, dex,
                                                                                               indexer, rules)
                tr = Transition(obs, rules, action, index, features=feats)
                if extra is not None:
                    tr.log_prob, tr.value = extra[0], extra[1]
                pending[side] = tr
        for side, tr in pending.items():
            foe = 1 - side
            tr.foe_action_index = indexer.try_index(choices[foe]) if foe in choices else None
            episodes[side].transitions.append(tr)
        battle.step(choices)
    for ep in episodes.values():
        ep.winner = battle.winner
        if ep.transitions:
            last = ep.transitions[-1]
            last.done = True
            last.reward = 0.0 if battle.winner is None else (1.0 if battle.winner == ep.side else -1.0)
    return battle, [episodes[side] for side in record]


def bot_policy_fn(bot: Any) -> PolicyFn:
    """Wrap a bot that has ``choose(obs, request)`` as a PolicyFn (the bot must already have its team)."""
    def fn(obs: dict[str, Any], request: RequestType, side: int) -> Action:
        return bot.choose(obs, request)
    return fn


def collect_teacher_transitions(dex: Dex, n_games: int, indexer: ActionIndexer,
                                *, rules_sampler: Callable[[], Rules] | None = None,
                                seed: int = 0, maxdamage_share: float = 0.0) -> list[Transition]:
    """Behaviour-cloning data: GreedyBot games with every Greedy decision recorded.

    ``maxdamage_share`` of the games put a MaxDamageBot on one side (its decisions are not recorded) for more
    varied positions. For large datasets, run several calls with different seeds in worker processes.
    """
    rng = random.Random(seed)
    data: list[Transition] = []
    for i in range(n_games):
        rules = rules_sampler() if rules_sampler else Rules(preset="gen3_ou")
        game_dex = dex if (rules.gen, rules.chart) == (dex.gen, dex.chart) else dex_for(rules)
        bots: dict[int, Any] = {0: GreedyBot(seed=seed * 100_003 + 2 * i), 1: GreedyBot(seed=seed * 100_003 + 2 * i + 1)}
        record: tuple[int, ...] = (0, 1)
        if maxdamage_share and rng.random() < maxdamage_share:
            other = rng.randrange(2)
            bots[other] = MaxDamageBot(seed=seed * 100_003 + 2 * i + 1)
            record = (1 - other,)
        teams = (bots[0].team(game_dex, rules), bots[1].team(game_dex, rules))
        policies = {side: bot_policy_fn(bot) for side, bot in bots.items()}
        _, episodes = play_episode(game_dex, rules, policies, indexer, seed=seed * 100_003 + i,
                                   record=record, teams=teams)
        for ep in episodes:
            data.extend(ep.transitions)
    return data


def stack_transitions(transitions: list[Transition]) -> dict[str, Any]:
    """Turn a list of transitions into one batch dict of tensors.

    Keys: obs_vec, rules_vec, action_mask, action_index, foe_action_index (IGNORE_INDEX when unknown),
    old_log_prob / old_value (None unless every transition has them), advantage, return_, reward, done.
    """
    def opt_stack(values: list) -> Any:
        if any(v is None for v in values):
            return None
        return torch.stack([torch.as_tensor(v, dtype=torch.float32).reshape(()) for v in values])

    return {
        "obs_vec": torch.stack([t.features.obs_vec for t in transitions]),
        "rules_vec": torch.stack([t.features.rules_vec for t in transitions]),
        "action_mask": torch.stack([t.features.action_mask for t in transitions]),
        "action_index": torch.tensor([t.action_index for t in transitions], dtype=torch.long),
        "foe_action_index": torch.tensor([IGNORE_INDEX if t.foe_action_index is None else t.foe_action_index
                                          for t in transitions], dtype=torch.long),
        "old_log_prob": opt_stack([t.log_prob for t in transitions]),
        "old_value": opt_stack([t.value for t in transitions]),
        "advantage": torch.tensor([t.advantage for t in transitions], dtype=torch.float32),
        "return_": torch.tensor([t.return_ for t in transitions], dtype=torch.float32),
        "reward": torch.tensor([t.reward for t in transitions], dtype=torch.float32),
        "done": torch.tensor([t.done for t in transitions], dtype=torch.bool),
    }