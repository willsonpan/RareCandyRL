"""Step 3 - play games with any policies and record every decision as a ``Transition``.

Used by behaviour cloning (teacher games), PPO (self-play) and evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from engine import Action, Battle, Dex, Request, Rules, observe, random_team
from engine.actions import Request as RequestType
from heuristics.bots import GreedyBot

from .features import ActionIndexer, FeatureBatch, build_features


@dataclass
class Transition:
    """One decision by one side.

    Fields:
        obs               the observation the side saw (``observe(battle, side)``)
        rules             the ``Rules`` of the game
        action            the ``Action`` it chose
        action_index      ``indexer.action_to_index(action)``
        reward            0.0 for every step except the side's last one: +1 win, -1 loss, 0 draw
        done              True on the side's last step
        foe_action_index  index of the opponent's action on the same turn (belief-head label), or None
        log_prob, value   from ``BattleNet.act`` when the learner chose it (PPO only)
        features          the ``FeatureBatch`` used for the decision (avoid re-encoding later)
        advantage, return_  filled by ``ppo.compute_gae`` before an update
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
    """All transitions of one side in one game.

    Fields:
        side         0 or 1
        transitions  list[Transition] in time order
        winner       battle.winner after the game (0, 1 or None for a draw / turn limit)
    """

    side: int
    transitions: list[Transition] = field(default_factory=list)
    winner: int | None = None


class PolicyFn(Protocol):
    """A policy as a plain function: ``(obs, request, side) -> Action`` (must return one of request.actions)."""

    def __call__(self, obs: dict[str, Any], request: RequestType, side: int) -> Action: ...


def make_battle(dex: Dex, rules: Rules, rng: Any,
                team0: list | None = None, team1: list | None = None,
                seed: int | None = None) -> Battle:
    """Create and start a battle with given or random usage-based teams.

    Pseudo-code:
        t0 = team0 or random_team(dex, rng=rng, rules=rules)
        t1 = team1 or random_team(dex, rng=rng, rules=rules)
        battle = Battle(dex, t0, t1, seed=seed, rules=rules)
        battle.start()
        return battle

    Names:
        uses      random_team, Battle, Battle.start
        produces  battle
    """
    raise NotImplementedError("make_battle")


def play_episode(dex: Dex, rules: Rules, policies: dict[int, PolicyFn],
                 indexer: ActionIndexer, *, seed: int | None = None, record: tuple[int, ...] = (0, 1),
                 teams: tuple[list | None, list | None] = (None, None),
                 stash: dict | None = None) -> tuple[Battle, list[Episode]]:
    """Play one full game and return the battle plus one ``Episode`` per recorded side.

    Description:
        Each loop iteration asks every side that has something to decide (``request.kind`` in "move",
        "switch", "preview"), steps the battle once with all choices, and stores a Transition per recorded
        side. The opponent's action of the same step becomes the belief label. When the game ends, the last
        transition of each side gets reward +1 / -1 / 0 and done=True. The engine ends drawn games by itself
        (rules' turn limit).

    Pseudo-code:
        rng = random.Random(seed)
        battle = make_battle(dex, rules, rng, *teams, seed=seed)
        episodes = {s: Episode(side=s) for s in record}
        while not battle.ended:
            choices, step = {}, {}
            for side in (0, 1):
                request = battle.request(side)
                if request.kind in ("wait", "end"):
                    continue
                obs = observe(battle, side)
                action = policies[side](obs, request, side)
                choices[side] = action
                if side in episodes:
                    feats = build_features(obs, request, dex, indexer, rules)
                    step[side] = Transition(obs, rules, action, indexer.action_to_index(action), features=feats)
                    if stash is not None and side in stash:            # PPO: log_prob / value of this choice
                        step[side].log_prob, step[side].value = stash.pop(side)
            for side, tr in step.items():                          # belief label: what the foe did this step
                foe = 1 - side
                tr.foe_action_index = indexer.action_to_index(choices[foe]) if foe in choices else None
                episodes[side].transitions.append(tr)
            battle.step(choices)
        for ep in episodes.values():
            ep.winner = battle.winner
            if ep.transitions:
                last = ep.transitions[-1]
                last.done = True
                last.reward = 0.0 if battle.winner is None else (1.0 if battle.winner == ep.side else -1.0)
        return battle, list(episodes.values())

    Names:
        inputs    policies[side](obs, request, side), indexer, rules, seed, record (sides to record),
                  teams (pre-built teams or None), stash (dict filled by ppo.net_policy_fn)
        uses      make_battle, battle.request, battle.step, battle.ended, battle.winner, observe,
                  build_features, indexer.action_to_index
        produces  battle, list[Episode]
    """
    raise NotImplementedError("play_episode")


def bot_policy_fn(bot: Any) -> PolicyFn:
    """Wrap any bot with ``choose(obs, request)`` (GreedyBot, MaxDamageBot, RandomBot, LearnedBot) as a PolicyFn.

    Pseudo-code:
        def fn(obs, request, side):
            return bot.choose(obs, request)
        return fn

    Names:
        inputs    bot (already given its team: ``bot.team(dex, rules)``)
        produces  fn
    """
    raise NotImplementedError("bot_policy_fn")


def collect_teacher_transitions(dex: Dex, n_games: int, indexer: ActionIndexer,
                                *, rules_sampler: Callable[[], Rules] | None = None,
                                seed: int = 0) -> list[Transition]:
    """Behaviour-cloning data: games where both sides are GreedyBot, every decision recorded.

    Description:
        The teacher is ``heuristics.bots.GreedyBot``. Mixing in some Greedy-vs-MaxDamage games gives more
        varied positions. The bots build their own teams for the sampled rules; the battle is created with
        those teams.

    Pseudo-code:
        transitions = []
        for i in range(n_games):
            rules = rules_sampler() if rules_sampler else Rules(preset="gen3_ou")
            bots = {0: GreedyBot(seed=seed + 2 * i), 1: GreedyBot(seed=seed + 2 * i + 1)}
            teams = (bots[0].team(dex, rules), bots[1].team(dex, rules))
            policies = {s: bot_policy_fn(bots[s]) for s in (0, 1)}
            _, episodes = play_episode(dex, rules, policies, indexer, seed=seed + i, teams=teams)
            for ep in episodes:
                transitions.extend(ep.transitions)
        return transitions

    Names:
        uses      GreedyBot, GreedyBot.team, bot_policy_fn, play_episode, Rules
        produces  transitions (list[Transition])
    """
    raise NotImplementedError("collect_teacher_transitions")


def stack_transitions(transitions: list[Transition]) -> dict[str, Any]:
    """Turn a list of transitions into batched tensors for training.

    Pseudo-code:
        return {
            "obs_vec":          torch.stack([t.features.obs_vec for t in transitions]),
            "rules_vec":        torch.stack([t.features.rules_vec for t in transitions]),
            "action_mask":      torch.stack([t.features.action_mask for t in transitions]),
            "action_index":     torch.tensor([t.action_index for t in transitions]),
            "foe_action_index": torch.tensor([t.foe_action_index if t.foe_action_index is not None else -100
                                              for t in transitions]),     # -100 = ignore_index of cross_entropy
            "old_log_prob":     torch.stack([t.log_prob for t in transitions]) if PPO data else None,
            "advantage":        torch.tensor([t.advantage for t in transitions]),
            "return_":          torch.tensor([t.return_ for t in transitions]),
        }

    Names:
        inputs    Transition.features.{obs_vec, rules_vec, action_mask}, action_index, foe_action_index,
                  log_prob, advantage, return_
        produces  batch dict with the keys above (used by clone.behavior_clone_loss and ppo.ppo_loss)
    """
    raise NotImplementedError("stack_transitions")
