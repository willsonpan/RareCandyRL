"""Step 1 - turn what a side may see into network inputs, and map actions to policy outputs.

Everything here works from ``engine.observe(battle, side)`` (a dict) and the ``Request`` the battle sends that
side; nothing may read the ``Battle`` object.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from engine.actions import Action, Request
from engine.dex import Dex
from engine.rules import Rules


@dataclass
class FeatureBatch:
    """All network inputs for one decision (or a stacked batch of decisions).

    Description:
        The single object passed from feature encoding to ``BattleNet.forward`` / ``BattleNet.act``.

    Fields:
        obs_vec        float tensor [obs_dim] (or [B, obs_dim]) from ``encode_observation``
        rules_vec      float tensor [rules_dim] from ``encode_rules`` (``Rules.vector()``)
        action_mask    bool tensor [n_actions]; True where the action is legal now
        legal_actions  the original ``list[Action]`` from ``request.actions`` (to map an index back)
    """

    obs_vec: Any
    rules_vec: Any
    action_mask: Any
    legal_actions: list[Action]


class ActionIndexer:
    """Fixed numbering of every possible action, so the policy head has one logit per action.

    Description:
        The policy outputs ``n_actions`` logits. This class decides which logit means which ``Action``:
            [0 .. max_moves-1]                        use move slot i            (Action("move", i))
            [max_moves]                               Struggle                   (Action("move", -1))
            [max_moves+1]                             recharge                   (Action("recharge"))
            [switch_base .. switch_base+max_team-1]   switch to team member j    (Action("switch", j));
                                                      also used for Team Preview leads and forced replacements
            [item_base ..]                            bag item k on member j     (Action("item", j, item_id=k)),
                                                      only when ``max_bag_item_kinds`` is set
    Attributes to set in __init__:
        max_moves, max_team, max_bag_item_kinds, struggle_index, recharge_index, switch_base, item_base,
        bag_item_ids (sorted list of bag item ids, e.g. from ``engine.bag.BAG_ITEMS``), n_actions
    """

    def __init__(self, dex: Dex, *, max_moves: int = 4, max_team: int = 6,
                 max_bag_item_kinds: int | None = None) -> None:
        """Build the layout above.

        Pseudo-code:
            self.dex, self.max_moves, self.max_team = dex, max_moves, max_team
            self.struggle_index = max_moves
            self.recharge_index = max_moves + 1
            self.switch_base = max_moves + 2
            self.item_base = self.switch_base + max_team
            self.bag_item_ids = sorted(BAG_ITEMS)[:max_bag_item_kinds] if max_bag_item_kinds else []
            self.n_actions = self.item_base + len(self.bag_item_ids) * max_team

        Names:
            uses      engine.bag.BAG_ITEMS
            produces  self.struggle_index, self.recharge_index, self.switch_base, self.item_base,
                      self.bag_item_ids, self.n_actions
        """
        self.dex = dex
        self.max_moves = max_moves
        self.max_team = max_team
        self.max_bag_item_kinds = max_bag_item_kinds
        self.n_actions: int = 0
        raise NotImplementedError("ActionIndexer.__init__")

    def action_to_index(self, action: Action) -> int:
        """Return the logit index of one ``Action``.

        Pseudo-code:
            if action.kind == "move":
                return self.struggle_index if action.index == -1 else action.index
            if action.kind == "recharge":
                return self.recharge_index
            if action.kind == "switch":
                return self.switch_base + action.index          # team position, 0-5
            if action.kind == "item":
                k = self.bag_item_ids.index(action.item_id)
                return self.item_base + k * self.max_team + action.index
            raise ValueError(action)

        Names:
            inputs    action.kind, action.index, action.item_id
            uses      self.struggle_index, self.recharge_index, self.switch_base, self.item_base, self.bag_item_ids
        """
        raise NotImplementedError("ActionIndexer.action_to_index")

    def index_to_action(self, index: int, request: Request) -> Action:
        """Return the legal ``Action`` in ``request.actions`` whose index is ``index``.

        Description:
            The inverse of ``action_to_index``, restricted to what is legal now (so a masked policy can never
            return an illegal action).

        Pseudo-code:
            for action in request.actions:
                if self.action_to_index(action) == index:
                    return action
            raise ValueError(f"index {index} is not legal: {request.actions}")

        Names:
            inputs    index, request.actions
            uses      self.action_to_index
        """
        raise NotImplementedError("ActionIndexer.index_to_action")

    def build_mask(self, request: Request) -> Any:
        """Bool tensor of length ``n_actions``: True for every legal action in this request.

        Pseudo-code:
            mask = torch.zeros(self.n_actions, dtype=torch.bool)
            for action in request.actions:
                mask[self.action_to_index(action)] = True
            return mask

        Names:
            inputs    request.actions
            uses      self.action_to_index, self.n_actions
            produces  mask
        """
        raise NotImplementedError("ActionIndexer.build_mask")


def encode_observation(obs: dict[str, Any], dex: Dex) -> Any:
    """Turn a public observation into a fixed-size float tensor (``obs_dim`` long).

    Description:
        One block per own Pokemon (6), one block per opponent Pokemon (6, unknown ones zero-filled with an
        "unknown" flag), then field features. Only what ``observe`` exposes may be used: the opponent's moves are
        ``revealedMoves`` (public or used), its HP is ``hpPct``, its stats are not given. Keep the order of
        Pokemon stable (by ``position``) and put the active one first, or add an "is active" flag.

    Pseudo-code:
        own_blocks = [encode_own_mon(p, dex) for p in obs["me"]["team"]]           # pad to 6
        foe_blocks = [encode_foe_mon(p, dex) for p in obs["opp"]["team"]]          # pad to 6 with UNKNOWN
        field = [
            one_hot(obs["weather"], WEATHERS), obs["weatherTurns"] or 0,
            *side_conditions(obs["me"]["conditions"]), *side_conditions(obs["opp"]["conditions"]),
            obs["turn"] / 100, phase_one_hot(obs["phase"]),
        ]
        return torch.tensor(flatten(own_blocks + foe_blocks + [field]), dtype=torch.float32)

        encode_own_mon(p):  hp / maxhp, one_hot(status), types multi-hot, boosts / 6, stats / 500,
                            isActive, fainted, per move slot: [move-id embedding index or one-hot type,
                            basePower / 150, accuracy / 100, pp / maxpp], item / ability ids, volatiles flags
        encode_foe_mon(p):  revealed flag, hpPct / 100, one_hot(status), types multi-hot, boosts / 6, isActive,
                            fainted, revealedMoves multi-hot (or ids), usedMoves count, volatiles flags

    Names:
        inputs    obs["me"]["team"][i]: hp, maxhp, status, types, boosts, stats, moves[j]{id, type, basePower,
                  accuracy, pp, maxpp}, item, ability, isActive, fainted, volatiles
                  obs["opp"]["team"][i]: revealed, hpPct, status, types, boosts, isActive, fainted,
                  revealedMoves, usedMoves, volatiles
                  obs["weather"], obs["weatherTurns"], obs["me"|"opp"]["conditions"], obs["turn"], obs["phase"]
        uses      dex.moves / dex.species (ids -> integers), helper functions encode_own_mon, encode_foe_mon,
                  side_conditions, one_hot
        produces  obs_vec (torch.float32, length OBS_DIM - define OBS_DIM as a module constant)
    """
    raise NotImplementedError("encode_observation")


def encode_rules(rules: Any) -> Any:
    """Turn the active rules into a float tensor (``rules_dim`` long).

    Description:
        ``Rules.vector()`` already does this: one-hot per enum field, 0/1 per bool, normalised numbers and
        multi-hot flags; its length is ``Rules.vector_size()``. Observations carry the rules as a dict
        (``obs["rules"]``), so rebuild a ``Rules`` from it first.

    Pseudo-code:
        if isinstance(rules, dict):
            rules = Rules(preset=rules.get("preset", "gen3_ou"), values=rules.get("values"))
        return torch.tensor(rules.vector(), dtype=torch.float32)

    Names:
        inputs    rules (``Rules`` or the dict in ``obs["rules"]``)
        uses      Rules, Rules.vector, Rules.vector_size (for rules_dim)
        produces  rules_vec
    """
    raise NotImplementedError("encode_rules")


def build_features(obs: dict[str, Any], request: Request, dex: Dex,
                   indexer: ActionIndexer, rules: Any = None) -> FeatureBatch:
    """Bundle everything the network needs for one decision.

    Pseudo-code:
        return FeatureBatch(
            obs_vec=encode_observation(obs, dex),
            rules_vec=encode_rules(rules if rules is not None else obs["rules"]),
            action_mask=indexer.build_mask(request),
            legal_actions=list(request.actions),
        )

    Names:
        uses      encode_observation, encode_rules, indexer.build_mask
        produces  FeatureBatch
    """
    raise NotImplementedError("build_features")
