"""Observation / rules / action-mask tensors for the battle net.

Important names used across the package:
  ``FeatureBatch``, ``ActionIndexer``, ``encode_observation``, ``encode_rules``,
  ``build_action_mask``, ``action_to_index``, ``index_to_action``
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
    """One (or a batch of) encoded decision step(s).

    Important fields to fill when implementing:
      obs_vec      -- flat or structured tensor from ``encode_observation``
      rules_vec    -- from ``encode_rules``
      action_mask  -- bool/float mask over ``ActionIndexer.n_actions``
      legal_actions -- original ``list[Action]`` (batch size 1) or parallel lists
    """

    obs_vec: Any
    rules_vec: Any
    action_mask: Any
    legal_actions: list[Action]


class ActionIndexer:
    """Maps legal ``Action`` objects <-> fixed integer ids for the policy head.

    Important methods/attrs:
      ``n_actions``, ``action_to_index``, ``index_to_action``,
      ``build_mask(request)``, maybe ``move_slot_offset``, ``switch_offset``, ``item_offset``
    """

    def __init__(self, dex: Dex, *, max_moves: int = 4, max_team: int = 6,
                 max_bag_item_kinds: int | None = None) -> None:
        self.dex = dex
        self.max_moves = max_moves
        self.max_team = max_team
        self.max_bag_item_kinds = max_bag_item_kinds
        self.n_actions: int = 0
        # Pseudo:
        #   layout = [move_0..move_{max_moves-1}] + [switch_0..switch_{max_team-1}]
        #            + [item slots if bag_items]
        #   self.n_actions = len(layout)
        raise NotImplementedError("ActionIndexer.__init__")

    def action_to_index(self, action: Action, request: Request) -> int:
        """Map one legal action to its policy-logit index.

        Pseudo:
          if action.kind == "move": return action.index  # or struggle slot
          if action.kind == "switch": return max_moves + action.index
          if action.kind == "item": return item_base + bag_item_id_index
        """
        raise NotImplementedError("ActionIndexer.action_to_index")

    def index_to_action(self, index: int, request: Request) -> Action:
        """Inverse of ``action_to_index`` among ``request.actions``.

        Pseudo:
          for a in request.actions:
              if self.action_to_index(a, request) == index: return a
          raise ValueError
        """
        raise NotImplementedError("ActionIndexer.index_to_action")

    def build_mask(self, request: Request) -> Any:
        """Bool/float vector length ``n_actions``; True where legal.

        Pseudo:
          mask = zeros(n_actions)
          for a in request.actions:
              mask[self.action_to_index(a, request)] = 1
          return mask
        """
        raise NotImplementedError("ActionIndexer.build_mask")


def encode_observation(obs: dict[str, Any], dex: Dex) -> Any:
    """Public battle view -> tensor / feature dict (no peeking at hidden foe sets).

    Important inputs from ``obs``:
      obs["me"]["team"], obs["opp"]["team"], obs["weather"],
      obs["me"|"opp"]["conditions"], obs.get("rules")

    Pseudo:
      for each own mon: hp_frac, status one-hot, types, boosts, moves (id emb / bp)
      for each foe mon: revealed? hpPct, known types/moves else unknown token
      field: weather, screens, spikes, ...
      return concat or nested tensors ready for BattleEncoder
    """
    raise NotImplementedError("encode_observation")


def encode_rules(rules: Any) -> Any:
    """Active ``Rules`` / rules dict -> fixed rule vector for the rule encoder.

    Important sources:
      ``Rules.values``, bool flags (bag_items, sleep_clause, ...),
      categorical ids (generation_mechanics, faint_handling, type_chart, tier)

    Pseudo:
      bools = [float(rules[k]) for k in BOOL_KEYS]
      cats  = embedding_ids for categorical keys
      return concat(bools, cat_onehots_or_ids)
    """
    raise NotImplementedError("encode_rules")


def build_features(obs: dict[str, Any], request: Request, dex: Dex,
                   indexer: ActionIndexer, rules: Any = None) -> FeatureBatch:
    """Bundle obs + rules + mask for one decision.

    Pseudo:
      rules_src = rules or obs.get("rules")
      return FeatureBatch(
          obs_vec=encode_observation(obs, dex),
          rules_vec=encode_rules(rules_src),
          action_mask=indexer.build_mask(request),
          legal_actions=list(request.actions),
      )
    """
    raise NotImplementedError("build_features")
