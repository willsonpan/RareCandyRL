"""make_bot (battle_bot/h2h.py) accepts the behaviour specs too, so the engine-only runs can use MaxDamage or noisy Greedy."""
from __future__ import annotations

import pytest

pytest.importorskip("engine")

from battle_bot.h2h import make_bot                                  # noqa: E402
from bridge.rule_sweep import RuleSweep                              # noqa: E402


@pytest.mark.parametrize("spec", ["greedy", "maxdamage", "eps25", "random"])
def test_behaviour_spec_plays_legal_actions(spec):
    battle, _ = RuleSweep("0").build(0, 0, battle_seed=7_799_300, max_turns=1000)
    bot = make_bot(spec, battle.dex, battle.rules, 7)
    for side in (0, 1):
        req = battle.request(side)
        if req.kind in ("wait", "end") or not req.actions:
            continue
        action = bot(battle, side, 0)
        assert action in req.actions


def test_unknown_spec_is_refused():
    battle, _ = RuleSweep("0").build(0, 0, battle_seed=7_799_301, max_turns=1000)
    with pytest.raises(ValueError):
        make_bot("not_a_bot", battle.dex, battle.rules, 7)
