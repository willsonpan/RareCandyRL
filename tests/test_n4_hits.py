"""N4 slice 2: the damage the opponent dealt us (battle_bot.hit_log) and the guessed spreads it rules out."""
from __future__ import annotations

import math
import random

import pytest

pytest.importorskip("engine")

from battle_bot.damage_infer import attacker_stat, gen3_hit_range  # noqa: E402
from battle_bot.determinize import draw_hidden  # noqa: E402
from battle_bot.hit_log import HitRecord, consistent, hit_from_turn  # noqa: E402
from battle_bot.search import SearchConfig  # noqa: E402


def _battle(seed: int = 7_900_000, game: int = 0):
    from bridge.rule_sweep import RuleSweep
    battle, _ = RuleSweep("0").build(game, 0, battle_seed=seed, max_turns=150)
    return battle


def _predicted(dex, pset, move_id: str, defender_stat: int, defender_types) -> tuple[int, int]:
    mv = dex.move(move_id)
    physical = mv.category.lower() == "physical"
    species = dex.species[pset.species]
    eff = dex.effectiveness(mv.type, list(defender_types))
    return gen3_hit_range(pset.level, mv.base_power, attacker_stat(dex, pset, physical), defender_stat, physical,
                          mv.type in species.types, eff)


def test_consistent_accepts_the_true_damage_and_rejects_a_far_one():
    battle = _battle()
    dex = battle.dex
    pset = battle.sides[1].active.set
    lo, hi = _predicted(dex, pset, "thunderbolt", 200, ("Normal",))
    mid = (lo + hi) / 2
    near = HitRecord(pos=0, move_id="thunderbolt", move_type="Electric", bp=90, physical=False,
                     defender_types=("Normal",), defender_stat=200, lo=mid - 1, hi=mid + 1)
    far = HitRecord(pos=0, move_id="thunderbolt", move_type="Electric", bp=90, physical=False,
                    defender_types=("Normal",), defender_stat=200, lo=5 * hi, hi=5 * hi + 2)
    assert consistent(dex, pset, near)
    assert not consistent(dex, pset, far)


def test_a_knockout_record_only_needs_at_least_the_hp_it_had():
    battle = _battle()
    dex = battle.dex
    pset = battle.sides[1].active.set
    lo, hi = _predicted(dex, pset, "thunderbolt", 200, ("Normal",))
    ko = HitRecord(pos=0, move_id="thunderbolt", move_type="Electric", bp=90, physical=False,
                   defender_types=("Normal",), defender_stat=200, lo=lo - 1, hi=math.inf)
    assert consistent(dex, pset, ko)


def test_hit_from_turn_brackets_the_engine_damage():
    """On random turns, the logged interval contains the damage the engine actually dealt (ground truth from the
    engine's own damage events), for every hit the log accepts."""
    from bridge.rule_sweep import RuleSweep
    checked = 0
    for g in range(60):
        battle, _ = RuleSweep("0").build(g, 0, battle_seed=7_901_000 + g, max_turns=150)
        rng = random.Random(7_902_000 + g)
        while not battle.ended and battle.turn < 150 and checked < 40:
            snap = battle.clone()
            n_before = len(battle.action_log)
            choices = {}
            for s in (0, 1):
                req = battle.request(s)
                if req.kind not in ("wait", "end") and req.actions:
                    choices[s] = rng.choice(req.actions)
            if not choices:
                break
            battle.step(choices)
            rec = hit_from_turn(snap, battle, 0, battle.action_log[n_before:])
            if rec is not None:
                attacker = battle.sides[1].active
                dealt = [e["damage"] for e in battle.sides[0].active.damage_taken_this_turn
                         if e["source"] is attacker and isinstance(e["damage"], int)]
                if dealt:
                    checked += 1
                    if math.isinf(rec.hi):
                        assert dealt[0] >= rec.lo - 1
                    else:
                        assert rec.lo - 1 <= dealt[0] <= rec.hi + 1, (rec, dealt)
        if checked >= 40:
            break
    assert checked >= 10          # the test must actually exercise the logged hits


def test_draw_hidden_guesses_explain_the_logged_hits():
    battle = _battle()
    dex = battle.dex
    attacker = battle.sides[1].active
    attacker.revealed = True                         # a revealed Pokemon: its spread is guessed from usage
    defender = battle.sides[0].active
    lo, hi = _predicted(dex, attacker.set, "thunderbolt", defender.stats["spd"], defender.types)
    rec = HitRecord(pos=attacker.position, move_id="thunderbolt", move_type="Electric", bp=90, physical=False,
                    defender_types=tuple(defender.types), defender_stat=defender.stats["spd"], lo=lo, hi=hi)
    out = draw_hidden(battle, 0, random.Random(5), hits={attacker.position: [rec]}, hit_tries=200)
    guess = out[attacker.position]
    assert guess is not None and guess.kind == "seen"
    assert consistent(dex, guess.pset, rec)


def test_hit_filter_is_off_by_default_and_parses_from_a_spec():
    assert SearchConfig().hit_filter is False
    assert SearchConfig().hit_tries == 30
    from battle_bot.search import config_from_spec
    assert config_from_spec("sharp@hit_filter=1,hit_tries=5").hit_filter is True
    assert config_from_spec("sharp@hit_filter=1,hit_tries=5").hit_tries == 5
