"""The random-rules sweep (bridge/rule_sweep.py): rule sampling, pairs, Hidden Power under DV rules, the
engine-only runs, and Metamon's own parser on games with changed rules."""
from __future__ import annotations

import inspect
import logging
import random

import pytest

pytest.importorskip("engine")

from bridge.rule_sweep import FIXED, PRESET, RuleSweep, play_pair, sample_rules   # noqa: E402

NAMES = ("Alice", "Bob")
SKIP = {"", "t:", "init"}


@pytest.mark.parametrize("k", [0, 1, 2, 4])
def test_sample_rules_changes_exactly_k(k):
    from engine.rules import PRESETS
    base, rng = PRESETS[PRESET], random.Random(k)
    for _ in range(25):
        rules, changed = sample_rules(k, rng)
        assert len(changed) == k
        assert changed == sorted(key for key in base if rules.values.get(key) != base[key])
        assert all(rules.values[key] == base[key] for key in FIXED)


def test_sample_rules_all_keeps_fixed_rules():
    from engine.rules import PRESETS
    base, rng = PRESETS[PRESET], random.Random(7)
    for _ in range(10):
        rules, changed = sample_rules("all", rng)
        assert len(changed) >= 5
        assert all(rules.values[key] == base[key] for key in FIXED)


def test_pairs_share_rules_and_swap_teams():
    sweep = RuleSweep(flips=2, seed=123)
    b0, a0 = sweep.build(0, 0, battle_seed=1)
    b1, a1 = sweep.build(0, 1, battle_seed=2)
    assert a0["changed"] == a1["changed"] and (a0["pair"], a1["pair"]) == (0, 0) and (a0["swap"], a1["swap"]) == (0, 1)
    species = lambda b, s: [p.species.id for p in b.sides[s].team]
    assert species(b0, 0) == species(b1, 1) and species(b0, 1) == species(b1, 0)
    assert RuleSweep(flips=2, seed=123).build(0, 0, battle_seed=1)[1] == a0          # deterministic
    factory = RuleSweep(flips=2, seed=123)
    first, second = factory("gen3ou", ((), ()), 5), factory("gen3ou", ((), ()), 6)
    assert (first.assignment["swap"], second.assignment["swap"]) == (0, 1)
    assert first.assignment["changed"] == a0["changed"]


def test_hidden_power_follows_dv_rules_in_gen3():
    from bridge.engine_battle import EngineBattle
    from engine.battle import Battle
    from engine.dex import Dex
    from engine.hidden_power import hidden_power, normalize_set
    from engine.rules import PRESETS, Rules
    from engine.state import PokemonSet
    rules = Rules(values={**PRESETS[PRESET], "stat_formula": "dv_statexp"}, preset=PRESET)
    dex = Dex.load(rules.gen, rules.chart)

    def zapdos():
        p = PokemonSet(species="zapdos", moves=["thunderbolt", "hiddenpowergrass"], ability="pressure",
                       item="leftovers")
        assert not normalize_set(p, dex, rules)
        return p

    battle = Battle(dex, [zapdos()], [zapdos()], seed=1, rules=rules, log=False)
    battle.start()
    kind, power = hidden_power(dict(battle.sides[0].team[0].set.ivs), True)
    assert str(kind).lower() == "grass"
    moves = [m["move"] for m in EngineBattle(battle).request(0)["active"][0]["moves"]]
    assert f"Hidden Power Grass {power}" in moves, moves


def test_local_pair_plays_both_games():
    rows = play_pair({"flips": 2, "seed": 99, "pair": 0, "battle_seed": 1000,
                      "bots": ("greedy", "greedy"), "names": ("GreedyA", "GreedyB")})
    assert len(rows) == 2 and not any(r["error"] for r in rows), rows
    assert [r["assignment"]["swap"] for r in rows] == [0, 1]
    assert rows[0]["assignment"]["changed"] == rows[1]["assignment"]["changed"]


# ---------------------------------------------------------------- Metamon's parser on changed rules
def _battle_class():
    metamon_battle = pytest.importorskip("metamon.env.metamon_battle")
    found = [c for _, c in inspect.getmembers(metamon_battle, inspect.isclass)
             if c.__module__ == metamon_battle.__name__
             and hasattr(c, "parse_message") and hasattr(c, "parse_request")]
    if not found:
        pytest.skip("no battle class with parse_message/parse_request in metamon.env.metamon_battle")
    return found[0]


def _client(cls, tag, side):
    try:
        return cls(battle_tag=tag, username=NAMES[side], logger=logging.getLogger("bridge-test"),
                   gen=3, save_replays=False)
    except TypeError as exc:
        pytest.skip(f"{cls.__name__}{inspect.signature(cls)} takes other arguments: {exc}")


def _feed(client, lines, failures, where):
    for line in lines:
        parts = line.split("|")
        if len(parts) < 2 or parts[1] in SKIP:
            continue
        try:
            client.parse_message(parts)
        except Exception as exc:
            failures.append(f"{where}: {line!r} -> {type(exc).__name__}: {exc}")


@pytest.mark.parametrize("flips", ["1", "2", "4", "all"])
def test_metamon_parser_accepts_random_rule_streams(flips):
    from battle_bot.search import base_action
    from bridge.engine_battle import EngineBattle
    from bridge.server import FORMATS
    cls, fmt = _battle_class(), FORMATS["gen3ou"]
    sweep = RuleSweep(flips=flips, seed=7_770_900)
    rng, failures, steps, rules_seen = random.Random(11), [], 0, set()
    for n in range(12):
        battle, assignment = sweep.build(n // 2, n % 2, battle_seed=7_790_900 + n)
        rules_seen.update(assignment["changed"])
        eb = EngineBattle(battle)
        eb.set_usernames(NAMES)
        tag = f"battle-gen3ou-k{flips}-{n}"
        clients = [_client(cls, tag, s) for s in (0, 1)]
        header = ["|init|battle", f"|title|{NAMES[0]} vs. {NAMES[1]}", f"|j|☆{NAMES[0]}", f"|j|☆{NAMES[1]}",
                  "|gametype|singles", f"|player|p1|{NAMES[0]}|1|", f"|player|p2|{NAMES[1]}|1|",
                  "|gen|3", f"|tier|{fmt.name}", *[f"|rule|{r}" for r in fmt.rules], "|", "|t:|0",
                  f"|teamsize|p1|{eb.sizes[0]}", f"|teamsize|p2|{eb.sizes[1]}"]
        where = f"{tag} {assignment['changed']}"
        for s in (0, 1):
            _feed(clients[s], header + eb.updates(s), failures, f"{where} p{s + 1} start")
        for step in range(400):
            if eb.ended:
                break
            choices = {}
            for s in (0, 1):
                req = eb.request(s)
                if req is None:
                    continue
                req["side"]["name"] = NAMES[s]
                req["rqid"] = 2 * step + s + 2
                try:
                    clients[s].parse_request(req)
                except Exception as exc:
                    failures.append(f"{where} p{s + 1} request {step}: {type(exc).__name__}: {exc}")
                if req.get("wait"):
                    continue
                legal = eb.views[s]._last[0].actions
                a = rng.choice(legal) if rng.random() < 0.3 else base_action(battle, s, "greedy", rng)
                if a is not None:
                    choices[s] = eb.views[s].choice_for(a)
            eb.commit(choices)
            steps += 1
            for s in (0, 1):
                _feed(clients[s], ["|", "|t:|0", *eb.updates(s)], failures, f"{where} p{s + 1} step {step}")
    assert steps > 50
    assert flips == "1" or len(rules_seen) >= 4, rules_seen
    assert not failures, f"{len(failures)} lines rejected; first ones:\n" + "\n".join(failures[:8])