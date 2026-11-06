"""battle_bot.search / search_eval: rollout search (the training-time teacher). Runs without PyTorch."""

import random
from dataclasses import replace

from engine import Battle, Dex, Rules, observe, random_team
from engine.observe import public_move_id

from battle_bot.determinize import determinize
from battle_bot.search import SearchConfig, leaf_value, rollout, search, search_action, softmax
from battle_bot.search_eval import play_game

FAST = SearchConfig(rollouts=2, depth=2, candidates=2)


def _battle(seed=1):
    rules = Rules(preset="gen3_ou")
    dex = Dex.load(rules.gen, rules.chart)
    rng = random.Random(seed)
    b = Battle(dex, random_team(dex, rng=rng, rules=rules), random_team(dex, rng=rng, rules=rules), seed=seed, rules=rules)
    b.start()
    return b


def test_leaf_value_is_zero_at_full_health_and_bounded():
    b = _battle()
    assert leaf_value(b, 0) == 0.0 and leaf_value(b, 1) == 0.0
    b.sides[1].team[0].hp = 0
    assert -1.0 <= leaf_value(b, 0) <= 1.0 and leaf_value(b, 0) == -leaf_value(b, 1)


def test_search_gives_a_distribution_and_leaves_the_battle_untouched():
    b = _battle(2)
    before = repr(observe(b, 0)) + repr(observe(b, 1))
    res = search(b, 0, FAST, seed=5)
    assert repr(observe(b, 0)) + repr(observe(b, 1)) == before          # only copies were played
    assert res is not None and 1 <= len(res.actions) <= 2 and len(res.q) == len(res.actions)
    assert abs(sum(res.probs) - 1.0) < 1e-9 and all(-1.0 <= q <= 1.0 for q in res.q)
    assert res.best in res.actions and res.best in b.request(0).actions
    assert search(b, 0, FAST, seed=5).q == res.q                        # same seed, same values


def test_rollout_uses_common_seeds_and_the_own_policy_hook():
    b = _battle(3)
    a = b.request(0).actions[0]
    assert rollout(b, 0, a, None, 11, FAST) == rollout(b, 0, a, None, 11, FAST)
    calls = []

    def first_legal(battle, side):
        calls.append(side)
        return battle.request(side).actions[0]
    search(b, 0, FAST, seed=1, own_policy=first_legal)
    assert calls and set(calls) == {0}                                  # only our side's continuation


def test_softmax_and_single_action_fallback():
    assert softmax([0.0, 0.0], 0.05) == [0.5, 0.5]
    assert softmax([1.0, 0.0], 0.05)[0] > 0.99
    b = _battle(4)
    action, res = search_action(b, 0, FAST, seed=1)
    assert action in b.request(0).actions


def test_search_vs_greedy_game_runs():
    winner, side, searched = play_game((7, 1, {"rollouts": 1, "depth": 1, "candidates": 2}, "gen3_ou"))
    assert winner in (0, 1, None) and side == 1 and searched > 0


def test_search_eval_records_every_game_for_paired_comparisons():
    from battle_bot.search_eval import run
    res = run(2, SearchConfig(rollouts=1, depth=1, candidates=2), workers=1, seed=40, preset="gen3_ou")
    assert [(g["seed"], g["side"]) for g in res["per_game"]] == [(40, 0), (40, 1)]   # one team pair, both sides
    assert all(g["score"] in (0.0, 0.5, 1.0) for g in res["per_game"])
    assert sum(g["score"] == 1.0 for g in res["per_game"]) == res["wins"] and res["seed"] == 40


def test_random_rules_share_draws_rules_per_game_and_keeps_the_pair_together():
    from battle_bot.search_eval import game_rules, run, setup_game
    assert game_rules("gen3_ou", 0.0, 5).preset == "gen3_ou"                   # share 0: always the preset
    sampled = [game_rules("gen3_ou", 1.0, s).values for s in range(6)]
    assert any(v != sampled[0] for v in sampled[1:])                           # share 1: the rules vary per game
    for s in range(6):                                                         # ... but not within a team pair
        assert game_rules("gen3_ou", 1.0, s).values == game_rules("gen3_ou", 1.0, s).values
    assert not any(game_rules("gen3_ou", 1.0, s)["bag_items"] for s in range(20))   # as in the networks' data
    rules, dex, teams = setup_game("gen3_ou", 1.0, 3)
    assert dex.gen == rules.gen and len(teams) == 2 and all(1 <= len(t) <= rules["team_size"] for t in teams)
    res = run(2, SearchConfig(rollouts=1, depth=1, candidates=2), workers=1, seed=41, preset="gen3_ou",
              random_rules_share=1.0)
    assert res["games"] == 2 and res["random_rules_share"] == 1.0


def _midgame(seed=5, steps=6, rules=None):
    from heuristics.bots import GreedyBot
    rules = rules or Rules(preset="gen3_ou")
    dex = Dex.load(rules.gen, rules.chart)
    rng = random.Random(seed)
    b = Battle(dex, random_team(dex, rng=rng, rules=rules), random_team(dex, rng=rng, rules=rules), seed=seed, rules=rules)
    b.start()
    bots = {s: GreedyBot(seed=s) for s in (0, 1)}
    for x in bots.values():
        x.team(dex, rules)
    for _ in range(steps):
        if b.ended:
            break
        b.step({s: bots[s].choose(observe(b, s), b.request(s)) for s in (0, 1)
                if b.request(s).kind not in ("wait", "end")})
    return b


def _team(battle, side):
    return [(p.set.species, sorted(m.id for m in p.moves), p.item, p.ability) for p in battle.sides[side].team]


def test_determinized_world_looks_the_same_from_our_side_and_leaves_the_real_one_alone():
    b = _midgame()
    view, real = observe(b, 0), _team(b, 1)
    worlds = [determinize(b, 0, random.Random(k)) for k in range(4)]
    for w in worlds:                                                       # consistent with what we have seen
        wv = observe(w, 0)                                                 # (HP % within one HP point)
        for e, f in zip(view["opp"]["team"], wv["opp"]["team"]):
            assert abs(e.get("hpPct", 0) - f.get("hpPct", 0)) <= 1.0
            e2, f2 = dict(e), dict(f)
            e2.pop("hpPct", None), f2.pop("hpPct", None)
            assert e2 == f2
        assert {k: v for k, v in wv.items() if k != "opp"} == {k: v for k, v in view.items() if k != "opp"}
    assert _team(b, 1) == real and _team(worlds[0], 0) == _team(b, 0)     # real battle and our own team untouched
    assert any(_team(w, 1) != real for w in worlds)                       # hidden parts were re-drawn
    for w in worlds:                                                       # what was seen is kept
        for p, q in zip(b.sides[1].team, w.sides[1].team):
            if p.revealed:                                     # moves as we saw them (Hidden Power without its type)
                seen = {public_move_id(b.dex, m) for m in p.revealed_moves}
                assert q.set.species == p.set.species and seen <= {public_move_id(w.dex, m.id) for m in q.moves}
                assert q.status == p.status and (q.hp == 0) == (p.hp == 0)
    revealed = [i for i, p in enumerate(b.sides[1].team) if p.revealed]
    assert any(w.sides[1].team[i].stats != b.sides[1].team[i].stats for w in worlds for i in revealed)  # spreads too


def test_open_team_sheet_keeps_the_species():
    from helpers import make_rules
    b = _midgame(rules=make_rules("gen3_ou", {"open_info": ["pokemon"]}))
    w = determinize(b, 0, random.Random(1))
    assert [p.set.species for p in w.sides[1].team] == [p.set.species for p in b.sides[1].team]


def test_min_gap_keeps_the_default_and_fair_and_privileged_both_run():
    b = _midgame(steps=4)
    sure = search(b, 0, SearchConfig(rollouts=2, depth=2, candidates=3, min_gap=9.0), seed=3)
    assert sure.best == sure.default == sure.actions[0]                    # never beaten by 9: keep Greedy's choice
    for fair in (True, False):
        res = search(b, 0, SearchConfig(rollouts=2, depth=2, candidates=2, fair=fair), seed=3)
        assert res.best in res.actions and res.value == res.q[res.actions.index(res.best)]


def test_min_z_scales_the_bar_to_the_rollout_noise():
    b = _midgame(steps=4)
    cfg = SearchConfig(rollouts=4, depth=2, candidates=3, skip_gap=0, stop_z=0)
    loose = search(b, 0, cfg, seed=7)
    assert len(loose.se) == len(loose.q)                                   # one standard error per candidate
    assert loose.se[loose.actions.index(loose.default)] == 0.0             # the default against itself
    strict = search(b, 0, replace(cfg, min_z=50.0), seed=7)
    assert strict.q == loose.q                                             # same seeds: the same rollouts
    assert strict.best == strict.default                                   # no gain is 50 standard errors
    assert search(b, 0, replace(cfg, min_z=0.0), seed=7).best == loose.best


def test_speedups_early_stop_skip_and_turn_cap():
    b = _midgame(steps=4)
    hopeless = search(b, 0, SearchConfig(rollouts=16, batch=4, depth=2, min_gap=9.0, skip_gap=0), seed=2)
    assert hopeless.rollouts == 4 and hopeless.best == hopeless.default        # stopped after the first round
    full = search(b, 0, SearchConfig(rollouts=8, batch=4, depth=2, stop_z=0, skip_gap=0), seed=2)
    assert full.rollouts == 8                                                   # stop_z = 0: every rollout
    skip = search(b, 0, SearchConfig(rollouts=8, depth=2, skip_gap=1e-9, skip_rollouts=2), seed=2)
    assert skip.skipped == (len(skip.actions) == 1) and skip.best == skip.default
    if skip.skipped:
        assert skip.rollouts == 2 and -1.0 <= skip.value <= 1.0
    b.turn = 500
    assert search(b, 0, SearchConfig(max_turn=100), seed=2) is None             # stalled game: no search
