"""Heuristic baseline bots: scoring sanity, forced decisions, no hidden-info access, full games."""

import random

import pytest

from engine import Action, Battle, Request, Rules, observe, random_team
from heuristics import GreedyBot, MaxDamageBot, pick, score_action
from heuristics.score import estimate_foe_hp, estimate_foe_stat, expected_damage, matchup

from conftest import make_battle, mk


def obs_and_request(b, side=0):
    return observe(b, side), b.request(side)


def move_action(request, move_id):
    return next(a for a in request.actions if a.kind == "move" and a.move_id == move_id)


# --------------------------------------------------------------------------- estimates
def test_foe_stat_estimate_uses_species_base_stats(dex):
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam"])], [mk(dex, "tyranitar", ["rockslide"])])
    foe = observe(b, 0)["opp"]["team"][0]
    # Level 100, 31 IV, 0 EV, neutral nature: base 110 Def -> 256 ; base 100 HP -> 341
    assert estimate_foe_stat(foe, "def", dex) == 256
    assert estimate_foe_stat(foe, "hp", dex) == 341
    assert estimate_foe_hp(foe, dex) == 341                     # full HP at the start


def test_hidden_foe_has_no_estimate(dex):
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam"])],
                    [mk(dex, "tyranitar", ["rockslide"]), mk(dex, "gengar", ["thunderbolt"])])
    bench = next(p for p in observe(b, 0)["opp"]["team"] if not p["revealed"])
    assert estimate_foe_stat(bench, "def", dex) is None
    assert estimate_foe_hp(bench, dex) is None


# --------------------------------------------------------------------------- damage / type logic
def test_super_effective_scores_above_resisted(dex):
    # Swampert (Water/Ground) vs Tyranitar (Rock/Dark): Earthquake is SE, Ice Beam neutral, Surf SE
    b = make_battle(dex, [mk(dex, "swampert", ["earthquake", "icebeam", "surf"])], [mk(dex, "tyranitar", ["rockslide"])])
    obs, req = obs_and_request(b)
    eq = expected_damage(obs, obs["me"]["team"][0]["moves"][0], dex)
    ib = expected_damage(obs, obs["me"]["team"][0]["moves"][1], dex)
    assert eq > ib > 0


def test_immune_move_is_never_picked_when_alternatives_exist(dex):
    # Earthquake into Gengar (Levitate is an ability, but Flying-type Skarmory is a type immunity)
    b = make_battle(dex, [mk(dex, "swampert", ["earthquake", "surf"])], [mk(dex, "skarmory", ["spikes"])])
    obs, req = obs_and_request(b)
    eq = expected_damage(obs, obs["me"]["team"][0]["moves"][0], dex)
    assert eq == float("-inf")
    for mode in ("maxdamage", "greedy"):
        chosen = pick(obs, req, dex, mode=mode, rng=random.Random(0))
        assert chosen.kind == "move" and chosen.move_id == "surf"


def test_matchup_prefers_our_advantage(dex):
    assert matchup(["Water"], ["Fire"], dex) > 0
    assert matchup(["Fire"], ["Water"], dex) < 0
    assert matchup([], ["Water"], dex) == 0.0


def test_maxdamage_never_switches_on_a_normal_turn(dex):
    # Bad matchup on purpose: Charizard's Fire moves vs Swampert; a Grass switch is available
    b = make_battle(dex, [mk(dex, "charizard", ["flamethrower"]), mk(dex, "celebi", ["gigadrain"])],
                    [mk(dex, "swampert", ["surf"])])
    obs, req = obs_and_request(b)
    assert req.can_switch
    chosen = pick(obs, req, dex, mode="maxdamage", rng=random.Random(0))
    assert chosen.kind == "move"


def test_greedy_switches_out_of_a_bad_matchup(dex):
    b = make_battle(dex, [mk(dex, "charizard", ["flamethrower"]), mk(dex, "celebi", ["gigadrain"])],
                    [mk(dex, "swampert", ["surf"])])
    obs, req = obs_and_request(b)
    chosen = pick(obs, req, dex, mode="greedy", rng=random.Random(0))
    assert chosen == Action.switch(1)


def test_greedy_does_not_focus_punch_an_awake_attacker(dex):
    # Focus Punch fails when hit first; a healthy attacking foe will hit us every turn.
    b = make_battle(dex, [mk(dex, "tyranitar", ["focuspunch", "rockslide"])], [mk(dex, "tyranitar", ["earthquake"])])
    obs, req = obs_and_request(b)
    chosen = pick(obs, req, dex, mode="greedy", rng=random.Random(0))
    assert chosen.kind == "move" and chosen.move_id == "rockslide"


def test_random_sets_always_carry_an_attack(dex):
    for preset in ("gen3_ou", "gen2_ou"):
        rules = Rules(preset=preset)
        d = __import__("engine").Dex.load(rules.gen, rules.chart)
        rng = random.Random(3)
        for _ in range(40):
            for p in random_team(d, rng=rng, rules=rules):
                assert any(d.moves[m].category != "Status" and (d.moves[m].base_power > 0 or d.moves[m].damage)
                           for m in p.moves), (preset, p.species, p.moves)


def test_greedy_takes_a_clean_ko_instead_of_switching(dex):
    # Faster OHKO should beat pivoting to a 'better type' sitting on the bench.
    b = make_battle(dex, [mk(dex, "jolteon", ["thunderbolt"]), mk(dex, "vaporeon", ["surf"])],
                    [mk(dex, "gyarados", ["earthquake"])])
    obs, req = obs_and_request(b)
    chosen = pick(obs, req, dex, mode="greedy", rng=random.Random(0))
    assert chosen.kind == "move" and chosen.move_id == "thunderbolt"


# --------------------------------------------------------------------------- forced decisions
def test_forced_replacement_picks_a_living_bench_pokemon(dex):
    b = make_battle(dex, [mk(dex, "snorlax", ["selfdestruct"]), mk(dex, "blissey", ["softboiled"]), mk(dex, "swampert", ["surf"])],
                    [mk(dex, "skarmory", ["protect"])])
    b.step({0: move_action(b.request(0), "selfdestruct"), 1: move_action(b.request(1), "protect")})
    req = b.request(0)
    assert req.kind == "switch"
    for mode in ("maxdamage", "greedy"):
        chosen = pick(observe(b, 0), req, dex, mode=mode, rng=random.Random(0))
        assert chosen in req.actions and chosen.kind == "switch"


def test_team_preview_choice_is_legal(dex):
    r = Rules(values={"team_preview": True})
    b = Battle(dex, [mk(dex, "snorlax", ["bodyslam"]), mk(dex, "blissey", ["softboiled"])],
               [mk(dex, "swampert", ["surf"]), mk(dex, "gengar", ["thunderbolt"])], seed=1, rules=r)
    b.start()
    req = b.request(0)
    assert req.kind == "preview"
    for mode in ("maxdamage", "greedy"):
        assert pick(observe(b, 0), req, dex, mode=mode, rng=random.Random(0)) in req.actions


def test_recharge_is_accepted(dex):
    obs = {"me": {"team": []}, "opp": {"team": []}}
    req = Request("move", (Action.recharge(),))
    assert pick(obs, req, dex) == Action.recharge()


# --------------------------------------------------------------------------- protocol / no peeking
def test_bot_requires_team_before_choose(dex):
    bot = MaxDamageBot(seed=0)
    with pytest.raises(RuntimeError):
        bot.choose({"me": {"team": []}, "opp": {"team": []}}, Request("move", (Action.struggle(),)))


def test_score_functions_only_take_observations(dex):
    """The scorer must work from ``observe()`` output alone — passing a Battle is a bug."""
    b = make_battle(dex, [mk(dex, "swampert", ["surf"])], [mk(dex, "tyranitar", ["rockslide"])])
    obs, req = obs_and_request(b)
    assert isinstance(obs, dict) and "me" in obs and "opp" in obs
    for a in req.actions:
        assert isinstance(score_action(obs, a, req, dex, "greedy"), float)
    foe = obs["opp"]["team"][0]
    assert "stats" not in foe and "hp" not in foe        # only hpPct is public
    assert "rules" in obs and "crit_rule" in obs["rules"]


@pytest.mark.parametrize("bot_cls", [MaxDamageBot, GreedyBot])
@pytest.mark.parametrize("preset", ["gen3_ou", "gen2_ou", "gen1_ou"])
def test_bot_finishes_games_under_every_generation(bot_cls, preset):
    from engine import Dex
    rules = Rules(preset=preset)
    dex = Dex.load(rules.gen, rules.chart)
    for seed in range(3):
        bots = [bot_cls(seed=seed), bot_cls(seed=seed + 100)]
        teams = [bots[0].team(dex, rules), bots[1].team(dex, rules)]
        b = Battle(dex, teams[0], teams[1], seed=seed, rules=rules)
        b.start()
        turns = 0
        while not b.ended and turns < 2000:
            choices = {}
            for side in (0, 1):
                req = b.request(side)
                if req.kind not in ("wait", "end"):
                    a = bots[side].choose(observe(b, side), req)
                    assert a in req.actions
                    choices[side] = a
            b.step(choices)
            turns += 1
        assert b.ended, f"{bot_cls.id} did not finish under {preset} (seed {seed})"


def test_bot_finishes_games_under_sampled_rules():
    from engine import Dex
    rng = random.Random(7)
    for seed in range(4):
        rules = Rules.sample(rng)
        dex = Dex.load(rules.gen, rules.chart)
        bots = [GreedyBot(seed=seed), MaxDamageBot(seed=seed + 50)]
        teams = [bots[0].team(dex, rules), bots[1].team(dex, rules)]
        b = Battle(dex, teams[0], teams[1], seed=seed, rules=rules)
        b.start()
        turns = 0
        while not b.ended and turns < 2000:
            choices = {}
            for side in (0, 1):
                req = b.request(side)
                if req.kind not in ("wait", "end"):
                    a = bots[side].choose(observe(b, side), req)
                    assert a in req.actions
                    choices[side] = a
            b.step(choices)
            turns += 1
        assert b.ended, f"did not finish under {rules.summary()} (seed {seed})"


def test_lobby_lists_heuristic_bots():
    flask = pytest.importorskip("flask")  # noqa: F841
    from web import server
    ids = {b["id"] for b in server.bot_catalog()}
    assert {"random", "maxdamage", "greedy", "search", "search_trained"} <= ids and "trained" not in ids
    assert all(b["available"] for b in server.bot_catalog() if b["id"] in ("maxdamage", "greedy", "search"))


@pytest.mark.parametrize("gen, preset, attacker, move, defender", [
    (2, "gen2_ou", "dragonite", "icebeam", "meganium"),
    (1, "gen1_ou", "tauros", "bodyslam", "chansey"),
    (1, "gen1_ou", "starmie", "psychic", "exeggutor"),
])
def test_heuristic_damage_uses_the_generation_formula(gen, preset, attacker, move, defender):
    # the bots' public-information estimate follows the rules' damage formula (here: max DVs on both sides,
    # so the pre-roll estimate equals the engine's non-random damage)
    from conftest import make_battle, mk
    from engine import Dex, Rules, observe
    from engine.battle import ActiveMove
    from heuristics.score import _move_info, _pre_roll_damage
    d = Dex.load(gen)
    b = make_battle(d, [mk(d, attacker, [move])], [mk(d, defender, ["rest"])], rules=Rules(preset=preset))
    obs = observe(b, 0)
    pre = _pre_roll_damage(obs, obs["me"]["team"][0], obs["opp"]["team"][0], _move_info(d, None, move), d,
                           attacker_is_foe=False)
    eng = b._old_damage(b.sides[0].active, b.sides[1].active, ActiveMove(d.move(move)), d.move(move).base_power,
                        False, variance=False)
    assert pre == eng
