"""Phase A: depth convention, search specs, batched V leaves, cost counters, cheaper encoders, the engine action log,
guesses written into earlier positions, the opponent filter, and the new QBench / search_eval / oracle options."""

import json
import random
from dataclasses import replace

import numpy as np
import pytest

from engine import Battle, Dex, Rules, observe, random_team

from battle_bot.costs import since, snapshot
from battle_bot.determinize import apply_hidden, determinize, draw_hidden
from battle_bot.mech import MECH_BENCH_START, MECH_DIM
from battle_bot.oracle import oracle_q
from battle_bot.particles import OpponentFilter
from battle_bot.search import SearchConfig, base_action, config_from_spec, play_out, search
from battle_bot.state_features import encode_state

FAST = SearchConfig(rollouts=2, depth=1, candidates=2, skip_gap=0, stop_z=0)


def _game(seed=11, steps=14):
    """A Greedy-vs-Greedy game played ``steps`` steps: the battle and its positions where both sides chose."""
    rules = Rules(preset="gen3_ou")
    dex = Dex.load(rules.gen, rules.chart)
    rng = random.Random(seed)
    b = Battle(dex, random_team(dex, rng=rng, rules=rules), random_team(dex, rng=rng, rules=rules), seed=seed,
               rules=rules, log=False)
    b.start()
    history, srng = [], random.Random(seed)
    for _ in range(steps):
        if b.ended:
            break
        if b.phase == "move":
            history.append(b.clone())
        b.step({s: a for s in (0, 1) if (a := base_action(b, s, "greedy", srng)) is not None})
    return b, history


def _choice(seed=11, steps=6):
    """A position where side 0 has a real choice."""
    b, _ = _game(seed, steps)
    srng = random.Random(0)
    while not b.ended and (b.request(0).kind in ("wait", "end") or len(b.request(0).actions) < 2):
        b.step({s: a for s in (0, 1) if (a := base_action(b, s, "greedy", srng)) is not None})
    assert not b.ended
    return b


def _team(battle, side):
    return [(p.set.species, [m.id for m in p.moves], p.item, p.ability, tuple(sorted(p.stats.items())), p.hp)
            for p in battle.sides[side].team]


def test_spec_names():
    c = config_from_spec("sharp_d1@min_gap=0.01,rollouts=4:checkpoints/x.pt")
    assert (c.depth, c.min_gap, c.rollouts, c.candidates, c.vq_path, c.fair) == (1, 0.01, 4, 6, "checkpoints/x.pt", True)
    assert config_from_spec("sharp+priv").fair is False
    assert config_from_spec("sharp") == config_from_spec("sharp@")
    assert config_from_spec("sharp@pf_particles=16").pf_particles == 16
    for bad in ("nope", "sharp@bogus=1", "sharp@rollouts"):
        with pytest.raises(ValueError):
            config_from_spec(bad)


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_a_rollout_plays_depth_plus_one_engine_steps(depth):
    b = _choice()
    before = snapshot()
    end = play_out(b, 0, b.request(0).actions[0], None, 7, SearchConfig(depth=depth))
    assert since(before).get("step", 0) == depth + 1 or end.ended


def test_search_counts_its_work_and_is_repeatable():
    b = _choice()
    before = snapshot()
    res = search(b, 0, FAST, seed=3)
    used = since(before)
    assert used.get("world") == FAST.rollouts and used.get("step", 0) >= FAST.rollouts * len(res.actions)
    assert search(b, 0, FAST, seed=3).q == res.q


def test_v_network_scores_rollout_ends_in_one_batch(tmp_path):
    pytest.importorskip("torch")
    from battle_bot.vq_net import VQNet
    path = tmp_path / "n.pt"
    VQNet().save(str(path))
    b = _choice()
    before = snapshot()
    res = search(b, 0, replace(FAST, vq_path=str(path)), seed=4)
    used = since(before)
    assert res.best in b.request(0).actions and all(-1.0 <= q <= 1.0 for q in res.q)
    assert used.get("vq_batch", 0) == 1 and 0 < used.get("encode", 0) <= FAST.rollouts * len(res.actions)


def test_cheaper_encoders_zero_exactly_their_part():
    b = _choice()
    _, _, full = encode_state(b, 0)
    _, _, nob = encode_state(b, 0, mech="nobench")
    _, _, none = encode_state(b, 0, mech="none")
    for base in (0, MECH_DIM):
        assert np.array_equal(nob[base:base + MECH_BENCH_START], full[base:base + MECH_BENCH_START])
        assert not nob[base + MECH_BENCH_START:base + MECH_DIM].any()
    assert not none[:2 * MECH_DIM].any()
    assert np.array_equal(none[2 * MECH_DIM:], full[2 * MECH_DIM:])
    assert np.array_equal(nob[2 * MECH_DIM:], full[2 * MECH_DIM:])


def test_network_ignores_the_part_it_drops(tmp_path):
    torch = pytest.importorskip("torch")
    from battle_bot.state_features import GLOB_DIM, MON_DIM, N_IDS
    from battle_bot.vq_net import VQNet
    net = VQNet(mech="none").eval()
    num, ids = torch.zeros(2, 12, MON_DIM), torch.zeros(2, 12, N_IDS, dtype=torch.long)
    glob = torch.zeros(2, GLOB_DIM)
    glob2 = glob.clone()
    glob2[:, :2 * MECH_DIM] = 1.0
    assert torch.allclose(net(num, ids, glob)[0], net(num, ids, glob2)[0])
    net.save(str(tmp_path / "m.pt"))
    assert VQNet.load(str(tmp_path / "m.pt")).mech == "none"


def test_action_log_records_executed_actions():
    sides_with_moves = set()
    for seed in range(11, 16):
        b, _ = _game(seed=seed, steps=10)
        sides_with_moves |= {e[2] for e in b.action_log if e[0] == "move"}
        for kind, turn, side, val in b.action_log:
            assert kind in ("move", "switch") and 1 <= turn <= b.turn and side in (0, 1)
            if kind == "move":
                assert val == "struggle" or any(ms.id == val for p in b.sides[side].team for ms in p.moves)
            else:
                assert 0 <= val < len(b.sides[side].team)
    assert sides_with_moves == {0, 1}, "executed moves are not being logged for both sides"


def test_guess_matches_determinize_and_fits_earlier_positions():
    b, history = _game(steps=10)
    for k in range(3):
        assert _team(determinize(b, 0, random.Random(k)), 1) == \
            _team(apply_hidden(b.clone(), 0, draw_hidden(b, 0, random.Random(k))), 1)
    guess = draw_hidden(b, 0, random.Random(9))
    now = apply_hidden(b.clone(), 0, guess)
    for h in history:
        past = apply_hidden(h.clone(), 0, guess)
        assert [p.set.species for p in past.sides[1].team] == [p.set.species for p in now.sides[1].team]
        assert observe(past, 0)["me"] == observe(h, 0)["me"]
    assert _team(b, 1) == _team(_game(steps=10)[0], 1)          # the real battle was not touched


def test_the_true_team_explains_a_greedy_opponent():
    b, history = _game(steps=14)
    filt = OpponentFilter(0, particles=8, history=50, eps=0.05)
    for h in history:
        filt.add(h)
    ev = filt.evidence(b)
    assert ev
    truth = [None] * len(b.sides[1].team)                        # keep every real Pokemon
    like = [filt.likelihood(p, e, truth) for p, e in ev]
    assert sum(x > 0.3 for x in like) >= 0.8 * len(like)


def test_filter_gives_one_world_per_seed():
    b, history = _game(steps=14)
    filt = OpponentFilter(0, particles=12, history=6)
    for h in history:
        filt.add(h)
    make = filt.worlds(b, [1, 2, 3, 4], random.Random(0))
    assert make is not None and filt.last["evidence"] > 0 and filt.last["particles"] == 12
    w = make(3)
    assert w is not b and observe(w, 0)["me"] == observe(b, 0)["me"]


def test_without_evidence_the_filter_changes_nothing():
    b, _ = _game(steps=0)
    filt = OpponentFilter(0, 8)
    filt.add(b)
    assert search(b, 0, replace(FAST, pf_particles=8), seed=5, filt=filt).q == search(b, 0, FAST, seed=5).q


def test_oracle_keeps_every_rollout_and_lets_our_side_play_a_policy():
    b = _choice()
    calls = []

    def first_legal(battle, side):
        calls.append(side)
        return battle.request(side).actions[0]
    res = oracle_q(b, 0, rollouts=2, seed=1, max_steps=6, our_policy=first_legal)
    assert all(len(v) == 2 for v in res.values) and calls and set(calls) == {0}
    plain = oracle_q(b, 0, rollouts=2, seed=1, max_steps=6)
    assert [sum(v) / len(v) for v in plain.values] == pytest.approx(plain.q)


def test_qbench_new_procedures_and_costs(tmp_path):
    from battle_bot import qbench
    from test_qbench import _bench
    out, js = _bench(tmp_path), tmp_path / "qb.json"
    names = ["greedy", "hp3", "sharp_d1@rollouts=2", "fast@pf_particles=6,rollouts=2"]
    qbench.main(["--bench", str(out), "--procedures", *names, "--workers", "1", "--json", str(js),
                 "--compare", "hp3=greedy", "sharp_d1@rollouts=2=greedy"])
    r = json.loads(js.read_text())
    assert r["procedures"]["hp3"]["cost"]["step"] > 0 and r["procedures"]["greedy"]["cost"]["step"] == 0
    assert set(r["compare"]) == {"hp3=greedy", "sharp_d1@rollouts=2=greedy"}
    assert all(v >= 0 for pos in r["per_position"] for v in pos["regret"].values())


@pytest.mark.parametrize("opponent", ["maxdamage", "greedy_r1500", "search:fast@rollouts=1"])
def test_search_eval_plays_other_opponents(opponent):
    from battle_bot.search_eval import run
    res = run(2, SearchConfig(rollouts=1, depth=1, candidates=2), workers=1, seed=41, preset="gen3_ou",
              opponent=opponent)
    assert res["games"] == 2 and res["opponent"] == opponent


def test_search_eval_with_the_opponent_filter():
    from battle_bot.search_eval import run
    res = run(2, SearchConfig(rollouts=2, depth=1, candidates=2, pf_particles=4), workers=1, seed=42,
              preset="gen3_ou")
    assert res["games"] == 2


def test_filter_report_runs(capsys):
    from battle_bot import particles
    particles.main(["--games", "1", "--particles", "4", "--every", "2", "--random-rules-share", "0"])
    assert "posterior" in capsys.readouterr().out