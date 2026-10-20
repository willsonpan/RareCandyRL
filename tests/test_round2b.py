"""Round 2b: set inference in the guessed worlds (B1), opponent model v5 flags (C1), metagame team selection (C4a)."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("engine")
torch = pytest.importorskip("torch")

from battle_bot.determinize import determinize                                       # noqa: E402
from battle_bot.search import config_from_spec, infer_beliefs, search_action          # noqa: E402
from bridge.rule_sweep import RuleSweep                                               # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INFER = ROOT / "checkpoints" / "infer_v1.pt"
META = Path(os.environ.get("METAMON_CACHE_DIR", Path.home() / "metamon_cache")) / "teams" / "paper_replays_rc" / "gen3ou"


def _battle(p: int = 0, flips: str = "0"):
    battle, _ = RuleSweep(flips, 9_400_000).build(p, 0, battle_seed=9_499_000 + p, max_turns=1000)
    return battle


def test_beliefs_drive_the_guessed_moves_and_item():
    b = _battle(0)
    lead = next(p for p in b.sides[1].team if p.revealed)
    sp = lead.species
    move = next(m for m in sorted(sp.learnset_pool) if m in b.dex.moves and b.dex.moves[m].base_id != "hiddenpower"
                and m not in {ms.id for ms in lead.moves})
    item = next(i for i in sorted(b.dex.items) if i)
    w = determinize(b, 0, random.Random(3), beliefs={lead.position: {"moves": {move: 1.0}, "items": {item: 1.0}}})
    guessed = w.sides[1].team[lead.position]
    assert move in {ms.id for ms in guessed.moves}
    if b.rules["held_items"] and not lead.revealed_item:
        assert guessed.item == item


def test_no_beliefs_is_unchanged():
    b = _battle(1)
    w1, w2 = determinize(b, 0, random.Random(5)), determinize(b, 0, random.Random(5), beliefs=None)
    assert [p.set.species for p in w1.sides[1].team] == [p.set.species for p in w2.sides[1].team]
    assert [[m.id for m in p.moves] for p in w1.sides[1].team] == [[m.id for m in p.moves] for p in w2.sides[1].team]


@pytest.mark.skipif(not INFER.exists(), reason="checkpoints/infer_v1.pt not found")
def test_inference_beliefs_and_search():
    b = _battle(2)
    bel = infer_beliefs(b, 0, str(INFER))
    assert bel is not None
    cfg = config_from_spec(f"fast@infer_path={INFER}")
    action, _ = search_action(b, 0, cfg, seed=3)
    assert action in b.request(0).actions


def test_flags_helpers_and_network():
    from battle_bot.opp_model import FLAG_K, compute_flags, flags_array, new_net
    from battle_bot import adaptive
    assert adaptive.FLAG_K == FLAG_K
    a = flags_array([(1, 0), (0, 1)])
    assert a.shape == (FLAG_K, 3) and a[-1].tolist() == [1, 0, 1] and a[-2].tolist() == [1, 1, 0] and a[0, 0] == 0
    data = {"game": np.array(["g1", "g1", "g2", "g1"]), "label": np.array([0, 1, 2, 3]),
            "greedy": np.array([0, 0, 2, 3]), "maxdamage": np.array([1, 1, 1, 1])}
    f = compute_flags(data)
    assert f[0].sum() == 0 and f[1, -1].tolist() == [1, 1, 0] and f[3, -1].tolist() == [1, 0, 1] and f[2].sum() == 0
    net = new_net(d=16, e=4, dropout=0.0, hints=False, flags=True)
    net.eval()
    from battle_bot.state_features import GLOB_DIM, MON_DIM, N_IDS, N_SLOTS
    from battle_bot.opp_record import HIST
    args = (torch.rand(2, 12, MON_DIM), torch.zeros(2, 12, N_IDS, dtype=torch.long), torch.rand(2, GLOB_DIM),
            torch.zeros(2, HIST, 3, dtype=torch.long), torch.ones(2, N_SLOTS, dtype=torch.bool), None)
    with torch.no_grad():
        assert not torch.allclose(net(*args, torch.zeros(2, FLAG_K, 3)), net(*args, torch.ones(2, FLAG_K, 3)))


def test_adaptive_bot_tracks_flags_with_a_v5_model(tmp_path):
    from battle_bot.adaptive import AdaptiveBot, parse_spec
    from battle_bot.h2h import make_bot
    from battle_bot.opp_model import new_net, save_model
    path = str(tmp_path / "v5.pt")
    save_model(new_net(d=16, e=4, dropout=0.0, hints=False, flags=True), path)
    acfg, scfg = parse_spec(f"adaptive@model={path},belief_worlds=2:fast")
    bot = AdaptiveBot(acfg, scfg, seed=1)
    assert bot.flags_on
    b = _battle(3)
    other = make_bot("greedy", b.dex, b.rules, 5)
    for step in range(60):
        if b.ended:
            break
        choice = {}
        a0 = bot(b, 0, step)
        if a0 is not None:
            assert a0 in b.request(0).actions
            choice[0] = a0
        a1 = other(b, 1, step)
        if a1 is not None:
            choice[1] = a1
        b.step(choice)
    assert bot.updates >= 3 and len(bot.opp_flags) == min(bot.updates, 12)
    assert sum(g for g, _ in bot.opp_flags) >= 1                           # Greedy's moves are flagged as Greedy's


@pytest.mark.skipif(not list(META.glob("*.gen3ou_team")), reason="paper_replays_rc gen3ou teams not found")
@pytest.mark.parametrize("flips", ["0", "all"])
def test_meta_pool_is_legal(flips):
    from bridge.rule_sweep import meta_pool
    from engine.team import validate_team
    rules, _, dex, _, _ = RuleSweep(flips, 9_400_000).draw(1)
    pool = meta_pool("paper_replays_rc", dex, rules)
    assert len(pool) >= 8
    for team in pool[:10]:
        validate_team(dex, team, rules)


def test_select_team_against_given_opponents():
    from heuristics.select import ModelSelector
    if not ModelSelector.available:
        pytest.skip("team model unavailable")
    from battle_bot.team_select import load_net, select_team
    from engine.team import random_team, validate_team
    rules, _, dex, _, _ = RuleSweep("0", 9_400_000).draw(2)
    rng = random.Random(0)
    opps = [random_team(dex, rng=rng, rules=rules) for _ in range(8)]
    team, info = select_team(dex, rules, load_net(str(ModelSelector.checkpoint_path())), rng, opponents=opps,
                             n_candidates=16, rounds=2)
    validate_team(dex, team, rules)
    assert info["metagame"] and info["opponents"] == 8