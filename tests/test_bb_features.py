"""battle_bot step 1 - features.py (observation / rules / action encoding).

    python -m pytest tests/test_bb_features.py -v        (or: -m features)
"""

import pytest

torch = pytest.importorskip("torch")

from bb_helpers import RULE_SETS, decisions, needs  # noqa: E402
from engine import Rules  # noqa: E402

from battle_bot.features import OBS_DIM, ActionIndexer, build_features, encode_rules  # noqa: E402

pytestmark = pytest.mark.features


@pytest.mark.parametrize("preset, extra, bag", RULE_SETS)
def test_features_shapes_mask_and_round_trip(preset, extra, bag):
    n = 0
    indexer = None
    for _, _, obs, req, dex, rules in decisions(preset, extra, games=4):
        indexer = indexer or needs(ActionIndexer, dex, max_bag_item_kinds=bag)
        f = needs(build_features, obs, req, dex, indexer)
        assert f.obs_vec.dtype == torch.float32 and tuple(f.obs_vec.shape) == (OBS_DIM,)
        assert torch.isfinite(f.obs_vec).all()
        assert tuple(f.rules_vec.shape) == (Rules.vector_size(),)
        assert f.rules_vec.tolist() == pytest.approx(rules.vector())          # obs["rules"] decoded correctly
        assert f.action_mask.dtype == torch.bool and tuple(f.action_mask.shape) == (indexer.n_actions,)
        ids = [indexer.action_to_index(a) for a in req.actions]
        assert len(set(ids)) == len(ids)                                      # one logit per legal action
        assert int(f.action_mask.sum()) == len(ids)
        for a in req.actions:
            assert indexer.index_to_action(indexer.action_to_index(a), req) == a
        assert f.legal_actions == list(req.actions)
        n += 1
    assert n > 0


def test_action_layout_sizes(bb_dex):
    assert ActionIndexer(bb_dex).n_actions == 12                              # 4 moves, Struggle, recharge, 6 switches
    assert ActionIndexer(bb_dex, max_bag_item_kinds=5).n_actions == 12 + 5 * 6


def test_unknown_action_raises(bb_dex):
    from engine import Action
    with pytest.raises(ValueError):
        ActionIndexer(bb_dex).action_to_index(Action("item", 0, item_id="potion"))   # no bag slots in this layout


def test_encode_rules_accepts_rules_and_observation_dict():
    r = Rules(preset="gen1_ou")
    assert encode_rules(r).tolist() == pytest.approx(encode_rules(dict(r.values)).tolist())
    assert encode_rules(dict(r.values)).tolist() != pytest.approx(encode_rules(Rules()).tolist())


def test_layout_without_bag_slots_masks_bag_items_out(bb_dex):
    # a net built without bag-item actions playing under bag-item rules: items are simply never offered
    from engine import Action, Request
    indexer = ActionIndexer(bb_dex)
    req = Request("move", (Action.move(0), Action.move(1), Action("item", 0, item_id="potion"), Action.switch(2)))
    mask = indexer.build_mask(req)
    assert int(mask.sum()) == 3 and indexer.try_index(req.actions[2]) is None
    for a in (req.actions[0], req.actions[1], req.actions[3]):
        assert indexer.index_to_action(indexer.action_to_index(a), req) == a
    with_items = ActionIndexer(bb_dex, max_bag_item_kinds=99)
    assert int(with_items.build_mask(req).sum()) == 4


def test_mechanics_block_is_the_bounded_tail_of_the_observation_and_matches_tactical_view():
    from heuristics.score import tactical_view

    from battle_bot.features import MECH_DIM, STATE_DIM
    seen = 0
    for _, _, obs, req, dex, rules in decisions(games=3, seed=2):
        f = needs(build_features, obs, req, dex, ActionIndexer(dex), rules)
        tail = f.obs_vec[STATE_DIM - MECH_DIM:STATE_DIM]                   # Greedy's scores come after it
        assert tail.abs().max() <= 1.0 + 1e-6
        view = tactical_view(obs, dex, rules)
        if view is None:
            assert (tail == 0).all()                               # no matchup yet: the block is empty
            continue
        seen += 1
        tail = tail.tolist()
        assert tail[0] == 1.0 and tail[1] == pytest.approx(view["ctx"]["threat"], abs=1e-6)
        for j, m in enumerate(view["moves"]):                      # 1 flag + 8 matchup numbers, then 4 per move slot
            assert tail[9 + 4 * j] == pytest.approx(m["dmg"], abs=1e-6)
        for pos, b in view["bench"].items():                       # then 7 per team position
            base = 9 + 16 + 7 * pos
            assert tail[base] == 1.0 and tail[base + 1] == pytest.approx(b["threat"], abs=1e-6)
    assert seen > 0


def test_greedy_score_block_marks_greedys_choice():
    from battle_bot.features import GREEDY_SLOTS, STATE_DIM
    for _, _, obs, req, dex, rules in decisions(games=2, seed=4):
        indexer = ActionIndexer(dex)
        f = needs(build_features, obs, req, dex, indexer, rules)
        block = f.obs_vec[STATE_DIM:]
        rel, best = block[:GREEDY_SLOTS], block[GREEDY_SLOTS:]
        legal = f.action_mask[:GREEDY_SLOTS]
        assert (rel <= 0).all() and (rel >= -1).all()
        assert (rel[~legal] == -1).all() and (best[~legal] == 0).all()     # illegal slots carry nothing
        assert (rel[best == 1] == 0).all()                                  # Greedy's choice scores 0 (its best)
        assert best.sum() >= 1 or (rel[legal] == -1).all()                  # unless every legal action is hopeless
