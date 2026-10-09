"""BattleNet's Greedy anchor (--greedy-anchor): the policy starts from Greedy's ranking and learns where to leave it."""

import pytest

torch = pytest.importorskip("torch")

from engine import Rules  # noqa: E402

from battle_bot.features import GREEDY_SLOTS, OBS_DIM, STATE_DIM  # noqa: E402
from battle_bot.model import BattleNet  # noqa: E402


def _batch(n, choice=7):
    """One decision whose Greedy block ranks slot ``choice`` first and slot 0 a close second."""
    torch.manual_seed(1)
    obs = torch.zeros(1, OBS_DIM)
    obs[0, :STATE_DIM] = torch.randn(STATE_DIM) * 0.1
    rel = torch.full((GREEDY_SLOTS,), -1.0)
    rel[choice], rel[0] = 0.0, -0.1
    obs[0, STATE_DIM:STATE_DIM + GREEDY_SLOTS] = rel
    obs[0, STATE_DIM + GREEDY_SLOTS + choice] = 1.0
    return obs, torch.zeros(1, Rules.vector_size()), torch.ones(1, n, dtype=torch.bool)


def test_the_anchor_adds_greedys_ranking_and_nothing_else(bb_indexer):
    n = bb_indexer.n_actions
    torch.manual_seed(0)
    plain = BattleNet(OBS_DIM, Rules.vector_size(), n)
    anchored = BattleNet(OBS_DIM, Rules.vector_size(), n, greedy_anchor=3.0)
    anchored.load_state_dict(plain.state_dict())                    # same weights: the anchor has none of its own
    obs, rules, mask = _batch(n)
    diff = anchored(obs, rules, mask).policy_logits - plain(obs, rules, mask).policy_logits
    expected = 3.0 * anchored.greedy_prior(obs)
    assert torch.allclose(diff, expected)
    assert expected[0, 7] == 3.0 and expected[0, 0] == pytest.approx(-0.3) and expected[0, 1] == -3.0
    assert int(anchored(obs, rules, mask).policy_probs.argmax()) == 7     # a strong anchor plays Greedy's move
    assert "greedy_anchor" not in plain.config and anchored.config["greedy_anchor"] == 3.0


def test_the_anchor_is_saved_and_can_be_switched_on_for_any_checkpoint(bb_indexer, tmp_path):
    n = bb_indexer.n_actions
    torch.manual_seed(0)
    plain = BattleNet(OBS_DIM, Rules.vector_size(), n)
    plain.save(str(tmp_path / "plain.pt"))
    on = BattleNet.load(str(tmp_path / "plain.pt"), greedy_anchor=2.0)   # e.g. the Greedy clone, anchored
    assert on.greedy_anchor == 2.0
    for a, b in zip(on.state_dict().values(), plain.state_dict().values()):
        assert torch.equal(a, b)                                    # every weight kept
    on.save(str(tmp_path / "on.pt"))
    assert BattleNet.load(str(tmp_path / "on.pt")).greedy_anchor == 2.0
    off = BattleNet.load(str(tmp_path / "on.pt"), greedy_anchor=0.0)
    obs, rules, mask = _batch(n)
    assert off.greedy_anchor == 0.0
    assert torch.allclose(off(obs, rules, mask).policy_logits, plain(obs, rules, mask).policy_logits)


def test_the_learned_part_can_still_overrule_greedy(bb_indexer):
    n = bb_indexer.n_actions
    torch.manual_seed(0)
    net = BattleNet(OBS_DIM, Rules.vector_size(), n, greedy_anchor=2.0)
    obs, rules, mask = _batch(n)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(60):                                             # the label says slot 0, not Greedy's 7
        loss = torch.nn.functional.cross_entropy(net(obs, rules, mask).policy_logits, torch.tensor([0]))
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert int(net(obs, rules, mask).policy_probs.argmax()) == 0


def test_the_anchor_needs_the_current_observation_layout():
    with pytest.raises(ValueError):
        BattleNet(10, Rules.vector_size(), 12, greedy_anchor=1.0)
