"""BattleNet's per-action scorer (--action-head): starts as a no-op on a plain clone, then learns."""

import pytest

torch = pytest.importorskip("torch")

from engine import Rules  # noqa: E402

from battle_bot.features import OBS_DIM  # noqa: E402
from battle_bot.model import BattleNet  # noqa: E402


def _batch(n, b=3):
    torch.manual_seed(1)
    return torch.randn(b, OBS_DIM), torch.randn(b, Rules.vector_size()), torch.ones(b, n, dtype=torch.bool)


def test_fresh_action_head_plays_like_the_plain_net_then_learns(bb_indexer, tmp_path):
    n = bb_indexer.n_actions
    torch.manual_seed(0)
    plain = BattleNet(OBS_DIM, Rules.vector_size(), n)
    plain.save(str(tmp_path / "plain.pt"))
    head = BattleNet.load(str(tmp_path / "plain.pt"), action_head=True)     # a clone + a fresh scorer
    assert head.config.get("action_head") and "action_head" not in plain.config
    obs, rules, mask = _batch(n)
    assert torch.allclose(plain(obs, rules, mask).policy_logits, head(obs, rules, mask).policy_logits)
    head(obs, rules, mask).policy_logits[:, :4].sum().backward()
    assert head.scorer.moves.net[2].weight.grad.abs().sum() > 0              # the scorer receives gradients
    head.save(str(tmp_path / "head.pt"))
    again = BattleNet.load(str(tmp_path / "head.pt"))
    assert again.scorer is not None
    for a, b in zip(again.state_dict().values(), head.state_dict().values()):
        assert torch.equal(a, b)


def test_action_head_needs_the_current_observation_layout():
    with pytest.raises(ValueError):
        BattleNet(10, Rules.vector_size(), 12, action_head=True)
