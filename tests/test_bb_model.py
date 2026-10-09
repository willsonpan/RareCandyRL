"""battle_bot step 2 - model.py (BattleNet and its parts).

    python -m pytest tests/test_bb_model.py -v           (or: -m model)
"""

import pytest

torch = pytest.importorskip("torch")

from bb_helpers import decisions, needs  # noqa: E402
from engine import Rules  # noqa: E402

from battle_bot.features import OBS_DIM, build_features  # noqa: E402
from battle_bot.model import BattleNet  # noqa: E402

pytestmark = pytest.mark.model


def _batch(n_actions, B=8):
    obs, rules = torch.randn(B, OBS_DIM), torch.randn(B, Rules.vector_size())
    mask = torch.zeros(B, n_actions, dtype=torch.bool)
    mask[:, :4] = True                                     # only the 4 moves are legal
    return obs, rules, mask


def test_forward_masks_and_ranges(bb_net):
    n = bb_net.config["n_actions"]
    obs, rules, mask = _batch(n)
    out = needs(bb_net, obs, rules, mask)
    assert tuple(out.policy_logits.shape) == (8, n) and tuple(out.policy_probs.shape) == (8, n)
    assert torch.all(out.policy_probs[:, 4:] == 0)                          # illegal -> 0
    assert torch.allclose(out.policy_probs.sum(-1), torch.ones(8))          # rows sum to 1
    assert tuple(out.value.shape) == (8,) and out.value.abs().max() < 1     # value in (-1, 1)
    assert tuple(out.belief_logits.shape) == (8, n)


def test_no_belief_head():
    net = needs(BattleNet, OBS_DIM, Rules.vector_size(), 12)
    out = needs(net, *_batch(12))
    assert out.belief_logits is None


def test_act_returns_plain_int_and_scalars(bb_net):
    obs, rules, mask = _batch(bb_net.config["n_actions"])
    for deterministic in (True, False):
        idx, log_prob, value, probs = needs(bb_net.act, obs[0], rules[0], mask[0], deterministic=deterministic)
        assert isinstance(idx, int) and 0 <= idx < 4
        assert log_prob.dim() == 0 and value.dim() == 0
        assert not log_prob.requires_grad                                    # chosen without gradients
    best = int(probs.argmax())
    assert needs(bb_net.act, obs[0], rules[0], mask[0], deterministic=True)[0] == best


def test_all_parameters_are_registered_and_trainable(bb_net):
    # fails if a class is not an nn.Module or forgot super().__init__()
    names = {n.split(".")[0] for n, _ in bb_net.named_parameters()}
    assert {"rule_encoder", "encoder", "policy", "value_head", "belief"} <= names
    out = needs(bb_net, *_batch(bb_net.config["n_actions"]))
    loss = -torch.log(out.policy_probs[:, 0] + 1e-9).mean() + out.value.pow(2).mean() + out.belief_logits.mean()
    loss.backward()
    assert all(p.grad is not None for p in bb_net.parameters())


def test_save_load_round_trip(bb_net, tmp_path):
    path = tmp_path / "net.pt"
    needs(bb_net.save, str(path))
    net2 = needs(BattleNet.load, str(path), map_location="cpu")
    assert net2.config == bb_net.config
    bb_net.eval(), net2.eval()
    obs, rules, mask = _batch(bb_net.config["n_actions"])
    assert torch.allclose(bb_net(obs, rules, mask).policy_probs, net2(obs, rules, mask).policy_probs)
    assert torch.allclose(bb_net(obs, rules, mask).value, net2(obs, rules, mask).value)


def test_untrained_net_plays_legal_actions_on_real_battles(bb_net, bb_indexer):
    # steps 1 + 2 together: real observations in, a legal Action out, for every decision of a few games
    bb_net.eval()
    for _, _, obs, req, dex, _ in decisions("gen3_ou", games=3, seed=1):
        f = build_features(obs, req, dex, bb_indexer)
        i, *_ = needs(bb_net.act, f.obs_vec, f.rules_vec, f.action_mask)
        assert bb_indexer.index_to_action(i, req) in req.actions
