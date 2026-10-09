"""battle_bot step 6 core - ppo.py: GAE, PPO loss, policy wrapper and update (reward / RL section).

    python -m pytest tests/test_bb_ppo.py -v             (or: -m rl)
"""

import pytest

torch = pytest.importorskip("torch")

from bb_helpers import decisions, needs  # noqa: E402

from battle_bot.features import build_features  # noqa: E402
from battle_bot.pool import OpponentPool  # noqa: E402
from battle_bot.ppo import PPOConfig, PPOTrainer, compute_gae, net_policy_fn, ppo_loss  # noqa: E402

pytestmark = pytest.mark.rl


# ---------------------------------------------------------------- compute_gae (pure math, no torch needed)
def test_gae_one_step():
    adv, ret = needs(compute_gae, [1.0], [0.0], [True], gamma=0.99, gae_lambda=0.95)
    assert adv == pytest.approx([1.0]) and ret == pytest.approx([1.0])


def test_gae_monte_carlo_when_gamma_and_lambda_are_one():
    # advantage = final result - value estimate at each step
    values = [0.2, -0.1, 0.5]
    adv, ret = needs(compute_gae, [0.0, 0.0, 1.0], values, [False, False, True], gamma=1.0, gae_lambda=1.0)
    assert adv == pytest.approx([1.0 - v for v in values])
    assert ret == pytest.approx([1.0, 1.0, 1.0])


def test_gae_lambda_zero_is_one_step_td():
    r, v, g = [0.0, 0.0, -1.0], [0.3, 0.1, 0.4], 0.9
    adv, _ = needs(compute_gae, r, v, [False, False, True], gamma=g, gae_lambda=0.0)
    assert adv == pytest.approx([r[0] + g * v[1] - v[0], r[1] + g * v[2] - v[1], r[2] - v[2]])


def test_gae_does_not_leak_across_done():
    adv, _ = needs(compute_gae, [1.0, 1.0], [0.0, 0.0], [True, True], gamma=1.0, gae_lambda=1.0)
    assert adv == pytest.approx([1.0, 1.0])


# ---------------------------------------------------------------- loss / policy wrapper / update
def _ppo_batch(net, indexer, n=32):
    obs, rules, masks, idx = [], [], [], []
    for k, (_, _, o, req, dex, _) in enumerate(decisions(games=2, seed=4)):
        f = build_features(o, req, dex, indexer)
        obs.append(f.obs_vec), rules.append(f.rules_vec), masks.append(f.action_mask)
        idx.append(indexer.action_to_index(req.actions[0]))
        if k + 1 == n:
            break
    batch = {"obs_vec": torch.stack(obs), "rules_vec": torch.stack(rules), "action_mask": torch.stack(masks),
             "action_index": torch.tensor(idx), "foe_action_index": torch.full((len(idx),), -100)}
    with torch.no_grad():
        out = net(batch["obs_vec"], batch["rules_vec"], batch["action_mask"])
        lp = torch.log_softmax(out.policy_logits, -1).gather(1, batch["action_index"][:, None]).squeeze(1)
    batch.update(old_log_prob=lp, advantage=torch.randn(len(idx)), return_=torch.rand(len(idx)) * 2 - 1)
    return batch


def test_ppo_loss_at_the_collection_point(bb_net, bb_indexer):
    batch = _ppo_batch(bb_net, bb_indexer)
    loss, metrics = needs(ppo_loss, bb_net, batch, PPOConfig())
    assert loss.dim() == 0 and torch.isfinite(loss)                           # masked -inf must not give nan
    assert metrics.get("clip_frac", 0.0) == pytest.approx(0.0)                # ratio == 1 everywhere
    assert metrics["entropy"] >= 0
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in bb_net.parameters())
    # masked actions must not leak nan into the gradients (0 * -inf in the entropy term)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in bb_net.parameters())


def test_net_policy_fn_is_legal_and_fills_stash(bb_net, bb_indexer):
    stash = {}
    fn = needs(net_policy_fn, bb_net, bb_indexer, None, stash=stash)
    for _, side, o, req, dex, _ in decisions(games=1, seed=6):
        fn = net_policy_fn(bb_net, bb_indexer, dex, stash=stash)
        assert fn(o, req, side) in req.actions
        log_prob, value, feats = stash[side]                 # features are reused by play_episode
        assert float(log_prob) <= 0.0 and -1.0 < float(value) < 1.0
        assert feats.action_mask.sum() >= 1


def test_update_changes_the_weights(bb_net, bb_dex, bb_indexer):
    from battle_bot.rollout import collect_teacher_transitions
    data = needs(collect_teacher_transitions, bb_dex, 1, bb_indexer, seed=2)
    for t in data:                                     # turn teacher data into PPO-style data
        with torch.no_grad():
            _, t.log_prob, t.value, _ = bb_net.act(t.features.obs_vec, t.features.rules_vec, t.features.action_mask)
        t.advantage, t.return_ = 1.0 if t.done and t.reward > 0 else -0.1, t.reward
    trainer = needs(PPOTrainer, bb_net, bb_dex, bb_indexer, OpponentPool(), PPOConfig(ppo_epochs=1, minibatch_size=32))
    before = [p.detach().clone() for p in bb_net.parameters()]
    metrics = needs(trainer.update, data)
    assert isinstance(metrics, dict) and metrics
    assert all(v == v for v in metrics.values())                                 # no nan metrics
    assert any(not torch.equal(a, b) for a, b in zip(before, bb_net.parameters()))
    assert all(torch.isfinite(p).all() for p in bb_net.parameters())            # weights stay finite

def _teacher_as_ppo(bb_net, bb_dex, bb_indexer, seed=2):
    from battle_bot.rollout import collect_teacher_transitions
    data = collect_teacher_transitions(bb_dex, 1, bb_indexer, seed=seed)
    for t in data:                                     # log-prob / value of the action actually taken
        with torch.no_grad():
            f = t.features
            out = bb_net(f.obs_vec[None], f.rules_vec[None], f.action_mask[None])
            t.log_prob = torch.log_softmax(out.policy_logits, -1)[0, t.action_index]
            t.value = out.value[0]
        t.advantage, t.return_ = (1.0 if t.reward > 0 else -0.5), t.reward
    return data


def test_value_warmup_leaves_the_policy_untouched(bb_net, bb_dex, bb_indexer):
    data = _teacher_as_ppo(bb_net, bb_dex, bb_indexer)
    trainer = PPOTrainer(bb_net, bb_dex, bb_indexer, OpponentPool(),
                         PPOConfig(ppo_epochs=1, minibatch_size=32, value_warmup_updates=1, lr=1e-3))
    pol = [p.detach().clone() for p in bb_net.policy.parameters()]
    val = [p.detach().clone() for p in bb_net.value_head.parameters()]
    metrics = trainer.update(data)
    assert metrics["policy"] == 0.0
    assert all(torch.equal(a, b) for a, b in zip(pol, bb_net.policy.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(val, bb_net.value_head.parameters()))


def test_target_kl_stops_a_destructive_update(bb_net, bb_dex, bb_indexer):
    data = _teacher_as_ppo(bb_net, bb_dex, bb_indexer)
    cfg = PPOConfig(ppo_epochs=20, minibatch_size=32, value_warmup_updates=0, lr=3e-3, target_kl=0.01)
    metrics = PPOTrainer(bb_net, bb_dex, bb_indexer, OpponentPool(), cfg).update(data)
    assert metrics["epochs"] < 20                       # stopped early once the policy moved too far
    assert metrics["approx_kl"] < 1.5 * 0.01 * 3        # the applied steps stayed near the limit



def test_warmup_does_not_move_the_policy_at_all(bb_net, bb_dex, bb_indexer):
    # the value loss must not reach the shared layers during warm-up (they would shift the policy)
    data = _teacher_as_ppo(bb_net, bb_dex, bb_indexer)
    trainer = PPOTrainer(bb_net, bb_dex, bb_indexer, OpponentPool(),
                         PPOConfig(ppo_epochs=2, minibatch_size=32, value_warmup_updates=1, lr=1e-3))
    before = {n: p.detach().clone() for n, p in bb_net.named_parameters() if not n.startswith("value_head.")}
    trainer.update(data)
    assert all(torch.equal(before[n], p) for n, p in bb_net.named_parameters() if n in before)


def test_faint_shaping_rewards_knockouts():
    from battle_bot.ppo import apply_faint_shaping
    from battle_bot.rollout import Transition
    def obs(foe_fainted, own_fainted):
        return {"opp": {"team": [{"fainted": i < foe_fainted} for i in range(6)]},
                "me": {"team": [{"fainted": i < own_fainted} for i in range(6)]}}
    trs = [Transition(obs(0, 0), None, None, 0), Transition(obs(1, 0), None, None, 0),
           Transition(obs(1, 1), None, None, 0, reward=1.0, done=True)]
    apply_faint_shaping(trs, 0.1)
    assert [t.reward for t in trs] == pytest.approx([0.1, -0.1, 1.0])


def _hp_obs(own, foe):
    """Observation with own HP out of 100 and the foe's HP percent per Pokemon (0 = fainted)."""
    return {"me": {"team": [{"hp": h, "maxhp": 100, "fainted": h == 0} for h in own]},
            "opp": {"team": [{"hpPct": h, "fainted": h == 0} for h in foe]}}


def test_hp_shaping_is_potential_based():
    from battle_bot.ppo import apply_hp_shaping, hp_potential
    from battle_bot.rollout import Transition
    def episode():
        return [Transition(_hp_obs([100, 100], [100, 100]), None, None, 0),
                Transition(_hp_obs([100, 100], [50, 100]), None, None, 0),
                Transition(_hp_obs([100, 50], [0, 100]), None, None, 0, reward=1.0, done=True)]
    assert hp_potential(_hp_obs([100, 100], [100, 100])) == pytest.approx(0.0)
    assert hp_potential(_hp_obs([100, 50], [0, 100])) == pytest.approx(0.25)
    trs = episode()
    apply_hp_shaping(trs, 1.0, 1.0)
    assert [t.reward for t in trs] == pytest.approx([0.25, 0.0, 0.75])      # P1 - P0, P2 - P1, 1 + (0 - P2)
    assert sum(t.reward for t in trs) == pytest.approx(1.0)                 # telescopes: the return is unchanged
    off = episode()
    apply_hp_shaping(off, 0.0, 0.99)
    assert [t.reward for t in off] == [0.0, 0.0, 1.0]


def test_update_standardises_advantages_over_the_whole_batch(bb_net, bb_dex, bb_indexer):
    data = _teacher_as_ppo(bb_net, bb_dex, bb_indexer)
    for t in data:
        t.advantage = 50.0 * t.advantage + 7.0                                # a wild scale must not matter
    trainer = PPOTrainer(bb_net, bb_dex, bb_indexer, OpponentPool(),
                         PPOConfig(ppo_epochs=1, minibatch_size=32, value_warmup_updates=0))
    metrics = trainer.update(data)
    assert all(v == v for v in metrics.values()) and abs(metrics["loss_pi"]) < 5.0
