"""battle_bot steps 5-6 self-play - pool.py and PPOTrainer.collect_selfplay_batch / train.

    python -m pytest tests/test_bb_selfplay.py -v        (or: -m selfplay)
"""

import random

import pytest

torch = pytest.importorskip("torch")

from bb_helpers import fixed_rules, needs  # noqa: E402

from battle_bot.model import BattleNet  # noqa: E402
from battle_bot.pool import OpponentPool  # noqa: E402
from battle_bot.ppo import PPOConfig, PPOTrainer  # noqa: E402

pytestmark = pytest.mark.selfplay


# ---------------------------------------------------------------- pool
def test_pool_keeps_at_most_max_size(bb_net, tmp_path):
    pool = OpponentPool(max_size=2, rng=random.Random(0))
    for step in (1, 2, 3):
        needs(pool.add_checkpoint, str(tmp_path / f"c{step}.pt"), bb_net, step=step, tag=f"c{step}")
    assert [e.step for e in pool.entries] == [2, 3]                          # oldest dropped
    assert all((tmp_path / f"c{s}.pt").exists() for s in (1, 2, 3))


def test_pool_samples_current_net_when_empty(bb_net):
    pool = OpponentPool(rng=random.Random(0))
    assert needs(pool.sample_opponent, bb_net) is bb_net


def test_pool_mix_of_opponents(bb_net, tmp_path):
    pool = OpponentPool(current_prob=0.4, heuristic_prob=0.3, rng=random.Random(1))
    needs(pool.add_checkpoint, str(tmp_path / "c.pt"), bb_net, step=1)
    kinds = {"current": 0, "past": 0, "bot": 0}
    for _ in range(300):
        o = pool.sample_opponent(bb_net)
        kinds["current" if o is bb_net else "past" if isinstance(o, BattleNet) else "bot"] += 1
    assert all(v > 30 for v in kinds.values())                               # every kind actually happens
    for _ in range(20):
        o = pool.sample_opponent(bb_net)
        if isinstance(o, BattleNet) and o is not bb_net:
            assert o.config == bb_net.config


def test_pool_manifest_round_trip(bb_net, tmp_path):
    pool = OpponentPool(rng=random.Random(0))
    needs(pool.add_checkpoint, str(tmp_path / "c.pt"), bb_net, step=7, tag="seven")
    needs(pool.save_manifest, str(tmp_path / "pool.json"))
    other = OpponentPool()
    needs(other.load_manifest, str(tmp_path / "pool.json"))
    assert [(e.path, e.step, e.tag) for e in other.entries] == [(e.path, e.step, e.tag) for e in pool.entries]


# ---------------------------------------------------------------- self-play collection and training loop
@pytest.fixture
def trainer(bb_net, bb_dex, bb_indexer):
    cfg = PPOConfig(n_games_per_update=2, ppo_epochs=1, minibatch_size=64)
    return needs(PPOTrainer, bb_net, bb_dex, bb_indexer, OpponentPool(rng=random.Random(0)), cfg)


@pytest.mark.slow
def test_collect_selfplay_batch(trainer):
    data = needs(trainer.collect_selfplay_batch, fixed_rules())
    assert data
    assert sum(t.done for t in data) == 2                                    # one learner episode per game
    for t in data:
        assert t.log_prob is not None and t.value is not None                # copied from the stash
        assert isinstance(t.advantage, float) and isinstance(t.return_, float)
    assert {t.obs["side"] for t in data} == {0, 1}                           # learner played both sides


@pytest.mark.slow
def test_train_writes_checkpoints_and_manifest(trainer, tmp_path):
    needs(trainer.train, 1, fixed_rules(), checkpoint_every=1, checkpoint_dir=str(tmp_path))
    assert (tmp_path / "latest.pt").exists() and (tmp_path / "pool.json").exists()
    assert len(trainer.pool.entries) == 1



def test_heuristic_bot_choice_is_respected(bb_net):
    from heuristics.bots import GreedyBot
    pool = OpponentPool(current_prob=0, heuristic_prob=1, rng=random.Random(0), heuristic_bots=("greedy",))
    assert all(isinstance(pool.sample_opponent(bb_net), GreedyBot) for _ in range(20))
    assert all(pool.sample_spec()[1] == "greedy" for _ in range(20))


@pytest.mark.slow
def test_parallel_collection_matches_the_contract(bb_net, bb_dex, bb_indexer):
    cfg = PPOConfig(n_games_per_update=4, workers=2, ppo_epochs=1, minibatch_size=64)
    trainer = PPOTrainer(bb_net, bb_dex, bb_indexer, OpponentPool(current_prob=0.5, heuristic_prob=0.5,
                                                                  rng=random.Random(0)), cfg)
    try:
        data = trainer.collect_selfplay_batch(fixed_rules())
    finally:
        trainer.close()
    assert sum(t.done for t in data) == 4 and trainer.last_collect["games"] == 4
    assert all(t.log_prob is not None and t.features is not None for t in data)
    assert {t.obs["side"] for t in data} == {0, 1}
    metrics = trainer.update(data)
    assert metrics and all(v == v for v in metrics.values())


def test_anchor_kl_is_zero_at_the_start_and_reported(bb_net, bb_dex, bb_indexer):
    from battle_bot.rollout import collect_teacher_transitions
    data = collect_teacher_transitions(bb_dex, 1, bb_indexer, seed=4)
    for t in data:
        with torch.no_grad():
            f = t.features
            out = bb_net(f.obs_vec[None], f.rules_vec[None], f.action_mask[None])
            t.log_prob = torch.log_softmax(out.policy_logits, -1)[0, t.action_index]
            t.value = out.value[0]
        t.advantage, t.return_ = (1.0 if t.reward > 0 else -0.5), t.reward
    cfg = PPOConfig(ppo_epochs=3, minibatch_size=32, value_warmup_updates=0, anchor_kl_coef=0.5, target_kl=0)
    trainer = PPOTrainer(bb_net, bb_dex, bb_indexer, OpponentPool(), cfg)
    first = trainer.update(data)
    assert first["kl_anchor"] >= 0.0 and first["kl_anchor"] < 0.05     # starts at the anchor
    second = trainer.update(data)
    assert second["kl_anchor"] > first["kl_anchor"]                    # moved away, and the penalty sees it


@pytest.mark.slow
def test_evaluation_is_reproducible_and_logged(bb_net, bb_dex, bb_indexer, tmp_path):
    from engine import Rules
    cfg = PPOConfig(n_games_per_update=2, ppo_epochs=1, minibatch_size=64, eval_every=1, eval_games=2,
                    eval_bots=("random",))
    trainer = PPOTrainer(bb_net, bb_dex, bb_indexer, OpponentPool(rng=random.Random(0)), cfg)
    rules = [Rules(preset="gen3_ou")]
    assert trainer.evaluate(rules) == trainer.evaluate(rules)          # same games, deterministic play
    trainer.train(1, fixed_rules(), checkpoint_every=1, checkpoint_dir=str(tmp_path), eval_rules=rules)
    lines = (tmp_path / "train_log.csv").read_text().splitlines()
    assert lines[0].startswith("update,") and "eval_random" in lines[0] and len(lines) == 2
    assert (tmp_path / "best.pt").exists()                              # the starting net counts as the first best


def test_games_come_in_pairs_with_the_learner_on_each_side(trainer):
    trainer.cfg.n_games_per_update = 4
    specs = trainer._game_specs(fixed_rules())
    assert [g[2] for g in specs] == [0, 1, 0, 1]                             # sides alternate
    assert specs[0][0] == specs[1][0] and specs[0][3] == specs[1][3]         # same opponent and seed (same teams)
    assert specs[0][1] is specs[1][1] and specs[2][0] == specs[3][0] and specs[2][3] == specs[3][3]
    assert specs[0][3] != specs[2][3]                                        # the next pair is a new matchup


def test_pool_rejects_probabilities_above_one():
    with pytest.raises(ValueError):
        OpponentPool(current_prob=0.6, heuristic_prob=0.6)


def test_noisy_greedy_curriculum_bots(bb_dex):
    from battle_bot.pool import EPSILON_BOTS, NoisyBot, make_bot
    from bb_helpers import decisions
    bot = make_bot("greedy_eps50", 3)
    assert isinstance(bot, NoisyBot) and bot.eps == 0.5 and set(EPSILON_BOTS) >= {"greedy_eps10", "greedy_eps25"}
    bot.team(bb_dex)
    for _, _, obs, req, _, _ in decisions(games=1, seed=2):
        assert bot.choose(obs, req) in req.actions
