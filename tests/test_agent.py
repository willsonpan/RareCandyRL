"""battle_bot step 7 - agent.py (LearnedBot, the lobby / evaluation bot).

    python -m pytest tests/test_agent.py -v           (or: -m agent)
"""

import pytest

torch = pytest.importorskip("torch")

from helpers import decisions  # noqa: E402
from engine import Rules, validate_team  # noqa: E402

from battle_bot.agent import LearnedBot  # noqa: E402
from battle_bot.features import OBS_DIM, ActionIndexer  # noqa: E402
from battle_bot.model import BattleNet  # noqa: E402

pytestmark = pytest.mark.agent


def test_missing_checkpoint_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        LearnedBot(str(tmp_path / "nope.pt"))


def test_loads_in_eval_mode(bb_checkpoint):
    bot = LearnedBot(bb_checkpoint, seed=0)
    assert bot.net.training is False


def test_choose_before_team_raises(bb_checkpoint):
    bot = LearnedBot(bb_checkpoint, seed=0)
    _, _, obs, req, _, _ = next(decisions(games=1))
    with pytest.raises(RuntimeError):
        bot.choose(obs, req)


def test_team_is_legal_and_layout_matches_net(bb_checkpoint, bb_dex):
    bot = LearnedBot(bb_checkpoint, seed=0)
    rules = Rules(preset="gen3_ou")
    team = bot.team(bb_dex, rules)
    assert len(team) == rules["team_size"]
    validate_team(bb_dex, team, rules)                                         # raises if illegal
    assert bot.indexer.n_actions == bot.net.config["n_actions"]


def test_bag_item_layout_is_read_from_the_checkpoint(bb_dex, tmp_path):
    idx = ActionIndexer(bb_dex, max_bag_item_kinds=99)
    path = tmp_path / "bag.pt"
    BattleNet(OBS_DIM, Rules.vector_size(), idx.n_actions).save(str(path))
    bot = LearnedBot(str(path), seed=0)
    bot.team(bb_dex, Rules(preset="gen3_ou"))
    assert bot.indexer.n_actions == idx.n_actions and bot.indexer.bag_item_ids == idx.bag_item_ids


@pytest.mark.parametrize("deterministic", [True, False])
def test_choose_always_returns_a_legal_action(bb_checkpoint, bb_dex, deterministic):
    bot = LearnedBot(bb_checkpoint, seed=0, deterministic=deterministic)
    bot.team(bb_dex, Rules(preset="gen3_ou"))
    for _, _, obs, req, _, _ in decisions(games=2, seed=3):
        assert bot.choose(obs, req) in req.actions


def test_learned_bot_plays_from_the_checkpoint(bb_checkpoint, bb_dex):
    # the original plan's policy network (behaviour cloning + PPO) is no longer in the lobby; its agent still works
    from battle_bot.agent import LearnedBot
    bot = LearnedBot(bb_checkpoint, seed=0, deterministic=True)
    bot.team(bb_dex, Rules(preset="gen3_ou"))
    _, _, obs, req, _, _ = next(decisions(games=1, seed=2))
    assert bot.choose(obs, req) in req.actions


def test_checkpoint_with_another_observation_layout_is_rejected(tmp_path):
    from battle_bot.agent import LearnedBot
    old = tmp_path / "old.pt"
    BattleNet(OBS_DIM - 67, Rules.vector_size(), 12).save(str(old))       # e.g. a net from before the mechanics block
    with pytest.raises(ValueError, match="clone again"):
        LearnedBot(str(old))
