"""The Model selector in the team builder, and the Trained Search Bot's team."""

import random

import pytest

from engine import Dex, Rules, validate_team


def _tiny_team_checkpoint(path, rules):
    pytest.importorskip("torch")
    from battle_bot.infer_data import natures, rules_vector, sizes
    from battle_bot.team_net import TeamNet
    sz = sizes()
    TeamNet(sz["species"], sz["moves"], sz["items"], sz["abilities"], len(natures()), len(rules_vector(rules)),
            emb=8, hidden=16).save(str(path))
    return path


def test_model_selector_unavailable_without_checkpoint(tmp_path, monkeypatch):
    from heuristics.select import ModelSelector
    monkeypatch.setenv("RARECANDY_TEAM", str(tmp_path / "missing.pt"))
    assert ModelSelector.available is False
    with pytest.raises(ValueError):
        ModelSelector().build(Dex.load(), Rules(preset="gen3_ou"), random.Random(0))


def test_model_selector_builds_a_legal_team(tmp_path, monkeypatch):
    from heuristics.select import ModelSelector
    dex, rules = Dex.load(), Rules(preset="gen3_ou")
    monkeypatch.setenv("RARECANDY_TEAM", str(_tiny_team_checkpoint(tmp_path / "team.pt", rules)))
    assert ModelSelector.available is True
    team = ModelSelector().build(dex, rules, random.Random(0))
    validate_team(dex, team, rules)
    assert len(team) == rules["team_size"]


def test_trained_search_bot_brings_the_model_team(tmp_path, monkeypatch):
    from web.bots import SearchBot, TrainedSearchBot
    dex, rules = Dex.load(), Rules(preset="gen3_ou")
    monkeypatch.setenv("RARECANDY_TEAM", str(_tiny_team_checkpoint(tmp_path / "team.pt", rules)))
    bot = TrainedSearchBot(seed=0)
    validate_team(dex, bot.team(dex, rules), rules)
    assert bot.team_source == "model"
    plain = SearchBot(seed=0)
    plain.team(dex, rules)
    assert plain.team_source == "random"                 # the learning-free bot stays learning-free


def test_trained_search_bot_falls_back_to_a_random_team(tmp_path, monkeypatch):
    from web.bots import TrainedSearchBot
    dex, rules = Dex.load(), Rules(preset="gen3_ou")
    monkeypatch.setenv("RARECANDY_TEAM", str(tmp_path / "missing.pt"))
    bot = TrainedSearchBot(seed=0)
    validate_team(dex, bot.team(dex, rules), rules)
    assert bot.team_source == "random"