"""Ceiling diagnostics (the research summary in README.md, idea 3 and 1): the rule-blind opponent model and the hidden-information
spec. The blind model replaces only the rule-vector slice of the opponent's features."""
import os

import numpy as np
import pytest

from battle_bot.opp_model import BLIND_SUFFIX, RULES_DIM, blind_rules, split_blind

CKPT = "checkpoints/opp_v2.pt"


def test_split_blind():
    assert split_blind("a/b.pt") == ("a/b.pt", False)
    assert split_blind("a/b.pt" + BLIND_SUFFIX) == ("a/b.pt", True)
    assert BLIND_SUFFIX == "#blind"


def test_blind_rules_replaces_only_the_rule_slice():
    glob = np.arange(10, dtype=np.float32)
    blind = np.array([7, 8, 9], dtype=np.float32)
    out = blind_rules(glob, blind)
    assert np.array_equal(out[:7], glob[:7])                 # mechanics and field untouched
    assert np.array_equal(out[7:], blind)                    # rule slice replaced
    assert np.array_equal(glob, np.arange(10, dtype=np.float32))   # input not mutated


def test_gen3_vector_has_the_model_size():
    from engine.rules import Rules
    assert len(Rules().vector()) == RULES_DIM


@pytest.mark.skipif(not os.path.exists(CKPT), reason="needs checkpoints/opp_v2.pt")
def test_learned_model_loads_blind_and_plain_variants():
    from battle_bot.search import learned_model
    plain = learned_model(CKPT)
    blind = learned_model(CKPT + BLIND_SUFFIX)
    assert plain.rule_blind is False
    assert blind.rule_blind is True
    assert blind is not plain                                 # separate cache entries


@pytest.mark.skipif(not os.path.exists(CKPT), reason="needs checkpoints/opp_v2.pt")
def test_check_bot_accepts_blind_suffix_and_rejects_missing_file():
    from battle_bot.h2h import check_bot
    check_bot(f"adaptive@model={CKPT}{BLIND_SUFFIX}:sharp@rollout_switches=forced:checkpoints/vq100k.pt")
    with pytest.raises(SystemExit):
        check_bot("adaptive@model=checkpoints/does_not_exist.pt#blind:sharp:checkpoints/vq100k.pt")


def test_priv_spec_is_the_hidden_information_ceiling():
    from battle_bot.search import config_from_spec
    cfg = config_from_spec("sharp+priv@rollout_switches=forced:checkpoints/vq100k.pt")
    assert cfg.fair is False
    assert cfg.rollout_switches == "forced"
    assert cfg.vq_path == "checkpoints/vq100k.pt"
    fair = config_from_spec("sharp@rollout_switches=forced:checkpoints/vq100k.pt")
    assert fair.fair is True
