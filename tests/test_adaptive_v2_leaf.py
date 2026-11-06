"""Phase 2 step 2B.4: the adaptive bot's leaf per decision. V100k when the Greedy weight is at least v_at; otherwise the V2
network of ``v2_path`` if the spec sets one, else the HP rule (unchanged when no V2 is set)."""
from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("torch")

from battle_bot.adaptive import AdaptiveBot, parse_spec  # noqa: E402
from battle_bot.h2h import check_bot  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
V100K = "checkpoints/vq100k.pt"
V2 = "runs/phase2/v2_best.pt"


def bot(opts: str = "") -> AdaptiveBot:
    head = f"adaptive@{opts}" if opts else "adaptive"
    acfg, scfg = parse_spec(f"{head}:sharp:{V100K}")
    return AdaptiveBot(acfg, scfg, seed=1)


def test_v2_is_off_by_default():
    assert parse_spec(f"adaptive:sharp:{V100K}")[0].v2_path == ""


def test_v2_path_option_parses():
    acfg, _ = parse_spec(f"adaptive@v2_path={V2}:sharp:{V100K}")
    assert acfg.v2_path == V2


def test_greedy_beliefs_keep_v100k_and_others_use_v2():
    b = bot(f"v2_path={V2}")
    cfg, leaf = b.leaf_for([0.9, 0.05, 0.05])
    assert leaf == "v100k" and cfg.vq_path == V100K
    cfg, leaf = b.leaf_for([0.2, 0.3, 0.5])
    assert leaf == "v2" and cfg.vq_path == V2


def test_the_boundary_is_v_at_inclusive():
    b = bot(f"v2_path={V2}")
    assert b.leaf_for([0.8, 0.1, 0.1])[1] == "v100k"
    assert b.leaf_for([0.79, 0.1, 0.11])[1] == "v2"


def test_without_v2_the_other_beliefs_use_the_hp_rule_as_before():
    b = bot()
    cfg, leaf = b.leaf_for([0.2, 0.3, 0.5])
    assert leaf == "hp" and cfg.vq_path == ""
    cfg, leaf = b.leaf_for([0.9, 0.05, 0.05])
    assert leaf == "v100k" and cfg.vq_path == V100K


def test_a_missing_v2_checkpoint_is_refused_before_a_run():
    with pytest.raises(SystemExit):
        check_bot(f"adaptive@v2_path={ROOT}/does/not/exist.pt:sharp:{V100K}")
