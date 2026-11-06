"""L10: the search-distillation rows, the trainer, and the checkpoint the search loads as a prior."""
import numpy as np
import pytest
import torch

from battle_bot import rowlog
from battle_bot.l10_prior import load_rows, run
from battle_bot.student_policy import N_OPTIONS, StudentPolicy

D = 40


def _write_rows(directory, n_games=12, per_game=40, seed=0, bad_every=0):
    """Rows whose chosen option is learnable from the first feature (0 when it is positive, else 1)."""
    rng = np.random.default_rng(seed)
    path = rowlog.shard_path(str(directory), "prior")
    for g in range(n_games):
        for t in range(per_game):
            raw = rng.normal(size=D).astype(np.float32)
            legal = sorted({0, 1} | set(rng.choice(N_OPTIONS, size=3, replace=False).tolist()))
            option = 0 if raw[0] > 0 else 1
            if bad_every and t % bad_every == 0:
                option = -1                                  # the chosen action was not an option: dropped
            rowlog.write_row(path, {"v": 1, "game": f"g{g}", "turn": t, "side": 0, "raw": raw,
                                    "legal": legal, "option": option})


def test_load_rows_reads_the_shards_and_drops_unmatched_choices(tmp_path):
    _write_rows(tmp_path, n_games=3, per_game=10, bad_every=5)
    data = load_rows(str(tmp_path))
    assert data["raw"].shape == (3 * 10 - 3 * 2, D)
    assert data["dropped"] == 3 * 2
    assert data["legal"].shape[1] == N_OPTIONS
    assert data["legal"][np.arange(len(data["option"])), data["option"]].all()   # each choice is a legal option


def test_the_prior_checkpoint_loads_as_a_search_prior(tmp_path):
    _write_rows(tmp_path, n_games=12, per_game=40)
    data = load_rows(str(tmp_path))
    _, fields, rep = run(data, epochs=3, lr=1e-2, batch=64, weight_decay=0.0, patience=5, seed=0, hidden=32)
    assert rep["games"] == 12 and rep["val_games"] > 0
    assert 0.0 <= rep["val_top1_student"] <= 1.0
    assert "student_gain_over_majority_top1" in rep
    ck = tmp_path / "prior.pt"
    torch.save(fields, str(ck))
    policy = StudentPolicy(str(ck), fallback=lambda b, s: None)   # the loader the search uses
    assert policy.net.net[1].in_features == D
    assert policy.history == 0


def test_a_searched_decision_logs_its_features_and_its_option(tmp_path):
    """The bot's own decision writes one prior row whose option is the action it returned (the search's choice)."""
    pytest.importorskip("engine")
    from battle_bot.adaptive import AdaptiveBot, parse_spec
    from bridge.rule_sweep import RuleSweep
    from battle_bot.student_policy import option_actions

    battle, _ = RuleSweep("0").build(0, 0, battle_seed=7_799_400, max_turns=1000)
    bot = AdaptiveBot(*parse_spec("adaptive@belief_worlds=1:sharp@rollouts=2"), seed=3)
    bot.prior_dir = str(tmp_path)
    action = bot(battle, 0, 0)
    rows = list(rowlog.read_dir(str(tmp_path), "prior"))
    assert len(rows) == 1
    row = rows[0]
    assert row["raw"].dtype == np.float32 and row["game"] == bot.game
    options = option_actions(battle, 0)
    assert sorted(options) == row["legal"]
    if row["option"] >= 0:
        assert options[row["option"]] == action


def test_the_student_learns_a_learnable_choice(tmp_path):
    _write_rows(tmp_path, n_games=30, per_game=40, seed=1)
    data = load_rows(str(tmp_path))
    _, _, rep = run(data, epochs=15, lr=3e-3, batch=128, weight_decay=0.0, patience=8, seed=1, hidden=64)
    assert rep["val_top1_student"] > 0.85                  # the rule is one feature; the student must find it
    assert rep["val_nll_student"] < rep["val_nll_uniform_over_legal"]
