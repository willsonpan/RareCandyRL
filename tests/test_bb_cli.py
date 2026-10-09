"""battle_bot command-line scripts - train_bc.py, train_ppo.py, train_eval.py.

    python -m pytest tests/test_bb_cli.py -v             (or: -m cli; argument tests only: -m "cli and not slow")
"""

import json

import pytest

torch = pytest.importorskip("torch")

from bb_helpers import needs  # noqa: E402

from battle_bot import train_bc, train_eval, train_ppo  # noqa: E402

pytestmark = pytest.mark.cli


def test_argument_defaults():
    assert train_bc.parse_args([]).out == "checkpoints/bc.pt"
    a = train_ppo.parse_args([])
    assert a.init == "checkpoints/bc.pt" and a.checkpoint_dir == "checkpoints/ppo"
    assert train_eval.parse_args(["--checkpoint", "x.pt"]).n == 500


def test_rules_sampler_returns_rules():
    from engine import Rules
    sample = needs(train_ppo.make_rules_sampler, 0)
    assert all(isinstance(sample(), Rules) for _ in range(5))


@pytest.mark.slow
def test_train_bc_main_writes_checkpoint(tmp_path):
    out = tmp_path / "sub" / "bc.pt"                                         # folder must be created
    needs(train_bc.main, ["--games", "1", "--epochs", "1", "--out", str(out)])
    assert out.exists()


@pytest.mark.slow
def test_train_ppo_main_runs_one_update(bb_checkpoint, tmp_path):
    needs(train_ppo.main, ["--init", bb_checkpoint, "--updates", "1", "--games-per-update", "2",
                           "--eval-every", "0", "--checkpoint-every", "1", "--checkpoint-dir", str(tmp_path)])
    assert (tmp_path / "latest.pt").exists()


def test_train_ppo_rejects_bad_opponent_mix_and_odd_batches(bb_checkpoint, tmp_path):
    for bad in (["--current-prob", "0.6", "--heuristic-prob", "0.6"], ["--games-per-update", "3"]):
        with pytest.raises(SystemExit):
            train_ppo.main(["--init", bb_checkpoint, "--updates", "1", "--checkpoint-dir", str(tmp_path), *bad])


@pytest.mark.slow
def test_train_eval_main_prints_json(bb_checkpoint, capsys):
    needs(train_eval.main, ["--checkpoint", bb_checkpoint, "-n", "2"])
    out = json.loads(capsys.readouterr().out)
    assert {"fixed", "random_rules"} <= set(out)


def test_train_ppo_rejects_a_checkpoint_with_another_observation_layout(tmp_path):
    from battle_bot.features import OBS_DIM
    from battle_bot.model import BattleNet
    from engine import Rules
    old = tmp_path / "old.pt"
    needs(BattleNet, OBS_DIM - 67, Rules.vector_size(), 12).save(str(old))
    with pytest.raises(SystemExit, match="clone again"):
        train_ppo.main(["--init", str(old), "--updates", "1", "--checkpoint-dir", str(tmp_path / "out")])
