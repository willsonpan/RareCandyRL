"""battle_bot.qbench: regret of decision procedures on positions with oracle values."""

import json

import pytest

from battle_bot import collect_rl, qbench


def _bench(tmp_path, games=4):
    out = tmp_path / "qb"
    collect_rl.main(["--games", str(games), "--out", str(out), "--workers", "1", "--shard-games", "2",
                     "--labels-per-game", "1", "--label-rollouts", "2", "--mix", "greedy=1,random=1",
                     "--seed", "30000000"])
    return out


def test_baseline_procedures_get_valid_regrets_and_compare(tmp_path, capsys):
    out, js = _bench(tmp_path), tmp_path / "qb.json"
    names = ["greedy", "random", "hp1", "fast"]
    qbench.main(["--bench", str(out), "--procedures", *names, "--workers", "1", "--json", str(js)])
    r = json.loads(js.read_text())
    assert r["positions"] == len(r["per_position"]) > 0 and r["baseline"] == "greedy"
    for name in names:
        s = r["procedures"][name]
        assert s["regret"] >= 0 and 0 <= s["best"] <= 1
    assert all(v >= 0 for pos in r["per_position"] for v in pos["regret"].values())
    capsys.readouterr()
    qbench.main(["--from-json", str(js), "--compare", "hp1=greedy", "fast=random"])
    printed = capsys.readouterr().out
    assert "hp1 - greedy" in printed and "fast - random" in printed
    with pytest.raises(SystemExit):
        qbench.main(["--from-json", str(js), "--compare", "hp2=greedy"])


def test_network_procedures_run(tmp_path):
    pytest.importorskip("torch")
    from battle_bot.vq_net import VQNet
    out = _bench(tmp_path)
    ckpt = tmp_path / "net.pt"
    VQNet().save(str(ckpt))
    qbench.main(["--bench", str(out), "--procedures", "hp1", f"v1:{ckpt}", f"q:{ckpt}", "--workers", "1",
                 "--compare", f"v1:{ckpt}=hp1"])


def test_unknown_procedures_are_rejected():
    with pytest.raises(ValueError):
        qbench.make_procedure("nope")
    with pytest.raises(ValueError):
        qbench.make_procedure("v1")