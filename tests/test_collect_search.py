"""battle_bot.collect_search: labels under random rules, the default move of every label, the paired games file."""

import inspect
import json

import numpy as np
import pytest

from engine import Dex, Rules

from battle_bot import collect_search, paired

TINY = ["--rollouts", "1", "--depth", "1", "--candidates", "2", "--workers", "1", "--shard-games", "1"]


def test_random_rule_labels_record_the_default_move_and_the_games(tmp_path):
    out, js = tmp_path / "labels", tmp_path / "labels.json"
    collect_search.main(["--games", "4", *TINY, "--random-rules-share", "1.0", "--out", str(out), "--json", str(js)])
    meta = json.loads((out / "meta.json").read_text())
    assert meta["random_rules_share"] == 1.0 and meta["search"]["policy_role"] == "base"
    for f in sorted(out.glob("shard-*.npz")):
        with np.load(f) as z:
            assert len(z["default_index"]) == len(z["action_index"])
        assert f.with_name(f.name.replace(".npz", ".games.json")).exists()
    r = json.loads(js.read_text())
    assert r["games"] == 4 and r["labels"] > 0 and 0.0 <= r["differs_share"] <= 1.0
    assert [(g["seed"], g["side"]) for g in r["per_game"][:2]] == [(0, 0), (0, 1)]    # a team pair, both sides
    assert paired.compare(r, r)["diff"] == 0.0                                          # paired.py reads it


def test_summary_counts_every_shard_on_disk_so_a_resumed_run_is_whole(tmp_path):
    out = tmp_path / "labels"
    collect_search.main(["--games", "2", *TINY, "--out", str(out)])
    first = collect_search.summarize(out)
    collect_search.main(["--games", "4", *TINY, "--out", str(out)])                   # resumes: plays 2 more
    whole = collect_search.summarize(out)
    assert first["games"] == 2 and whole["games"] == 4 and whole["labels"] > first["labels"]


def test_the_network_policy_is_set_up_for_each_game_rules(bb_checkpoint):
    torch = pytest.importorskip("torch")  # noqa: F841
    a, b = Rules(preset="gen3_ou"), Rules(preset="gen3_ou", values={"level": 50})
    dex = Dex.load(a.gen, a.chart)
    pa = collect_search.own_policy_from(bb_checkpoint, dex, a, 1)
    pb = collect_search.own_policy_from(bb_checkpoint, dex, b, 2)
    bot_a, bot_b = (inspect.getclosurevars(p).nonlocals["bot"] for p in (pa, pb))
    assert bot_a is not bot_b and bot_a.net is bot_b.net         # one loaded network, one set-up per game
    assert bot_a.rules is a and bot_b.rules is b                 # the first game keeps its own rules
