"""battle_bot.afterstates: positions after each labelled action, matching qbench's exact look-ahead."""

import numpy as np
import pytest

from battle_bot import afterstates, qbench
from battle_bot.oracle import decision_actions
from battle_bot.search import leaf_value
from battle_bot.state_features import hp_rule_rows

from test_rl_dataset import _records
from test_state_features import _midgame


def test_hp_means_match_qbench_exact_lookahead():
    b = _midgame()
    acts = decision_actions(b, 0)
    for depth in (1, 2):
        want = qbench.exact_lookahead(b, 0, acts, depth, lambda st, s: [leaf_value(c, s) for c in st], 123)
        rows = afterstates.encode_problem(b, 0, acts, afterstates.lookahead_seeds(123, qbench.EXACT_SEEDS), depth)
        sums, cnt = np.zeros(len(acts)), np.zeros(len(acts))
        for act, num, _, _, fixed in rows:
            sums[act] += fixed if np.isfinite(fixed) else hp_rule_rows(num[None])[0]
            cnt[act] += 1
        assert (cnt == qbench.EXACT_SEEDS).all()
        assert np.allclose(sums / cnt, want, atol=1e-5)


def test_files_hold_every_action_with_its_oracle_value(tmp_path):
    src, recs = _records(tmp_path)
    out = tmp_path / "aft"
    afterstates.main(["--records", str(src), "--out", str(out), "--workers", "1", "--seeds", "2", "--depths", "1,2"])
    d = afterstates.load(afterstates.afs_files(out))
    labels = [lab for r in recs for lab in r.labels]
    assert len(d["pos"]) == sum(len(lab["q"]) for lab in labels) * 2 * 2
    assert len(d["pos_start"]) == 2 * len(labels) and (np.diff(d["pos"]) >= 0).all()
    for p, (s, e) in enumerate(zip(d["pos_start"], d["pos_end"])):
        lab = labels[p // 2]
        acts = d["act"][s:e].astype(int)
        assert np.bincount(acts, minlength=len(lab["q"])).tolist() == [2] * len(lab["q"])
        assert np.array_equal(d["target"][s:e], np.asarray(lab["q"], np.float16)[acts])
        assert (d["depth"][s:e] == (1, 2)[p % 2]).all()
    train, val = afterstates.split_files(out, 10)
    assert [f.name for f in val] == ["aft-00000.npz"] and [f.name for f in train] == ["aft-00001.npz"]
    with pytest.raises(SystemExit):
        afterstates.main(["--records", str(src), "--out", str(out), "--workers", "1", "--seeds", "3"])