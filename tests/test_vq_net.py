"""battle_bot.vq_net / train_vq: the V/Q network, its training and its use on positions."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from battle_bot import rl_dataset, train_vq  # noqa: E402
from battle_bot.records import replay  # noqa: E402
from battle_bot.vq_net import VQEvaluator, VQNet  # noqa: E402

from test_rl_dataset import _encoded  # noqa: E402


def test_forward_shapes_ranges_and_save_load(tmp_path):
    enc, _ = _encoded(tmp_path, games=2)
    d = rl_dataset.load(rl_dataset.enc_files(enc))
    idx = np.arange(min(16, len(d["z"])))
    b = train_vq.to_batch(d, idx, "cpu")
    torch.manual_seed(0)
    net = VQNet(id_dropout=0.3).eval()                  # id dropout is off in eval mode
    v_logit, q = net(b["mon_num"], b["mon_ids"], b["glob"])
    assert v_logit.shape == (len(idx),) and q.shape == (len(idx), 12) and (q.abs() <= 1).all()
    net.save(str(tmp_path / "n.pt"))
    again = VQNet.load(str(tmp_path / "n.pt")).eval()
    assert again.id_dropout == 0.3
    v2, q2 = again(b["mon_num"], b["mon_ids"], b["glob"])
    assert torch.allclose(v_logit, v2) and torch.allclose(q, q2)


def test_training_writes_a_checkpoint_that_plays(tmp_path, capsys):
    enc, recs = _encoded(tmp_path)
    out, js = tmp_path / "vq.pt", tmp_path / "m.json"
    train_vq.main(["--data", str(enc), "--out", str(out), "--json", str(js), "--epochs", "2", "--batch-size", "32",
                   "--label-batch", "8", "--device", "cpu", "--select", "v_mse", "--id-dropout", "0.2"])
    assert out.exists() and js.exists()
    capsys.readouterr()
    train_vq.main(["--summarize", str(js)])
    assert "m " in capsys.readouterr().out
    ev = VQEvaluator(str(out))
    _, b = next(replay(recs[0]))
    v = ev.values([(b, 0), (b, 1)])
    assert v.shape == (2,) and (np.abs(v) <= 1).all()
    assert ev.best_action(b, 0) in b.request(0).actions

def test_training_with_afterstates(tmp_path):
    import json

    from battle_bot import afterstates
    enc, _ = _encoded(tmp_path)
    aft = tmp_path / "aft"
    afterstates.main(["--records", str(tmp_path / "rec"), "--out", str(aft), "--workers", "1", "--seeds", "1"])
    js = tmp_path / "a.json"
    train_vq.main(["--data", str(enc), "--afterstates", str(aft), "--out", str(tmp_path / "a.pt"), "--json", str(js),
                   "--epochs", "2", "--batch-size", "32", "--label-batch", "8", "--as-positions", "4",
                   "--device", "cpu", "--select", "as_regret"])
    r = json.loads(js.read_text())["rows"][-1]
    assert r["as_regret"] >= 0 and r["as_hp_regret"] >= 0 and r["as_problems"] > 0