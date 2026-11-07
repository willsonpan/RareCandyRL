"""Learned prior and value from human replays (idea 1): encoding, masking, play-time interfaces, training, search dispatch."""

from pathlib import Path

import numpy as np
import pytest

from conftest import make_battle, mk
from engine import Rules

torch = pytest.importorskip("torch")

from battle_bot import replay_prior as rp  # noqa: E402
from battle_bot.public_view import masked_view  # noqa: E402

STATES = Path("data/replays/gen3ou/states.jsonl.gz")


@pytest.fixture(scope="module")
def vocab(dex):
    return rp.Vocab(dex)


@pytest.fixture(scope="module")
def tiny_ckpt(tmp_path_factory, vocab):
    """A randomly initialised checkpoint (for the play-time interfaces; no training needed)."""
    path = tmp_path_factory.mktemp("ck") / "prior.pt"
    net = rp.ReplayNet.build(vocab, emb=8, hidden=32, dropout=0.0)
    rp.save(path, net, vocab, {"emb": 8, "hidden": 32, "dropout": 0.0}, meta={"value_temperature": 1.0})
    return str(path)


def _battle(dex, seed=1):
    t0 = [mk(dex, "tyranitar", ["crunch", "earthquake", "dragondance", "pursuit"], item="leftovers", ability="sandstream"),
          mk(dex, "snorlax", ["bodyslam", "rest", "curse", "crunch"], ability="immunity", item="leftovers")]
    t1 = [mk(dex, "blissey", ["softboiled", "seismictoss", "thunderwave", "toxic"], ability="naturalcure"),
          mk(dex, "zapdos", ["thunderbolt", "drillpeck", "agility", "thunderwave"], ability="pressure")]
    return make_battle(dex, t0, t1, rules=Rules(preset="gen3_ou"), seed=seed)


def test_encoding_shapes_and_ranges(dex, vocab):
    b = _battle(dex)
    ids, dense, glob = rp.encode(masked_view(b), 0, vocab)
    assert ids.shape == (2, rp.SLOTS, 3 + rp.MOVE_SLOTS) and dense.shape == (2, rp.SLOTS, rp.N_DENSE)
    assert glob.shape == (rp.N_GLOBAL,)
    assert ids.max() < max(vocab.n_species, len(vocab.abilities), len(vocab.items), vocab.n_moves) + 1
    assert dense[..., 3].max() <= 1.0 and dense[..., 0].sum() == 2          # two sent-out Pokemon, one per side


def test_the_prior_cannot_see_hidden_information(dex, vocab, tiny_ckpt):
    """Changing a Pokemon the human has not seen (its moves, item) must not change the prior's input or output."""
    a = _battle(dex, seed=3)
    b = _battle(dex, seed=3)
    assert not b.sides[0].team[1].revealed                       # the bench Pokemon has not been sent out
    b.sides[0].team[1].item = "salacberry"                       # hidden: its item and ability are not shown
    b.sides[0].team[1].ability = "naturalcure"
    prior = rp.ReplayPrior(tiny_ckpt)
    assert np.allclose(prior._logits(a, 0), prior._logits(b, 0))


def test_option_distribution_is_over_the_legal_actions(dex, vocab, tiny_ckpt):
    b = _battle(dex)
    prior = rp.ReplayPrior(tiny_ckpt)
    dist = prior.option_distribution(b, 0)
    legal = set(b.request(0).actions)
    assert dist and set(dist) <= legal
    assert abs(sum(dist.values()) - 1.0) < 1e-6
    action = prior(b, 0)
    assert action in legal


def test_value_is_in_the_search_scale(dex, tiny_ckpt):
    b = _battle(dex)
    val = rp.ReplayValue(tiny_ckpt).values([(b, 0), (b, 1)])
    assert val.shape == (2,) and np.all(np.abs(val) < 1.0)


def test_the_search_dispatches_replay_checkpoints(dex, tiny_ckpt):
    from battle_bot.search import config_from_spec, prior_policy, vq_for
    cfg = config_from_spec(f"fast@prior={tiny_ckpt},prior_top=4:{tiny_ckpt}")
    assert isinstance(prior_policy(tiny_ckpt), rp.ReplayPrior)
    assert isinstance(vq_for(cfg), rp.ReplayValue)


@pytest.mark.skipif(not STATES.exists(), reason="no replay states (battle_bot.replays states)")
def test_training_runs_and_writes_a_calibrated_checkpoint(tmp_path):
    from battle_bot.train_replay_prior import main
    out = tmp_path / "smoke.pt"
    main(["--states", str(STATES), "--out", str(out), "--epochs", "1", "--limit", "3000", "--device", "cpu"])
    ck = torch.load(out, map_location="cpu")
    assert ck["kind"] == rp.KIND
    assert 0.25 <= ck["meta"]["value_temperature"] <= 8.0
    assert "final" in ck["meta"] and "baseline" in ck["meta"]
