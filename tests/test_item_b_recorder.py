"""Item B (offline check): the recorder scores each recorded decision with the opponent model and the replay prior, over
the same 12 action slots. The probabilities over the legal slots must be normalised, and off the legal slots NaN."""
import math
import random
from pathlib import Path

import numpy as np
import pytest

from engine import Battle, Dex, Rules, random_team
from battle_bot import opp_record
from battle_bot.state_features import N_SLOTS

ROOT = Path(__file__).resolve().parents[1]
OPP, PRIOR = ROOT / "checkpoints/opp_v2.pt", ROOT / "checkpoints/replay_prior_v2.pt"
needs_ckpts = pytest.mark.skipif(not (OPP.exists() and PRIOR.exists()), reason="model checkpoints not on this machine")


def _battle(seed=5):
    rules = Rules(preset="gen3_ou")
    dex = Dex.load(rules.gen, rules.chart)
    rng = random.Random(seed)
    b = Battle(dex, random_team(dex, rng=rng, rules=rules), random_team(dex, rng=rng, rules=rules), seed=seed,
               rules=rules, log=False)
    b.start()
    return b


def test_slot_logp_normalises_over_the_legal_slots():
    lp = opp_record._slot_logp({0: 0.2, 3: 0.6, 7: 0.2})
    assert len(lp) == N_SLOTS
    assert math.isclose(sum(math.exp(lp[s]) for s in (0, 3, 7)), 1.0, rel_tol=1e-9)
    assert all(math.isnan(lp[s]) for s in range(N_SLOTS) if s not in (0, 3, 7))


def test_slot_logp_from_logits_is_a_log_softmax():
    lp = opp_record._slot_logp_from_logits({1: 2.0, 5: 0.0})
    assert math.isclose(sum(math.exp(lp[s]) for s in (1, 5)), 1.0, rel_tol=1e-9)
    assert lp[1] > lp[5]


@needs_ckpts
def test_both_models_are_normalised_over_the_legal_slots_of_a_real_decision():
    b = _battle()
    from battle_bot.opp_model import OpponentModel
    from battle_bot.replay_prior import ReplayPrior
    rec = opp_record.RecordingBot("kakuna", lambda *a: None, "/tmp/unused.rec", 7,
                                  opp_model=OpponentModel(str(OPP)), prior=ReplayPrior(str(PRIOR)))
    rec.idx = 0
    side = 1
    req = b.request(side)
    if len(req.actions) < 2:
        pytest.skip("no decision with two options at the start of this battle")
    out = rec._model_logp(b, side)
    legal = [s for s in range(N_SLOTS) if not math.isnan(out["opp_logp"][s])]
    assert legal
    assert math.isclose(sum(math.exp(out["opp_logp"][s]) for s in legal), 1.0, rel_tol=1e-6)
    prior_legal = [s for s in range(N_SLOTS) if not math.isnan(out["prior_logp"][s])]
    assert prior_legal
    assert math.isclose(sum(math.exp(out["prior_logp"][s]) for s in prior_legal), 1.0, rel_tol=1e-6)


def test_summary_is_clustered_by_game_and_the_verdict_follows_the_interval():
    import importlib.util
    spec = importlib.util.spec_from_file_location("item_b_offline", ROOT / "scripts" / "item_b_offline.py")
    ib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ib)
    decs = [{"game": "g1", "ll_opp": -1.0, "ll_prior": -0.5, "top_opp": False, "top_prior": True},
            {"game": "g1", "ll_opp": -1.0, "ll_prior": -0.5, "top_opp": False, "top_prior": True},
            {"game": "g2", "ll_opp": -1.0, "ll_prior": -0.6, "top_opp": False, "top_prior": True},
            {"game": "g2", "ll_opp": -1.0, "ll_prior": -0.6, "top_opp": False, "top_prior": True}]
    s = ib.summarize(decs)
    assert s["games"] == 2 and abs(s["d"] - 0.45) < 1e-9
    assert s["d_ci"] < s["d"]                                       # the interval is inside the effect here
    assert "PRIOR PREDICTS" in ib.verdict(s)                       # consistent gain, lower bound above 0
    flat = ib.summarize([dict(d, ll_prior=d["ll_opp"]) for d in decs])
    assert "NO DIFFERENCE" in ib.verdict(flat)
