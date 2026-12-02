"""I3 small test: the search-distillation recorder writes one target row per decision of its own. The target is the
search's distribution over the legal action slots, normalised (SearchResult.probs), not the single action played."""
import random
from pathlib import Path

import numpy as np
import pytest

from engine import Battle, Dex, Rules, random_team
from battle_bot import selfplay
from battle_bot.state_features import N_SLOTS, action_slot

ROOT = Path(__file__).resolve().parents[1]
FROZEN = "adaptive@model=checkpoints/opp_v2.pt:sharp@rollout_switches=forced:checkpoints/vq100k.pt"
needs = pytest.mark.skipif(not (ROOT / "checkpoints/opp_v2.pt").exists() or not (ROOT / "checkpoints/vq100k.pt").exists(),
                           reason="checkpoints not on this machine")


class _Res:
    def __init__(self, actions, probs, skipped=False):
        self.actions, self.probs, self.skipped = actions, probs, skipped


def _battle(seed=5):
    rules = Rules(preset="gen3_ou")
    dex = Dex.load(rules.gen, rules.chart)
    rng = random.Random(seed)
    b = Battle(dex, random_team(dex, rng=rng, rules=rules), random_team(dex, rng=rng, rules=rules), seed=seed,
               rules=rules, log=False)
    b.start()
    return b


def test_target_is_the_search_distribution_over_legal_slots():
    b = _battle()
    acts = b.request(0).actions
    if len(acts) < 2:
        pytest.skip("no two options")
    t = selfplay.target_vector(_Res(list(acts), [1.0] * len(acts)))
    assert t.shape == (N_SLOTS,) and abs(float(t.sum()) - 1.0) < 1e-6
    assert all(t[action_slot(a)] > 0 for a in acts if action_slot(a) is not None)


def test_no_usable_target_gives_none():
    assert selfplay.target_vector(None) is None
    assert selfplay.target_vector(_Res([], [], skipped=False)) is None
    assert selfplay.target_vector(_Res([], [], skipped=True)) is None


@needs
def test_recorder_writes_a_target_row_for_a_real_search_decision(tmp_path):
    from battle_bot.h2h import make_bot
    from battle_bot import opp_record
    b = _battle()
    if len(b.request(0).actions) < 2:
        pytest.skip("no two options")
    teacher = make_bot(FROZEN, b.dex, b.rules, 3)
    out = tmp_path / "selfplay.rec"
    rec = selfplay.SearchTeacherRecorder(teacher, str(out), 3)
    rec(b, 0, 0)
    rows = list(opp_record.read_rows(str(out)))
    assert len(rows) == 1
    r = rows[0]
    assert r["side"] == 0 and np.asarray(r["target"]).shape == (N_SLOTS,)
    assert abs(float(np.sum(r["target"])) - 1.0) < 1e-5
    assert np.asarray(r["hint"]).shape == (N_SLOTS, len(selfplay.HINT_MODES if hasattr(selfplay, "HINT_MODES") else ("greedy", "maxdamage")))


POLICY = ROOT / "runs/selfplay/policy.pt"
needs_policy = pytest.mark.skipif(not POLICY.exists(), reason="the trained self-play policy is not on this machine")


@needs_policy
def test_the_distilled_policy_is_a_normalised_prior_over_our_legal_actions():
    from battle_bot.selfplay import SelfplayPrior
    b = _battle()
    acts = b.request(0).actions
    if len(acts) < 2:
        pytest.skip("no two options")
    prior = SelfplayPrior(str(POLICY))
    dist = prior.option_distribution(b, 0)
    assert set(dist) <= set(acts) and dist
    assert abs(sum(dist.values()) - 1.0) < 1e-6
    assert prior(b, 0) in dist                                    # its most likely action


@needs_policy
def test_the_search_uses_the_distilled_policy_as_a_prior_when_the_spec_names_it():
    from battle_bot.search import config_from_spec, search_action, prior_policy
    from battle_bot.selfplay import SelfplayPrior
    b = _battle()
    if len(b.request(0).actions) < 2:
        pytest.skip("no two options")
    spec = f"sharp@rollout_switches=forced,prior={POLICY},prior_top=6,prior_rollout=false:checkpoints/vq100k.pt"
    cfg = config_from_spec(spec)
    assert cfg.prior == str(POLICY) and cfg.prior_top == 6 and cfg.prior_rollout is False
    assert isinstance(prior_policy(str(POLICY)), SelfplayPrior)
    action, res = search_action(b, 0, cfg, seed=11)
    assert action is not None
