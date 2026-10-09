"""battle_bot step 8 - eval.py (win rates).

    python -m pytest tests/test_bb_eval.py -v            (or: -m eval;  -m "eval and not slow" for the quick ones)
"""

import pytest

torch = pytest.importorskip("torch")

from bb_helpers import fixed_rules, needs  # noqa: E402
from heuristics.bots import GreedyBot, MaxDamageBot  # noqa: E402
from web.bots import RandomBot  # noqa: E402

from battle_bot.eval import evaluate_matchup, evaluate_random_rules, evaluate_vs_greedy  # noqa: E402

pytestmark = pytest.mark.eval


def test_matchup_result_fields(bb_dex, bb_indexer):
    r = needs(evaluate_matchup, bb_dex, RandomBot(seed=1), RandomBot(seed=2), 6, fixed_rules(), bb_indexer)
    assert r["n"] == 6 and r["wins"] + r["losses"] + r["draws"] == 6
    assert r["win_rate"] == pytest.approx(r["wins"] / 6)
    assert 0 <= r["ci95"] <= 1


def test_matchup_is_reproducible(bb_dex, bb_indexer):
    a = needs(evaluate_matchup, bb_dex, RandomBot(seed=1), RandomBot(seed=2), 4, fixed_rules(), bb_indexer, seed=3)
    b = needs(evaluate_matchup, bb_dex, RandomBot(seed=1), RandomBot(seed=2), 4, fixed_rules(), bb_indexer, seed=3)
    assert a == b


@pytest.mark.slow
def test_greedy_beats_maxdamage_like_the_tuner_found(bb_dex, bb_indexer):
    # the game loop is right if this reproduces ~66% (loose bound: 80 games has about +-10 points of noise)
    r = needs(evaluate_matchup, bb_dex, GreedyBot(seed=1), MaxDamageBot(seed=2), 80, fixed_rules(), bb_indexer)
    assert r["win_rate"] > 0.5


def test_learned_bot_evaluations_run(bb_dex, bb_checkpoint):
    from battle_bot.agent import LearnedBot
    bot = needs(LearnedBot, bb_checkpoint, seed=0)
    fixed = needs(evaluate_vs_greedy, bb_dex, bot, n_games=2)
    rand = needs(evaluate_random_rules, bb_dex, bot, n_games=2)
    for r in (fixed, rand):
        assert r["n"] == 2 and r["wins"] + r["losses"] + r["draws"] == 2


def test_compare_command(bb_checkpoint, tmp_path):
    from battle_bot import compare
    out = tmp_path / "r.json"
    res = needs(compare.main, ["--checkpoint", bb_checkpoint, "--opponents", "random", "-n", "2", "--json", str(out)])
    assert res["random"]["n"] == 2 and out.exists()
    res = compare.main(["--checkpoint", bb_checkpoint, "--opponents", "random", "-n", "2", "--rules", "random",
                        "--vs-checkpoint", bb_checkpoint])
    assert set(res) == {"random", f"ckpt:{bb_checkpoint}"}
