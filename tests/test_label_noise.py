"""battle_bot.label_noise: the counters behind the learnable-ceiling estimate."""

from battle_bot.label_noise import KEYS, _plurality, score_decision


def _scored(bests, default="g"):
    c = dict.fromkeys(KEYS, 0.0)
    score_decision(c, bests, default)
    return c


def test_a_search_that_always_agrees_has_a_full_ceiling():
    c = _scored(["x", "x", "x", "x"])
    assert c["pair_agree"] == c["pairs"] == 6 and c["loo_right"] == c["labels"] == 4
    assert c["leave_greedy"] == 4 and c["greedy_right"] == 0 and c["dev_repeat"] == c["dev_pairs"] == 12


def test_noisy_departures_from_greedy_are_not_learnable():
    c = _scored(["g", "x", "g", "y"])                 # leaves Greedy twice, never to the same move
    assert c["leave_greedy"] == 2 and c["greedy_right"] == 2
    assert c["dev_repeat"] == 0                       # no departure repeats
    assert c["loo_right"] == 2                        # the others' plurality is Greedy's move: right only for "g"


def test_plurality_prefers_greedys_move_on_a_tie():
    assert _plurality(["x", "g"], "g") == "g"
    assert _plurality(["x", "x", "g"], "g") == "x"
    assert _plurality(["x", "y"], "g") == "x"
