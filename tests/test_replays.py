"""Human replay pipeline, stage 1 (battle_bot/replays.py): the parser on hand-written protocol logs, and the stats.
No network: the API calls are not tested here (they are exercised by the CLI on real replays)."""

import pytest

from battle_bot.replays import parse_log, stats

LOG = "\n".join([
    "|player|p1|Alice|x|1500",
    "|player|p2|Bob|y|1450",
    "|gen|3",
    "|tier|[Gen 3] OU",
    "|switch|p1a: Blissey|Blissey, L100, F|100/100",      # the leads are sent out before turn 1
    "|switch|p2a: Snorlax|Snorlax, L100, M|100/100",
    "|turn|1",
    "|move|p1a: Blissey|Softboiled|p1a: Blissey",
    "|move|p2a: Snorlax|Body Slam|p1a: Blissey",
    "|-damage|p1a: Blissey|70/100",
    "|turn|2",
    "|move|p2a: Snorlax|Rest|p2a: Snorlax",
    "|switch|p1a: Chansey|Chansey, L100, F|100/100",
    "|turn|3",
    "|move|p2a: Snorlax|Earthquake|p1a: Chansey",
    "|-damage|p1a: Chansey|0 fnt",
    "|faint|p1a: Chansey",
    "|switch|p1a: Tyranitar|Tyranitar, L100, M|100/100",   # a forced switch comes before the next turn marker
    "|turn|4",
    "|move|p2a: Snorlax|Rest|p2a: Snorlax",
    "|turn|5",
    "|drag|p2a: Zapdos|Zapdos, L100|100/100",
    "|move|p1a: Tyranitar|Crunch|p2a: Zapdos",
    "|player|p2|",
    "|win|Alice",
])


def _keys(decisions):
    return sorted((d["turn"], d["side"], d["kind"], d["action"]) for d in decisions)


def test_parses_moves_switches_and_forced_switches():
    g = parse_log(LOG)
    assert g["players"] == ["Alice", "Bob"]              # the empty '|player|p2|' line later does not erase Bob
    assert g["winner"] == 0 and g["turns"] == 5
    assert [(l["side"], l["species"]) for l in g["leads"]] == [(0, "Blissey"), (1, "Snorlax")]
    assert _keys(g["decisions"]) == sorted([
        (1, 0, "move", "Softboiled"), (1, 1, "move", "Body Slam"),
        (2, 0, "switch", "Chansey"), (2, 1, "move", "Rest"),
        (3, 0, "forced_switch", "Tyranitar"),             # Chansey fainted: the replacement is a forced switch
        (3, 1, "move", "Earthquake"),
        (4, 1, "move", "Rest"),
        (5, 0, "move", "Crunch"),                         # the Roar drag of Zapdos is not a decision
    ])


def test_each_decision_records_the_active_pokemon_it_came_from():
    g = parse_log(LOG)
    by = {(d["turn"], d["side"]): d for d in g["decisions"]}
    assert by[(2, 0)]["kind"] == "switch" and by[(2, 0)]["active"] == "Blissey"    # switched out of Blissey
    assert by[(3, 0)]["kind"] == "forced_switch" and by[(3, 0)]["active"] == "Chansey"   # the fainted Pokemon
    assert by[(4, 1)]["foe"] == "Tyranitar"
    assert (5, 1) not in by                              # the drag of the foe changes the field, but is not its choice


def test_a_voluntary_switch_and_a_later_forced_switch_in_one_turn_are_both_kept():
    log = "\n".join([
        "|player|p1|A|x|1", "|player|p2|B|y|1", "|gen|3", "|tier|[Gen 3] OU",
        "|switch|p1a: Blissey|Blissey, L100, F|100/100", "|switch|p2a: Snorlax|Snorlax, L100, M|100/100",
        "|turn|1",
        "|move|p1a: Blissey|Softboiled|p1a: Blissey",
        "|switch|p2a: Starmie|Starmie|10/100 brn",           # a voluntary switch...
        "|-damage|p2a: Starmie|0 fnt|[from] Spikes",           # ...that faints on entry
        "|faint|p2a: Starmie",
        "|switch|p2a: Zapdos|Zapdos, L100|100/100",           # ...then the replacement
        "|turn|2",
        "|move|p1a: Blissey|Softboiled|p1a: Blissey",
        "|win|A",
    ])
    g = parse_log(log)
    assert _keys(g["decisions"]) == sorted([(1, 0, "move", "Softboiled"), (1, 1, "switch", "Starmie"),
                                            (1, 1, "forced_switch", "Zapdos"), (2, 0, "move", "Softboiled")])


def test_logs_without_decisions_are_rejected():
    with pytest.raises(ValueError):
        parse_log("|gen|3\n|turn|0\n|win|Alice")


def test_stats_counts_kinds_and_skips_failed_games():
    games = [parse_log(LOG) | {"rating": 1500}, {"id": "x", "error": "no turns or decisions in the log"}]
    s = stats(games)
    assert s["games_parsed"] == 1 and s["games_failed"] == 1
    assert s["decisions"]["move"] == 6 and s["decisions"]["switch"] == 1 and s["decisions"]["forced_switch"] == 1
    assert s["with_winner"] == 1
