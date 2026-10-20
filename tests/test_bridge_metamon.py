"""Metamon's own message parser must accept every line the façade sends.

Kakuna's client parses Showdown messages with Metamon's battle class (its 'metamon' backend), which is
stricter than poke_env. This plays engine games for gens 1-3 and feeds each side's stream (header,
updates, requests) to that class as the façade sends it, collecting every line it rejects. It also
checks that the case Kakuna hit (a Pokemon knocked out in the step it switched in) actually occurs.
"""
from __future__ import annotations

import inspect
import logging
import random

import pytest

pytest.importorskip("engine")
metamon_battle = pytest.importorskip("metamon.env.metamon_battle")

from battle_bot.h2h import new_game              # noqa: E402
from battle_bot.search import base_action        # noqa: E402
from bridge.engine_battle import EngineBattle    # noqa: E402
from bridge.server import FORMATS                # noqa: E402

NAMES = ("Alice", "Bob")
SKIP = {"", "t:", "init"}                         # no information; handled outside parse_message by the client


def _battle_class():
    found = [c for _, c in inspect.getmembers(metamon_battle, inspect.isclass)
             if c.__module__ == metamon_battle.__name__
             and hasattr(c, "parse_message") and hasattr(c, "parse_request")]
    if not found:
        pytest.skip("no battle class with parse_message/parse_request in metamon.env.metamon_battle")
    return found[0]


def _client(cls, tag, side, gen):
    try:
        return cls(battle_tag=tag, username=NAMES[side], logger=logging.getLogger("bridge-test"),
                   gen=gen, save_replays=False)
    except TypeError as exc:
        pytest.skip(f"{cls.__name__}{inspect.signature(cls)} takes other arguments: {exc}")


def _feed(client, lines, failures, where):
    for line in lines:
        parts = line.split("|")
        if len(parts) < 2 or parts[1] in SKIP:
            continue
        try:
            client.parse_message(parts)
        except Exception as exc:
            failures.append(f"{where}: {line!r} -> {type(exc).__name__}: {exc}")


def _entered_and_fainted(lines) -> int:
    """Pokemon that switched in and fainted within the same step (the case Kakuna hit)."""
    entered = {l.split("|")[2] for l in lines if l.startswith(("|switch|", "|drag|"))}
    return sum(1 for l in lines if l.startswith("|faint|") and l.split("|")[2] in entered)


@pytest.mark.parametrize("gen", [1, 2, 3])
def test_metamon_parser_accepts_facade_streams(gen):
    cls = _battle_class()
    fmt = FORMATS[f"gen{gen}ou"]
    rng, failures, steps, hard_cases = random.Random(gen), [], 0, 0
    for n in range(12):
        b, _, _ = new_game(f"gen{gen}_ou", 0.0, 7_700_500 + 100 * gen + n)
        eb = EngineBattle(b)
        eb.set_usernames(NAMES)
        tag = f"battle-gen{gen}ou-{n}"
        clients = [_client(cls, tag, s, gen) for s in (0, 1)]
        header = ["|init|battle", f"|title|{NAMES[0]} vs. {NAMES[1]}", f"|j|☆{NAMES[0]}", f"|j|☆{NAMES[1]}",
                  "|gametype|singles", f"|player|p1|{NAMES[0]}|1|", f"|player|p2|{NAMES[1]}|1|",
                  f"|gen|{gen}", f"|tier|{fmt.name}", *[f"|rule|{r}" for r in fmt.rules], "|", "|t:|0",
                  f"|teamsize|p1|{eb.sizes[0]}", f"|teamsize|p2|{eb.sizes[1]}"]
        for s in (0, 1):
            _feed(clients[s], header + eb.updates(s), failures, f"{tag} p{s + 1} start")
        for step in range(400):
            if eb.ended:
                break
            choices = {}
            for s in (0, 1):
                req = eb.request(s)
                if req is None:
                    continue
                req["side"]["name"] = NAMES[s]
                req["rqid"] = 2 * step + s + 2
                try:
                    clients[s].parse_request(req)
                except Exception as exc:
                    failures.append(f"{tag} p{s + 1} request {step}: {type(exc).__name__}: {exc}")
                if req.get("wait"):
                    continue
                legal = eb.views[s]._last[0].actions
                a = rng.choice(legal) if rng.random() < 0.3 else base_action(b, s, "greedy", rng)
                if a is not None:
                    choices[s] = eb.views[s].choice_for(a)
            eb.commit(choices)
            steps += 1
            for s in (0, 1):
                lines = eb.updates(s)
                if s == 0:
                    hard_cases += _entered_and_fainted(lines)
                for line in lines:
                    if line.startswith(("|switch|", "|drag|")) and line.split("|")[-1].startswith("0"):
                        failures.append(f"{tag} p{s + 1} step {step}: enters fainted: {line!r}")
                _feed(clients[s], ["|", "|t:|0", *lines], failures, f"{tag} p{s + 1} step {step}")
        # The ending (|win| / |tie) is not fed: Metamon's player handles it outside the battle's parser
        # (won_by needs state the player sets), and those lines are identical to real Showdown's.
    assert steps > 100
    assert hard_cases >= 3, f"only {hard_cases} switch-in-and-faint steps; raise the random share"
    assert not failures, f"{len(failures)} lines rejected; first ones:\n" + "\n".join(failures[:8])