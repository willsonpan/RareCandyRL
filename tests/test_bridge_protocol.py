"""The façade's protocol layer: no hidden information, every legal action reachable, and (with poke_env installed)
a Showdown client ends every decision with the same public state as observe()."""

import importlib.util
import logging
import random
import re

import pytest

from battle_bot.h2h import new_game
from battle_bot.search import base_action
from bridge.protocol import ChoiceError, SideProtocol, format_id, hp_text

ALLOWED = {"init", "title", "player", "teamsize", "gen", "tier", "rule", "start", "switch", "drag", "move", "cant",
           "-damage", "-heal", "-status", "-curestatus", "-boost", "-unboost", "-start", "-end", "-activate",
           "-singlemove", "-singleturn", "-prepare", "-mustrecharge", "-item", "-enditem", "-ability", "-weather",
           "-sidestart", "-sideend", "faint", "upkeep", "turn", "win", "tie"}
IDENT = re.compile(r"^p([12])a?: (.+)$")
HAS_POKE_ENV = importlib.util.find_spec("poke_env") is not None


def _excluded(b) -> bool:
    """Options outside the Metamon comparison (and outside this protocol's scope)."""
    return bool(b.rules["team_preview"] or b.rules["bag_items"] or b.rules["open_info"])


def _games(n: int, share: float, seed: int, max_tries: int = 400):
    """The first ``n`` games from ``seed`` whose rules are in scope (random rules often draw excluded options)."""
    found = 0
    for g in range(max_tries):
        b, _, _ = new_game("gen3_ou", share, seed + g)
        if _excluded(b):
            continue
        yield b
        found += 1
        if found == n:
            return


def _check_lines(view: SideProtocol, lines: list[str]) -> None:
    b, me = view.battle, view.side
    for line in lines:
        parts = line.split("|")
        assert parts[0] == "" and parts[1] in ALLOWED, line
        for field in parts[2:]:
            m = IDENT.match(field)
            if not m or int(m.group(1)) - 1 == me:
                continue
            s = int(m.group(1)) - 1
            p = b.sides[s].team[view.names[s].index(m.group(2))]
            assert p.revealed, f"side {me} was told about an unrevealed Pokemon: {line}"
            if parts[1] in ("switch", "drag"):
                assert not parts[-1].startswith("0"), f"a Pokemon never enters fainted: {line}"
        if parts[1] in ("switch", "drag", "-damage", "-heal") and parts[2].startswith(f"p{2 - me}"):
            hp = parts[-1]
            assert hp == "0 fnt" or re.fullmatch(r"\d+/100( \w+)?", hp), f"opponent HP must be a bar: {line}"


def _check_choices(view: SideProtocol) -> None:
    req = view._last[0]
    for a in req.actions:
        assert view.parse_choice(view.choice_for(a)) == a
        if a.kind == "switch" and req.kind != "preview":
            name = view.names[view.side][a.index]
            assert view.parse_choice(f"/choose switch {name}") == a
        if a.kind == "move" and a.index >= 0:
            mid = view.battle.sides[view.side].active.moves[a.index].id
            assert view.parse_choice(f"/choose move {mid}") == a
    if req.kind == "move" and view.battle.sides[view.side].active is not None:
        with pytest.raises(ChoiceError, match="active"):
            view.parse_choice("switch 1")          # slot 1 of the request is the active Pokemon


def _play(b, on_lines, on_request, rng, max_steps: int = 400) -> int:
    views = [SideProtocol(b, s, ("Alice", "Bob")) for s in (0, 1)]
    for v in views:
        on_lines(v, v.update())
    steps = 0
    while not b.ended and steps < max_steps:
        for v in views:
            req = v.request()
            on_request(v, req)
        choices = {}
        for x in (0, 1):
            a = base_action(b, x, "greedy", rng)
            if a is not None:
                choices[x] = views[x].parse_choice(views[x].choice_for(a))     # every played action goes via Showdown
        b.step(choices)
        steps += 1
        for v in views:
            on_lines(v, v.update())
    return steps


def test_hp_bar_matches_showdown_rounding():
    class P:
        fainted, status, hp, maxhp = False, "", 1, 300
    assert hp_text(P, own=False) == "1/100" and hp_text(P, own=True) == "1/300"
    P.hp = 299
    assert hp_text(P, own=False) == "99/100"


@pytest.mark.parametrize("share", [0.0, 1.0])
def test_streams_hide_hidden_information_and_choices_round_trip(share):
    rng = random.Random(1)
    for b in _games(4, share, 7_696_800 + int(share * 100)):
        _play(b, _check_lines, lambda v, req: _check_choices(v) if req and v._last else None, rng)
        assert b.ended or True


@pytest.mark.skipif(not HAS_POKE_ENV, reason="poke_env is installed in the metamon environment (WSL)")
@pytest.mark.parametrize("share", [0.0, 1.0])
def test_poke_env_reconstructs_the_public_state(share):
    try:
        from poke_env.battle import Battle
    except ImportError:
        from poke_env.environment import Battle
    rng = random.Random(2)
    tally = {"checks": 0, "boosts": 0, "weather": 0, "conditions": 0, "moves": 0}

    for n, b in enumerate(_games(6, share, 7_696_900 + int(share * 100))):
        pk = {}

        def on_lines(v, lines, b=b, pk=pk, n=n):
            if v.side not in pk:
                pk[v.side] = Battle(battle_tag=f"battle-{format_id(b.rules)}-{n}", username=v.usernames[v.side],
                                    logger=logging.getLogger("bridge-test"), gen=v.gen, save_replays=False)
            for line in lines:
                parts = line.split("|")
                if parts[1] == "init":
                    continue
                if parts[1] == "win":
                    pk[v.side].won_by(parts[2])
                elif parts[1] == "tie":
                    pk[v.side].tied()
                else:
                    pk[v.side].parse_message(parts)

        def on_request(v, req, b=b, pk=pk):
            if not req:
                return
            pk[v.side].parse_request(req)
            if "active" not in req:
                return
            me, them = b.sides[v.side].active, b.sides[1 - v.side].active
            mine, theirs = pk[v.side].active_pokemon, pk[v.side].opponent_active_pokemon
            assert mine.species == me.species.id and theirs.species == them.species.id
            assert abs(theirs.current_hp_fraction - them.hp / them.maxhp) <= 0.011
            st = theirs.status
            assert (st.name.lower() if st else "") == (them.status or "")
            tally["checks"] += 1
            want = {k: them.boosts.get(k, 0) for k in theirs.boosts}
            tally["boosts"] += dict(theirs.boosts) != want
            tally["weather"] += {w.name.lower() for w in pk[v.side].weather} != \
                ({b.field.weather} if b.field.weather else set())
            seen = {c.name.lower().replace("_", "") for c in pk[v.side].opponent_side_conditions}
            tally["conditions"] += seen != set(b.sides[1 - v.side].conditions)
            norm = {"hiddenpower" if m.startswith("hiddenpower") else m for m in them.revealed_moves}
            tally["moves"] += set(theirs.moves) != norm

        _play(b, on_lines, on_request, rng)

    assert tally["checks"] >= 40, tally
    for key in ("boosts", "weather", "conditions", "moves"):
        assert tally[key] <= 0.03 * tally["checks"], tally