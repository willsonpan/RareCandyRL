"""Real-Showdown bot client, part 2: our bot as a poke-env player.

    # the façade (engine backend) with the ground-truth log, then the client against it
    python -m bridge.server --backend engine --port 8001 --formats gen3ou --state-log truth.jsonl
    python -m bridge.bot_client --server ws://localhost:8001/showdown/websocket --team TEAM --opp-team TEAM2 \\
        --battles 20 --spec greedy --view-log view.jsonl

    # real Showdown (the Mac's node server on port 8000)
    python -m bridge.bot_client --server ws://localhost:8000/showdown/websocket --team TEAM --opp-team TEAM2 \\
        --battles 5 --spec greedy

Every decision: bridge.bot_state.view_battle rebuilds the engine Battle from poke-env's battle, the bot's policy
(battle_bot.h2h.make_bot, the same spec as our head-to-heads) chooses an engine Action on that view, and order_for maps
it to a poke-env order. --view-log writes the rebuilt view of each decision (observe, our side 0) for bridge/bot_check.py.

The opponent in this module is poke-env's RandomPlayer (for the fidelity check); the 4.0c matchups use Metamon's agents.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
from collections import Counter

from poke_env.player import Player, RandomPlayer
from poke_env.ps_client.account_configuration import AccountConfiguration
from poke_env.ps_client.server_configuration import ServerConfiguration
from poke_env.teambuilder import Teambuilder

from bridge.bot_state import order_for, view_battle
from bridge.teams import to_id
log = logging.getLogger("bridge.bot_client")


class PackedTeam(Teambuilder):
    """A team that is already in Showdown's packed format (the team files are). poke-env's ConstantTeambuilder
    keeps the parsed team only for text input, so a packed team needs this: it yields the string unchanged."""

    def __init__(self, packed: str):
        self.packed = packed

    def yield_team(self) -> str:
        return self.packed


class BotPlayer(Player):
    """Our bot on a Showdown server. ``policy`` is built once from ``spec`` (battle_bot.h2h.make_bot)."""

    def __init__(self, *, spec: str, own_team_dicts: list[dict], dex, rules, fmt: str, seed: int,
                 view_log: str | None = None, **kwargs):
        super().__init__(**kwargs)
        from battle_bot.h2h import make_bot
        self.spec, self.own_team, self.fmt, self.seed = spec, own_team_dicts, fmt, seed
        self.policy = make_bot(spec, dex, rules, seed)
        self.view_log = view_log
        self.step = 0
        self.stats: Counter = Counter()
        self.pp_used: dict[str, Counter] = {}        # battle tag -> (species id, move id) -> our moves used

    async def _handle_battle_message(self, split_messages):
        """poke-env keeps the PP of our benched Pokemon as its last request said; it does not count the moves they
        used while active. Count our |move| lines here, before poke-env sees them."""
        self._count_own_moves(split_messages)
        await super()._handle_battle_message(split_messages)

    def _count_own_moves(self, split_messages) -> None:
        if not split_messages or not split_messages[0] or not split_messages[0][0].startswith(">battle"):
            return
        tag = split_messages[0][0][1:]
        battle = self._battles.get(tag)
        role = getattr(battle, "player_role", None) if battle is not None else None
        if not role:
            return
        used = self.pp_used.setdefault(tag, Counter())
        for m in split_messages[1:]:
            if not (len(m) > 3 and m[1] == "move" and m[2].split(":")[0].startswith(role) and ": " in m[2]):
                continue
            if any(t.startswith("[from]") for t in m[4:]):
                continue                      # a called move (Sleep Talk) or a locked turn (Solar Beam): no PP spent
            nick = m[2].split(": ", 1)[1]
            mon = (getattr(battle, "team", None) or {}).get(f"{role}: {nick}")
            species = to_id(getattr(mon, "species", None) or nick)          # bot_state reads the counts by species
            n = 1
            foe = getattr(battle, "opponent_active_pokemon", None)
            target = m[4] if len(m) > 4 else ""
            if foe is not None and to_id(getattr(foe, "ability", None) or "") == "pressure" \
                    and target and not target.startswith(role):
                n = 2                          # Pressure: a move aimed at its holder costs one more PP
            used[(species, to_id(m[3]))] += n

    def choose_move(self, battle):
        from engine import observe
        view = view_battle(battle, self.own_team, self.fmt, seed=self.seed * 100_003 + self.step,
                           pp_used=self.pp_used.get(battle.battle_tag, Counter()))
        action = self.policy(view, 0, self.step)
        self.step += 1
        self.stats["decisions"] += 1
        if self.view_log:
            row = {"room": battle.battle_tag, "turn": battle.turn, "user": self.username, "observe": observe(view, 0)}
            with open(self.view_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, default=str) + "\n")
        mapped = order_for(action, view, battle) if action is not None else None
        if mapped is None:
            self.stats["fallback"] += 1
            if action is not None and action.kind == "switch":
                # diagnose: which Pokemon the view meant, and what Showdown offers
                self.stats["switch_fallback"] += 1
                target = view.sides[0].team[action.index]
                log.warning("switch fallback on turn %s: view target %s (fainted %s, active %s); Showdown switches %s; "
                            "Showdown team %s; our active trapped in view: %s",
                            battle.turn, target.species.id, target.fainted, target.is_active,
                            [p.species for p in battle.available_switches],
                            [(p.species, p.fainted, p.active) for p in battle.team.values()],
                            bool(view.sides[0].active and view.is_trapped(view.sides[0].active)))
            log.warning("no poke-env order for %s on turn %s; sending the default", action, battle.turn)
            return self.choose_default_move()
        _, obj = mapped
        self.stats["ordered"] += 1
        return self.create_order(obj)


async def run(args) -> dict:
    """Our bot on a Showdown server, in one of three ways:
    - default: it challenges poke-env's RandomPlayer (the fidelity check);
    - ``--opp-spec``: it challenges a second BotPlayer with that spec and the team ``--opp-team`` (Greedy, MaxDamage);
    - ``--accept USER``: it accepts ``--battles`` challenges from USER (Kakuna, a Metamon agent that challenges us).
    ``--username`` gives our account a fixed name (the Metamon agent challenges it by name)."""
    from bridge.engine_battle import _rules_and_dex
    from bridge.team_audit import packed_from_file
    from bridge.teams import unpack
    rules, dex, _ = _rules_and_dex(args.format)
    from pathlib import Path
    own_packed = packed_from_file(Path(args.team))
    opp_packed = packed_from_file(Path(args.opp_team))
    server = ServerConfiguration(args.server, None)
    account = AccountConfiguration(args.username, None) if args.username else None
    bot = BotPlayer(spec=args.spec, own_team_dicts=unpack(own_packed), dex=dex, rules=rules, fmt=args.format,
                    seed=args.seed, view_log=args.view_log, battle_format=args.format, team=PackedTeam(own_packed),
                    server_configuration=server, max_concurrent_battles=1, account_configuration=account)
    if args.accept:
        await bot.accept_challenges(args.accept, args.battles)
        opp = None
    elif args.opp_spec:
        opp = BotPlayer(spec=args.opp_spec, own_team_dicts=unpack(opp_packed), dex=dex, rules=rules, fmt=args.format,
                        seed=args.seed + 1, battle_format=args.format, team=PackedTeam(opp_packed),
                        server_configuration=server, max_concurrent_battles=1)
        await bot.battle_against(opp, n_battles=args.battles)
    else:
        opp = RandomPlayer(battle_format=args.format, team=PackedTeam(opp_packed), server_configuration=server,
                           max_concurrent_battles=1)
        await bot.battle_against(opp, n_battles=args.battles)
    won = sum(1 for b in bot.battles.values() if b.won)
    lost = sum(1 for b in bot.battles.values() if b.lost)
    result = {"battles": len(bot.battles), "won": won, "lost": lost, "stats": dict(bot.stats), "spec": args.spec}
    if opp is not None and args.opp_spec:
        result["opp_spec"] = args.opp_spec
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", required=True, help="websocket URL, e.g. ws://localhost:8000/showdown/websocket")
    ap.add_argument("--team", required=True, help="our team file (packed, as in Metamon's team sets)")
    ap.add_argument("--opp-team", required=True, help="the random player's team file")
    ap.add_argument("--battles", type=int, default=1)
    ap.add_argument("--spec", default="greedy", help="bot spec (battle_bot.h2h.make_bot), e.g. greedy or search:sharp:...")
    ap.add_argument("--format", default="gen3ou")
    ap.add_argument("--seed", type=int, default=7_790_000)
    ap.add_argument("--opp-spec", default="", help="second BotPlayer with this spec (Greedy, MaxDamage) instead of RandomPlayer")
    ap.add_argument("--accept", default="", help="accept --battles challenges from this user (Kakuna) instead of challenging")
    ap.add_argument("--username", default="", help="our account name (needed when a Metamon agent challenges us by name)")
    ap.add_argument("--view-log", help="append each decision's rebuilt view (observe, side 0) to this file")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)
    result = asyncio.run(run(args))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
