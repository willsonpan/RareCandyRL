"""Replayable game records for the RL training data: a whole game in a few KB, every position re-creatable.

The engine is deterministic given the battle seed and the actions, so a game is stored as its rules, both teams, the
battle seed and the actions of every ``Battle.step`` - not as feature vectors. ``replay`` re-creates every position
without running any policy (fast), so the network's inputs can change later without collecting the games again.
Labels (e.g. oracle.py branch labels: the value of every legal action at a position) are stored with their step.
On-policy games (RL stage) also store ``player``: the seat of the policy being trained (None in other games).

Shards: ``shard-XXXXX.jsonl.gz``, one JSON record per line, written atomically (a crash never leaves half a shard).
No PyTorch needed.
"""

from __future__ import annotations

import gzip
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator

from engine import Battle, Dex, Rules
from engine.actions import Action
from engine.state import PokemonSet

FORMAT_VERSION = 1
Policy = Callable[[Battle, int], "Action | None"]
Labeler = Callable[[Battle, int, int], "dict | None"]      # (battle, side, step) -> label to store, or None


def action_to_list(a: Action) -> list:
    return [a.kind, a.index, a.move_id, a.item_id]


def action_from_list(x: list) -> Action:
    return Action(x[0], int(x[1]), x[2], x[3])


@dataclass
class GameRecord:
    seed: int                    # battle seed (BattleRNG): with the actions, it determines the whole game
    rules: dict                  # Rules.to_dict()
    teams: list                  # [[PokemonSet.to_dict(), ...] of side 0, [...] of side 1]
    policies: list               # behaviour spec of each side (behavior.py)
    steps: list = field(default_factory=list)       # per Battle.step: [[side, action], ...] of the sides that acted
    labels: list = field(default_factory=list)      # e.g. oracle labels: {"step", "side", "actions", "q", "se", ...}
    ended: bool = False
    winner: int | None = None
    turns: int = 0
    final_hp: list = field(default_factory=list)    # [[hp of each Pokemon] of side 0, of side 1]: a replay checksum
    player: int | None = None                       # on-policy games: seat of the policy being trained (else None)
    search: list = field(default_factory=list)      # on-policy games: the player's search results, one per decision:
                                                    # {"step", "side", "actions", "q", "se", "n", "best", "default"}
    version: int = FORMAT_VERSION

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, line: str) -> "GameRecord":
        return cls(**json.loads(line))


def _final_hp(battle: Battle) -> list:
    return [[p.hp for p in side.team] for side in battle.sides]


def new_battle(record: GameRecord) -> Battle:
    """The started battle of a record (the same construction for playing and replaying)."""
    rules = Rules.from_dict(record.rules)
    dex = Dex.load(rules.gen, rules.chart)
    teams = [[PokemonSet.from_dict(d) for d in team] for team in record.teams]
    battle = Battle(dex, teams[0], teams[1], seed=record.seed, rules=rules, log=False)
    battle.start()
    return battle


def play_game(rules: Rules, teams: list, seed: int, policies: list[Policy], specs: list[str],
              label: Labeler | None = None, max_steps: int = 5000, player: int | None = None) -> GameRecord:
    """Play one game with ``policies[side]`` and record it. ``label(battle, side, step)`` runs before every step for
    both sides; whatever it returns (if not None) is stored in ``record.labels``. It must not change the battle.
    ``player``: the seat of the policy being trained, stored in the record (on-policy games)."""
    rec = GameRecord(seed=seed, rules=rules.to_dict(), teams=[[p.to_dict() for p in team] for team in teams],
                     policies=list(specs), player=player)
    battle = new_battle(rec)
    while not battle.ended and len(rec.steps) < max_steps:
        step = len(rec.steps)
        if label is not None:
            for side in (0, 1):
                lab = label(battle, side, step)
                if lab is not None:
                    rec.labels.append(lab)
        choices = {}
        for side in (0, 1):
            action = policies[side](battle, side)
            if action is not None:
                choices[side] = action
        battle.step(choices)
        rec.steps.append([[side, action_to_list(a)] for side, a in sorted(choices.items())])
    rec.ended, rec.winner, rec.turns, rec.final_hp = battle.ended, battle.winner, battle.turn, _final_hp(battle)
    return rec


def replay(record: GameRecord) -> Iterator[tuple[int, Battle]]:
    """Yield (step index, battle before that step) for every step, then (number of steps, final battle).
    The same Battle object is advanced in place after each yield: clone it to keep a position."""
    battle = new_battle(record)
    for i, step in enumerate(record.steps):
        yield i, battle
        battle.step({int(side): action_from_list(a) for side, a in step})
    yield len(record.steps), battle


def replays_exactly(record: GameRecord) -> bool:
    """Whether replaying the record ends in the recorded result (ended, winner, turn and every Pokemon's HP)."""
    final = None
    for _, final in replay(record):
        pass
    return (final is not None and final.ended == record.ended and final.winner == record.winner
            and final.turn == record.turns and _final_hp(final) == record.final_hp)


def write_shard(path: str | Path, records: Iterable[GameRecord]) -> int:
    """Write records to a gzip JSON-lines shard atomically; returns how many."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    n = 0
    with gzip.open(tmp, "wt", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(rec.to_json() + "\n")
            n += 1
    os.replace(tmp, path)
    return n


def read_shard(path: str | Path) -> Iterator[GameRecord]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield GameRecord.from_json(line)


def shard_paths(folder: str | Path) -> list[Path]:
    """Every finished shard of a folder, in order (half-written .tmp files are skipped)."""
    return sorted(Path(folder).glob("shard-*.jsonl.gz"))