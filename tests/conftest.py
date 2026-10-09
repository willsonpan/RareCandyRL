import os

# Windows + Anaconda: MKL numpy and PyTorch each bring an OpenMP runtime; with both loaded in one test process the
# first threaded numpy routine can abort ("OMP: Error #15 ... libiomp5md.dll already initialized"). Tolerate it here.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import Action, Battle, Dex, PokemonSet  # noqa: E402
from engine.rng import BattleRNG  # noqa: E402


class NoLuckRNG(BattleRNG):
    """Deterministic RNG: events with probability > 1/2 happen, others never do; rolls are maximal."""

    def chance(self, numerator, denominator=1):
        return numerator / denominator > 0.5

    def range(self, lo, hi):
        return lo

    def randint(self, lo, hi):
        return lo

    def sample(self, seq):
        return seq[0]

    def shuffle(self, lst):
        pass

    def damage_roll(self, base):
        return base


@pytest.fixture(scope="session")
def dex():
    return Dex.load()


def mk(dex, species, moves, ability=None, item=None, evs=None, nature="hardy", level=100):
    sp = dex.species[species]
    e = {s: 0 for s in ("hp", "atk", "def", "spa", "spd", "spe")}
    if evs:
        e.update(evs)
    return PokemonSet(species=species, moves=list(moves), ability=ability or (sp.abilities[0] if sp.abilities else ""),
                      item=item, nature=nature, evs=e, level=level)


def make_battle(dex, team0, team1, luck=False, seed=1, **kw):
    b = Battle(dex, team0, team1, seed=seed, **kw)
    if not luck:
        b.rng = NoLuckRNG(seed)
    b.start()
    return b


def move_action(battle, side, move_id):
    for a in battle.legal_actions(side):
        if a.kind == "move" and a.move_id == move_id:
            return a
    raise AssertionError(f"{move_id} not legal for side {side}: {[str(a) for a in battle.legal_actions(side)]}")


def turn(battle, a0, a1=None):
    """Run one turn. a* may be a move id, an Action, or None (side not asked)."""
    choices = {}
    for side, a in ((0, a0), (1, a1)):
        if a is None:
            continue
        if isinstance(a, str):
            a = move_action(battle, side, a)
        choices[side] = a
    battle.step(choices)
    return battle


@pytest.fixture
def helpers():
    return {"mk": mk, "make_battle": make_battle, "turn": turn, "move_action": move_action, "Action": Action}


# ---------------------------------------------------------------- battle_bot fixtures (tests/test_bb_*.py)
# Imports are inside the fixtures so the rest of the suite runs without PyTorch.
@pytest.fixture(scope="session")
def bb_dex():
    return Dex.load()


@pytest.fixture
def bb_indexer(bb_dex):
    from battle_bot.features import ActionIndexer
    return ActionIndexer(bb_dex)


@pytest.fixture
def bb_net(bb_indexer):
    """A small untrained BattleNet with a belief head (skips while model.py is a skeleton)."""
    import torch
    from bb_helpers import needs
    from battle_bot.features import OBS_DIM
    from battle_bot.model import BattleNet
    from engine import Rules
    torch.manual_seed(0)
    return needs(BattleNet, OBS_DIM, Rules.vector_size(), bb_indexer.n_actions, latent_dim=64,
                 belief_dim=bb_indexer.n_actions)


@pytest.fixture
def bb_checkpoint(bb_net, tmp_path):
    """Path of a saved untrained net (skips while BattleNet.save is a skeleton)."""
    from bb_helpers import needs
    path = tmp_path / "net.pt"
    needs(bb_net.save, str(path))
    return str(path)
