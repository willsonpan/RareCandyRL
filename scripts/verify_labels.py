"""Independent engine labels for verifier evaluation, never used by the UI.

Seeded rollouts read the real Battle for labels only. Damage labels measure
potential damage / maximum HP before the engine caps damage at remaining HP.
KO labels measure actual faints, including accuracy, status and Substitute.
These Monte Carlo labels are approximate; increase samples for benchmarks.
"""

from __future__ import annotations

import copy
import math

from engine.battle import ActiveMove
from engine.effects import MOVES
from engine.rng import BattleRNG


def _wilson(successes, samples):
    """95% Wilson interval for a sampled KO probability."""
    p, z = successes / samples, 1.96
    scale = 1 + z * z / samples
    center = (p + z * z / (2 * samples)) / scale
    radius = z * math.sqrt(p * (1 - p) / samples + z * z / (4 * samples * samples)) / scale
    return [max(0, center - radius), min(1, center + radius)]


def move_labels(battle, request, side=0, samples=32, seed=0):
    if samples < 1:
        raise ValueError("label samples must be positive")
    # Immutable Dex objects can be shared; all mutable battle state is cloned.
    shared = {id(battle.dex): battle.dex, id(battle.rules): battle.rules}
    for catalog in (battle.dex.species, battle.dex.moves, battle.dex.items,
                    battle.dex.abilities, battle.dex.natures):
        shared.update({id(value): value for value in catalog.values()})
    labels = []
    seen = set()
    for action in request.actions:
        mid = action.move_id
        if action.kind != "move" or mid in seen:
            continue
        seen.add(mid)
        data = battle.dex.moves[mid]
        if data.category == "Status":
            continue
        adjusted = ActiveMove(data)
        hook = MOVES.get(mid, {}).get("on_modify_move")
        if hook:
            hook(battle, battle.sides[side].active, adjusted)
        target = battle.sides[1 - side].active
        immune = battle.dex.type_immune(adjusted.type, target.types) and not adjusted.ignore_immunity
        stage = battle.dex.effectiveness(adjusted.type, target.types)
        effect = "immune" if immune else "se" if stage > 0 else "nve" if stage < 0 else "neutral"
        damage_samples = []
        ko_sum = 0
        for sample in range(samples):
            probe = copy.deepcopy(battle, dict(shared))
            probe.log_enabled = False
            probe.rng = BattleRNG(seed + sample)
            user, foe = probe.sides[side].active, probe.sides[1 - side].active
            potential = [0]
            original_damage = probe.damage

            def record_damage(target, amount, source=None, effect=None):
                if target is foe and probe.is_move_effect(effect):
                    potential[0] += max(0, int(amount))
                return original_damage(target, amount, source, effect)

            probe.damage = record_damage
            move = ActiveMove(data)
            if probe._before_move(user, move):
                probe.use_move(user, data)
            damage_samples.append(potential[0] / foe.maxhp)
            ko_sum += foe.fainted
        damage = sum(damage_samples) / samples
        # Approximate uncertainty of the mean, independent of verifier bounds.
        variance = sum((value - damage) ** 2 for value in damage_samples) / max(1, samples - 1)
        radius = 1.96 * math.sqrt(variance / samples)
        damage_interval = [max(0, damage - radius), damage + radius] if samples > 1 else [0, float("inf")]
        labels.append({"moveId": mid, "effect": effect, "damage": damage,
                       "damageInterval": damage_interval, "koChance": ko_sum / samples,
                       "koInterval": _wilson(ko_sum, samples), "samples": samples})
    return labels
