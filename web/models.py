"""Registries for the pluggable helpers the interface offers, one per model slot.

Separate catalogs, because these are different jobs with different training
signals and different ways of being scored:

``SELECTORS``  -- build a team before the battle (roadmap model B).
``ANALYZERS``  -- infer *what the opponent has* (roadmap model C).
``PREDICTORS`` -- predict *what a human of rating R will click* (roadmap model G).
``VERIFIERS``  -- grade a claim about this public state (roadmap model V).
``METAS``      -- usage distribution for this ruleset (roadmap model J).

``PREDICTORS`` is not merged into ``ANALYZERS``: a perfect set inference says
nothing about which of those moves a given player will pick. ``VERIFIERS`` do
not play or infer. ``METAS`` run before the battle.

Every entry is a class with ``id`` / ``name`` / ``description`` / ``available``.
Unavailable entries are still listed so the interface can show the slot and grey
it out, exactly like ``TrainedSearchBot`` in ``bots.py`` (greyed out without
PyTorch or its checkpoint).
"""

from __future__ import annotations

from typing import Any

from heuristics.analysis import HeuristicAnalyzer, ModelAnalyzer
from heuristics.meta import HeuristicMeta, ModelMeta
from heuristics.predict import HeuristicPredictor, ModelPredictor
from heuristics.select import HeuristicSelector, ModelSelector, RandomSelector
from heuristics.verify import HeuristicVerifier, ModelVerifier


# Order is the order the interface shows them in.
SELECTORS = {s.id: s for s in (RandomSelector, HeuristicSelector, ModelSelector)}
ANALYZERS = {a.id: a for a in (HeuristicAnalyzer, ModelAnalyzer)}
PREDICTORS = {p.id: p for p in (HeuristicPredictor, ModelPredictor)}
VERIFIERS = {v.id: v for v in (HeuristicVerifier, ModelVerifier)}
METAS = {m.id: m for m in (HeuristicMeta, ModelMeta)}


def _catalog(registry: dict[str, Any]) -> list[dict]:
    return [{"id": c.id, "name": c.name, "description": c.description,
             "available": bool(getattr(c, "available", True)),
             **({"kind": c.kind} if hasattr(c, "kind") else {})}
            for c in registry.values()]


def selector_catalog() -> list[dict]:
    return _catalog(SELECTORS)


def analyzer_catalog() -> list[dict]:
    return _catalog(ANALYZERS)


def predictor_catalog() -> list[dict]:
    return _catalog(PREDICTORS)


def verifier_catalog() -> list[dict]:
    return _catalog(VERIFIERS)


def meta_catalog() -> list[dict]:
    return _catalog(METAS)
