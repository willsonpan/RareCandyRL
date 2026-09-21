"""Registries for the pluggable helpers the interface offers, one per model slot.

Three separate catalogs, because these are three different jobs with three
different training signals and three different ways of being scored:

``SELECTORS``  -- build a team before the battle (roadmap model B: masked set
                  completion). Scored by the win rate of the teams it builds.
``ANALYZERS``  -- infer *what the opponent has* from public information
                  (roadmap model C: set-inference belief tracker). Scored
                  against the opponent's real team once the battle is over.
``PREDICTORS`` -- predict *what a human will do next*, conditioned on their
                  rating (roadmap model G: rating-calibrated behaviour clone).
                  Scored by how often it matches the action a human actually
                  chose, which is unrelated to whether that action was good.

``PREDICTORS`` is deliberately not merged into ``ANALYZERS``: a perfect set
inference says nothing about which of those moves a given player will pick, and
a perfect human predictor does not have to know the hidden set. They also draw
on different data (battle logs vs rated human replays), so mixing them would
make both impossible to evaluate.

Every entry is a class with ``id`` / ``name`` / ``description`` / ``available``.
Unavailable entries are still listed so the interface can show the slot and grey
it out, exactly like ``TrainedBot`` in ``bots.py``.
"""

from __future__ import annotations

from typing import Any

from heuristics.analysis import HeuristicAnalyzer, ModelAnalyzer
from heuristics.select import HeuristicSelector, ModelSelector, RandomSelector


class ModelPredictor:
    """Placeholder for the rating-conditioned human action predictor (G).

    Not an opponent analyzer: this one answers "what would a 1500-rated player
    click here?", which needs human replay data and is scored on action match
    rate rather than on set accuracy.
    """

    id = "model"
    name = "Human predictor"
    kind = "behaviour"
    description = "Rating-conditioned prediction of a human's next action. Needs human replay data; not trained yet."
    available = False

    def predict(self, observation: dict[str, Any], request, dex, rules=None) -> dict[str, Any]:
        raise NotImplementedError("no human predictor has been trained yet")


# Order is the order the interface shows them in.
SELECTORS = {s.id: s for s in (RandomSelector, HeuristicSelector, ModelSelector)}
ANALYZERS = {a.id: a for a in (HeuristicAnalyzer, ModelAnalyzer)}
PREDICTORS = {p.id: p for p in (ModelPredictor,)}


def _catalog(registry: dict[str, Any]) -> list[dict]:
    return [{"id": c.id, "name": c.name, "description": c.description,
             "available": bool(getattr(c, "available", True)),
             **({"kind": c.kind} if hasattr(c, "kind") else {})}
            for c in registry.values()]


def selector_catalog() -> list[dict]:
    """Team builders offered in the team builder."""
    return _catalog(SELECTORS)


def analyzer_catalog() -> list[dict]:
    """Opponent set-inference helpers offered during a battle."""
    return _catalog(ANALYZERS)


def predictor_catalog() -> list[dict]:
    """Human action predictors -- a separate slot from the analyzers."""
    return _catalog(PREDICTORS)
