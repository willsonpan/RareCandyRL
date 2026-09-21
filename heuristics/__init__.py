"""Algorithmic (non-learned) baselines for the roadmap's model slots.

``score.py``    battle policy heuristics (model A's baseline)
``bots.py``     wraps them in the bot protocol used by the web interface
``select.py``   team selection / set building (model B's baseline)
``analysis.py`` opponent set inference from public information (model C's baseline)

Predicting a *human's* next action (model G) is a separate job and has no
heuristic baseline here; see ``PREDICTORS`` in ``web/models.py``.
"""

from .analysis import HeuristicAnalyzer, ModelAnalyzer, analyze
from .bots import GreedyBot, HeuristicBot, MaxDamageBot
from .score import pick, score_action
from .select import HeuristicSelector, ModelSelector, RandomSelector, build_team, heuristic_set, team_score

__all__ = [
    "GreedyBot",
    "HeuristicAnalyzer",
    "HeuristicBot",
    "HeuristicSelector",
    "MaxDamageBot",
    "ModelAnalyzer",
    "ModelSelector",
    "RandomSelector",
    "analyze",
    "build_team",
    "heuristic_set",
    "pick",
    "score_action",
    "team_score",
]
