"""Algorithmic (non-learned) baselines for the roadmap's model slots.

``score.py``    battle policy heuristics (model A's baseline)
``bots.py``     wraps them in the bot protocol used by the web interface
``select.py``   team selection / set building (model B's baseline)
``analysis.py`` opponent set inference from public information (model C's baseline)
``verify.py``   process verifier for public claims (model V's baseline)
``predict.py``  rating-conditioned action predictor (model G's baseline)
``meta.py``     counterfactual usage / metagame (model J's baseline)
"""

from .analysis import HeuristicAnalyzer, ModelAnalyzer, analyze
from .bots import GreedyBot, HeuristicBot, MaxDamageBot
from .meta import HeuristicMeta, ModelMeta, predict_meta, sample_team
from .predict import HeuristicPredictor, ModelPredictor, predict as predict_action
from .score import pick, score_action, score_legal_actions
from .select import HeuristicSelector, ModelSelector, RandomSelector, build_team, heuristic_set, team_score
from .verify import HeuristicVerifier, ModelVerifier, check_claim, verify

__all__ = [
    "GreedyBot",
    "HeuristicAnalyzer",
    "HeuristicBot",
    "HeuristicMeta",
    "HeuristicPredictor",
    "HeuristicSelector",
    "HeuristicVerifier",
    "MaxDamageBot",
    "ModelAnalyzer",
    "ModelMeta",
    "ModelPredictor",
    "ModelSelector",
    "ModelVerifier",
    "RandomSelector",
    "analyze",
    "build_team",
    "check_claim",
    "heuristic_set",
    "pick",
    "predict_action",
    "predict_meta",
    "sample_team",
    "score_action",
    "score_legal_actions",
    "team_score",
    "verify",
]
