"""Learned battle bot (model slot A): a rule-conditioned policy / value / belief network.

Status: SKELETON. Every function below raises ``NotImplementedError``; each docstring says what it must do
(Description), how (Pseudo-code) and which names it reads, calls and produces (Names).

Build order (each step only needs the ones before it):
    1. features.py   observation / rules / legal actions  ->  tensors, and action <-> index mapping
    2. model.py      BattleNet: encoders + policy, value and belief heads
    3. rollout.py    play games with any policies and record decision steps (Transitions)
    4. clone.py      behaviour cloning from the Greedy bot (warm start)
    5. pool.py       pool of past checkpoints to play against
    6. ppo.py        self-play PPO starting from the cloned net
    7. agent.py      LearnedBot: the bot protocol used by the web lobby and the evaluation scripts
    8. eval.py       win rates against Greedy / Max Damage / Random
    CLIs: train_bc.py, train_ppo.py, train_eval.py

Hard rule: a policy only ever sees ``engine.observe(battle, side)`` and the ``Request``; never the ``Battle``.
Labels taken from the simulator (for the belief head) are training targets only, never decision-time inputs.

Once implemented, set ``TrainedBot.available = True`` in ``web/bots.py`` (or register ``LearnedBot``) to play it.
"""

from __future__ import annotations

from .agent import LearnedBot
from .model import BattleNet
from .pool import OpponentPool

__all__ = ["BattleNet", "LearnedBot", "OpponentPool"]
