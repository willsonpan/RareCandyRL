"""The battle bot's learned parts (model slot A). Stages and results: README.md, section "Battle bot".

Stage 1, the original plan (kept; not in the lobby): a policy network, trained by behaviour cloning, then PPO self-play.
    collect_bc.py   GreedyBot teacher games -> compressed shards (data.py)
    train_bc.py     behaviour cloning (clone.py) -> checkpoints/bc_*.pt
    train_ppo.py    PPO self-play with an opponent pool (ppo.py, pool.py) -> checkpoints/ppo/latest.pt
    compare.py      win rates against Greedy / Max Damage / Random (eval.py); train_eval.py: JSON report
    agent.py        LearnedBot

Stages 2-5 (search, the value network V, RL on the bot's own games, opponent-set inference): the modules
search.py, search_eval.py, paired.py, h2h.py; oracle.py, records.py, collect_rl.py, rl_dataset.py, vq_net.py,
train_vq.py, gate.py; infer_data.py, infer_net.py, train_infer.py, infer_analyzer.py.

Building blocks: features.py (observation / rules / action encoding), model.py (BattleNet), rollout.py (playing and
recording games). Hard rule: a policy only sees ``engine.observe(battle, side)`` and the ``Request``.
"""

from __future__ import annotations

__all__ = ["BattleNet", "LearnedBot", "OpponentPool"]


def __getattr__(name: str):
    """Load the PyTorch parts on first use, so torch-free modules (search.py, search_eval.py) import without it."""
    if name == "LearnedBot":
        from .agent import LearnedBot
        return LearnedBot
    if name == "BattleNet":
        from .model import BattleNet
        return BattleNet
    if name == "OpponentPool":
        from .pool import OpponentPool
        return OpponentPool
    raise AttributeError(f"module 'battle_bot' has no attribute {name!r}")
