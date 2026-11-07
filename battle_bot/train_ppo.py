"""Command line for steps 5-6 (self-play PPO), starting from the cloned net.

    python -m battle_bot.train_ppo --init checkpoints/bc_gen3ou.pt --updates 300 --hp-reward 0.2
    python -m battle_bot.train_ppo --init checkpoints/bc_gen3ou.pt --updates 20 --current-prob 0 --heuristic-prob 1
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import random
from pathlib import Path

import torch

from engine import Dex, Rules

from battle_bot.features import MAX_TEAM, OBS_DIM, ActionIndexer
from battle_bot.model import BattleNet
from battle_bot.pool import BOT_CHOICES, OpponentPool
from battle_bot.ppo import PPOConfig, PPOTrainer
from battle_bot.rulesets import sampled_rules


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PPO self-play for the battle bot")
    p.add_argument("--init", type=str, default="checkpoints/bc.pt",
                   help="BC (or prior) checkpoint to start from")
    p.add_argument("--updates", type=int, default=1000)
    p.add_argument("--games-per-update", type=int, default=256,
                   help="games per update (even number: games come in pairs with the learner on each side); "
                        "the gradient is noisy, so bigger batches are the most reliable way to learn")
    p.add_argument("--checkpoint-every", type=int, default=25,
                   help="save ppo-NNNNN.pt and add it to the opponent pool every N updates")
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints/ppo",
                   help="output folder: latest.pt, best.pt (best evaluation so far), ppo-NNNNN.pt, train_log.csv")
    p.add_argument("--pool-size", type=int, default=20)
    p.add_argument("--current-prob", type=float, default=0.1,
                   help="share of games against the current net (pure self-play)")
    p.add_argument("--heuristic-prob", type=float, default=0.7,
                   help="share of games against the heuristic bots (the rest: past checkpoints). Mirror games "
                        "teach nothing about beating Greedy, so most games are against it")
    p.add_argument("--random-rules-share", type=float, default=0.0,
                   help="share of games under a sampled rule set instead of gen 3 OU")
    p.add_argument("--lr", type=float, default=3e-5, help="learning rate (fine-tuning a cloned net needs a small one)")
    p.add_argument("--ppo-epochs", type=int, default=4, help="passes over each batch of games")
    p.add_argument("--minibatch-size", type=int, default=512)
    p.add_argument("--entropy-coef", type=float, default=0.001, help="exploration bonus")
    p.add_argument("--target-kl", type=float, default=0.02,
                   help="stop an update's passes once the policy moved this far (0 = never stop early)")
    p.add_argument("--value-warmup", type=int, default=5,
                   help="first updates train only the value head (the critic must first adapt to the shaped reward)")
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--workers", type=int, default=max(0, min(8, (mp.cpu_count() or 2) - 1)),
                   help="worker processes playing the games in parallel (0 or 1 = play in the main process)")
    p.add_argument("--heuristic-bots", nargs="+", default=["greedy", "greedy", "greedy", "maxdamage"],
                   choices=list(BOT_CHOICES),
                   help="heuristic opponents to draw from (repeat a name to weight it, e.g. greedy greedy maxdamage)")
    p.add_argument("--anchor-kl", type=float, default=0.02,
                   help="penalty on drifting away from the starting (cloned) policy; 0 = off")
    p.add_argument("--eval-every", type=int, default=10,
                   help="evaluate against the heuristic bots every N updates (0 = never); logged to train_log.csv")
    p.add_argument("--eval-games", type=int, default=200,
                   help="games per evaluation opponent (100 games have +-9 points of noise, 200 about +-7)")
    p.add_argument("--eval-bots", nargs="+", default=["greedy", "maxdamage"], choices=list(BOT_CHOICES))
    p.add_argument("--faint-reward", type=float, default=0.0,
                   help="optional shaping: + this per opposing faint, - per own faint (e.g. 0.05; 0 = off)")
    p.add_argument("--hp-reward", type=float, default=0.0,
                   help="potential-based shaping on (our HP fractions - theirs); keeps the optimal policy, gives the "
                        "critic a dense baseline (e.g. 0.2; 0 = off)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                   help="device for the PPO update (games are played on the CPU)")
    return p.parse_args(argv)


def make_rules_sampler(seed: int = 0, random_share: float = 0.0, bag_item_kinds: int | None = None):
    """Return a function giving the rules for each training game: gen 3 OU, or (``random_share`` of the time)
    a sampled rule set - with bag items off unless the action layout has bag-item slots."""
    rng = random.Random(seed)

    def sample() -> Rules:
        if random_share > 0 and rng.random() < random_share:
            return sampled_rules(rng, bag_item_kinds)
        return Rules(preset="gen3_ou")

    return sample


def eval_rules_for(args: argparse.Namespace, n: int = 64) -> list[Rules]:
    """Fixed rules for the periodic evaluation: gen 3 OU, or (when training mostly on random rules) the same
    sampled rule sets every time."""
    if args.random_rules_share < 0.5:
        return [Rules(preset="gen3_ou")]
    sample = make_rules_sampler(12345, 1.0)
    return [sample() for _ in range(n)]


def _indexer_for(net: BattleNet, dex: Dex, source: str) -> ActionIndexer:
    """The action layout the checkpoint was trained with (bag-item slots read from its n_actions)."""
    n = net.config["n_actions"]
    base = ActionIndexer(dex).n_actions
    indexer = ActionIndexer(dex, max_bag_item_kinds=(n - base) // MAX_TEAM or None)
    if indexer.n_actions != n:
        raise SystemExit(f"{source} has {n} actions, which no ActionIndexer layout gives")
    return indexer


def _config(args: argparse.Namespace) -> PPOConfig:
    """PPOConfig from the arguments."""
    return PPOConfig(n_games_per_update=args.games_per_update, lr=args.lr, ppo_epochs=args.ppo_epochs,
                     minibatch_size=args.minibatch_size, entropy_coef=args.entropy_coef, clip_eps=args.clip_eps,
                     seed=args.seed, target_kl=args.target_kl, value_warmup_updates=args.value_warmup,
                     workers=args.workers, faint_reward=args.faint_reward, hp_reward=args.hp_reward,
                     anchor_kl_coef=args.anchor_kl, eval_every=args.eval_every, eval_games=args.eval_games,
                     eval_bots=tuple(args.eval_bots), device=args.device)


def main(argv: list[str] | None = None) -> None:
    """Load the starting net, build the pool and trainer, and train."""
    args = parse_args(argv)
    if args.current_prob < 0 or args.heuristic_prob < 0 or args.current_prob + args.heuristic_prob > 1:
        raise SystemExit("--current-prob and --heuristic-prob must be >= 0 and add up to at most 1")
    if args.games_per_update % 2:
        raise SystemExit("--games-per-update must be even (games are played in pairs, one per side)")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dex = Dex.load()
    net = BattleNet.load(args.init, map_location="cpu")
    if net.config["obs_dim"] != OBS_DIM:
        raise SystemExit(f"{args.init} was trained with {net.config['obs_dim']} observation numbers but features.py "
                         f"now gives {OBS_DIM}; collect the teacher data and clone again (see the Reproduce section of README.md)")
    indexer = _indexer_for(net, dex, args.init)
    pool = OpponentPool(max_size=args.pool_size, current_prob=args.current_prob,
                        heuristic_prob=args.heuristic_prob, rng=random.Random(args.seed),
                        heuristic_bots=tuple(args.heuristic_bots))
    cfg = _config(args)
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    print(f"PPO from {args.init}: {indexer.n_actions} actions, {args.updates} updates x {args.games_per_update} games, "
          f"opponents current {args.current_prob:.0%} / heuristic {args.heuristic_prob:.0%} / past rest, "
          f"random rules {args.random_rules_share:.0%}, heuristic bots {' '.join(args.heuristic_bots)}, "
          f"{args.workers} workers, anchor KL {args.anchor_kl}, hp reward {args.hp_reward}, faint reward "
          f"{args.faint_reward}, lr {args.lr}, eval every {args.eval_every} -> {args.checkpoint_dir}",
          flush=True)
    trainer = PPOTrainer(net, dex, indexer, pool, cfg)
    trainer.train(args.updates,
                  make_rules_sampler(args.seed, args.random_rules_share, len(indexer.bag_item_ids) or None),
                  checkpoint_every=args.checkpoint_every, checkpoint_dir=args.checkpoint_dir,
                  eval_rules=eval_rules_for(args))


if __name__ == "__main__":
    main()