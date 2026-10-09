"""Step 6 - PPO: improve the cloned net by playing against itself, past versions and heuristic bots.

The reward is the result at the end of the game (+1 / -1 / 0) plus optional potential-based shaping from public
information (``hp_reward``: our total HP fraction minus theirs; ``faint_reward``: knockouts), so the value head and
GAE have a denser signal to assign credit with. Measure the win rate against Greedy (eval.py) every few updates.
Reference: Schulman et al., "Proximal Policy Optimization Algorithms" (2017) and "High-Dimensional Continuous
Control Using Generalized Advantage Estimation" (2015).
"""

from __future__ import annotations

import copy
import csv
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F

from engine.dex import Dex
from engine.rules import Rules

from .features import ActionIndexer, build_features
from .model import BattleNet
from .pool import OpponentPool
from .rollout import IGNORE_INDEX, Transition, bot_policy_fn, dex_for, play_episode, stack_transitions


@dataclass
class PPOConfig:
    """PPO hyperparameters (the defaults are common starting values, not tuned)."""

    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.001      # small: the cloned policy is already spread out; 0.01 drove it towards random
    value_coef: float = 0.5
    belief_coef: float = 0.0
    lr: float = 3e-5                 # fine-tuning a pretrained net: 3e-4 moved the policy ~0.25 nats per epoch
    target_kl: float = 0.02          # stop the update's epochs once the policy moved this far (0 = never stop)
    value_warmup_updates: int = 3    # first updates train only the value head (the critic catches up first)
    n_games_per_update: int = 256    # PPO on a sparse win / loss reward is noise-limited: bigger batches help most
    ppo_epochs: int = 4
    minibatch_size: int = 512
    max_grad_norm: float = 0.5
    device: str = "cpu"          # where the update runs; games are always played on the CPU
    seed: int = 0                # game seeds (teams, battle randomness)
    workers: int = 0             # game-playing worker processes (0 = play in this process)
    faint_reward: float = 0.0    # optional shaping: + per opposing faint, - per own faint (0 = only the result)
    hp_reward: float = 0.0       # potential-based shaping: hp_reward x (our HP fraction - theirs), a dense, unbiased signal
    anchor_kl_coef: float = 0.0  # penalty on KL(policy || starting policy): keeps self-play close to the clone
    eval_every: int = 0          # evaluate against heuristic bots every N updates (0 = never)
    eval_games: int = 200        # games per evaluation opponent (same seeds every time; 100 games = +-9 points)
    eval_bots: tuple = ("greedy", "maxdamage")


def compute_gae(rewards: list[float], values: list[float], dones: list[bool],
                *, gamma: float, gae_lambda: float) -> tuple[list[float], list[float]]:
    """Advantages and value targets for one episode (Generalized Advantage Estimation)."""
    n = len(rewards)
    advantages, returns = [0.0] * n, [0.0] * n
    gae, next_value = 0.0, 0.0
    for t in reversed(range(n)):
        mask = 0.0 if dones[t] else 1.0                     # nothing flows back across the end of an episode
        delta = rewards[t] + gamma * next_value * mask - values[t]
        gae = delta + gamma * gae_lambda * mask * gae
        advantages[t], returns[t] = gae, gae + values[t]
        next_value = values[t]
    return advantages, returns


def ppo_loss(net: BattleNet, batch: dict[str, Any], cfg: PPOConfig, *,
             train_policy: bool = True, anchor_logits: Any = None,
             normalize_adv: bool = True) -> tuple[Any, dict[str, float]]:
    """Clipped PPO loss for one minibatch: policy + value - entropy bonus (+ anchor KL, + optional belief loss).

    ``train_policy=False`` (value warm-up) keeps only the value loss; the metrics are still reported.
    ``normalize_adv``: standardise the advantages inside this minibatch. ``PPOTrainer.update`` normalises once over
    the whole batch instead (minibatch statistics are noisy and make every step re-centre on its own sample).
    ``anchor_logits``: the starting policy's logits on the same batch; adds ``cfg.anchor_kl_coef`` x
    KL(policy || starting policy), which stops self-play from drifting away from what the clone learned.
    """
    out = net(batch["obs_vec"], batch["rules_vec"], batch["action_mask"])
    log_probs = torch.log_softmax(out.policy_logits, dim=-1)
    new_log_prob = log_probs.gather(1, batch["action_index"].unsqueeze(1)).squeeze(1)

    adv = batch["advantage"]
    if normalize_adv and adv.numel() > 1:
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    ratio = torch.exp(new_log_prob - batch["old_log_prob"])
    clipped = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
    loss_pi = -torch.min(ratio * adv, clipped * adv).mean()

    loss_v = F.mse_loss(out.value, batch["return_"])

    # masked actions have probability 0 and log-probability -inf; 0 * -inf is nan (and torch.where would still
    # send nan gradients through the unused branch), so replace their log-probabilities by 0 before multiplying
    safe_log_probs = log_probs.masked_fill(~batch["action_mask"], 0.0)
    entropy = -(out.policy_probs * safe_log_probs).sum(dim=-1).mean()

    kl_anchor = torch.zeros((), device=entropy.device)
    if anchor_logits is not None:
        anchor_log_probs = torch.log_softmax(anchor_logits, dim=-1).masked_fill(~batch["action_mask"], 0.0)
        kl_anchor = (out.policy_probs * (safe_log_probs - anchor_log_probs)).sum(dim=-1).mean()
    loss = ((loss_pi - cfg.entropy_coef * entropy + cfg.anchor_kl_coef * kl_anchor) if train_policy else 0.0) \
        + cfg.value_coef * loss_v
    loss_belief = torch.zeros((), device=loss.device)
    foe = batch.get("foe_action_index")
    if cfg.belief_coef and out.belief_logits is not None and foe is not None and bool((foe != IGNORE_INDEX).any()):
        loss_belief = F.cross_entropy(out.belief_logits, foe, ignore_index=IGNORE_INDEX)
        loss = loss + cfg.belief_coef * loss_belief

    clip_frac = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean()
    # how far the policy has moved: the "k3" estimator (r - 1 - log r) is never negative and much less noisy than
    # the plain mean of log-ratios, so the early-stopping guard does not fire on sampling noise
    log_ratio = (new_log_prob - batch["old_log_prob"]).detach()
    approx_kl = (torch.exp(log_ratio) - 1.0 - log_ratio).mean()
    return loss, {"loss": loss.item(), "loss_pi": loss_pi.item(), "loss_v": loss_v.item(),
                  "entropy": entropy.item(), "loss_belief": loss_belief.item(), "clip_frac": clip_frac.item(),
                  "approx_kl": approx_kl.item(), "kl_anchor": kl_anchor.item()}


def net_policy_fn(net: BattleNet, indexer: ActionIndexer, dex: Dex, *, deterministic: bool = False,
                  stash: dict | None = None) -> Callable:
    """Wrap a net as a PolicyFn; with ``stash`` it also records (log_prob, value) of each choice."""
    def fn(obs, request, side):
        f = build_features(obs, request, dex, indexer)
        index, log_prob, value, _ = net.act(f.obs_vec, f.rules_vec, f.action_mask, deterministic=deterministic)
        if stash is not None:
            stash[side] = (log_prob, value, f)           # play_episode copies these (and reuses the features)
        return indexer.index_to_action(index, request)
    return fn


def _fainted(team: list[dict]) -> int:
    return sum(1 for p in team or [] if p.get("fainted"))


def apply_faint_shaping(transitions: list[Transition], coef: float) -> None:
    """Add ``coef`` x (opposing faints - own faints) that happened between consecutive decisions (public info)."""
    if not coef:
        return
    counts = [(_fainted(t.obs["opp"]["team"]), _fainted(t.obs["me"]["team"])) for t in transitions]
    for k in range(len(transitions) - 1):
        (foe0, own0), (foe1, own1) = counts[k], counts[k + 1]
        transitions[k].reward += coef * ((foe1 - foe0) - (own1 - own0))


def _hp_total(team: list[dict], *, own: bool) -> float:
    """Sum of HP fractions of a team (fainted = 0; an unrevealed opposing Pokemon counts as full health)."""
    total = 0.0
    for p in team or []:
        if p.get("fainted"):
            continue
        if own:
            total += float(p.get("hp", 0)) / float(p.get("maxhp") or 1)
        else:
            total += float(p.get("hpPct", 100.0)) / 100.0
    return total


def hp_potential(obs: dict[str, Any]) -> float:
    """Public-information potential of a position: (our HP fractions - theirs) / team size, in [-1, 1]."""
    mine, theirs = obs["me"]["team"], obs["opp"]["team"]
    return (_hp_total(mine, own=True) - _hp_total(theirs, own=False)) / float(max(1, len(mine), len(theirs)))


def apply_hp_shaping(transitions: list[Transition], coef: float, gamma: float) -> None:
    """Potential-based shaping (Ng et al. 1999): reward += coef x (gamma x P(next decision) - P(this decision)), with
    P = ``hp_potential`` and P = 0 after the last decision. The optimal policy is unchanged; the value function just
    gets an HP-based baseline, so the advantages are far less noisy than win / loss alone."""
    if not coef or not transitions:
        return
    pots = [hp_potential(t.obs) for t in transitions] + [0.0]
    for k, t in enumerate(transitions):
        t.reward += coef * (gamma * pots[k + 1] - pots[k])


def play_learner_game(net: BattleNet, opponent: Any, indexer: ActionIndexer, rules: Rules, me: int,
                      seed: int, cfg: PPOConfig, deterministic: bool = False) -> tuple[list[Transition], int | None]:
    """One game, learner on side ``me``: returns its transitions (advantages / returns filled, observations
    reduced to the side) and the winner. ``deterministic``: the learner plays its most likely action (evaluation)."""
    game_dex = dex_for(rules)
    stash: dict = {}
    teams: list = [None, None]
    if isinstance(opponent, BattleNet):
        opp_policy = net_policy_fn(opponent, indexer, game_dex)
    else:
        teams[1 - me] = opponent.team(game_dex, rules)         # a heuristic bot brings its own team
        opp_policy = bot_policy_fn(opponent)
    policies = {me: net_policy_fn(net, indexer, game_dex, stash=stash, deterministic=deterministic), 1 - me: opp_policy}
    battle, episodes = play_episode(game_dex, rules, policies, indexer, seed=seed, record=(me,),
                                    teams=tuple(teams), stash=stash)
    trs = episodes[0].transitions
    if trs:
        apply_faint_shaping(trs, cfg.faint_reward)
        apply_hp_shaping(trs, cfg.hp_reward, cfg.gamma)
        adv, ret = compute_gae([t.reward for t in trs], [float(t.value) for t in trs], [t.done for t in trs],
                               gamma=cfg.gamma, gae_lambda=cfg.gae_lambda)
        for t, a, r in zip(trs, adv, ret):
            t.advantage, t.return_ = float(a), float(r)
            t.obs = {"side": me}                                # the full observation is no longer needed
            t.features.legal_actions = []
    return trs, battle.winner


# ---------------------------------------------------------------- worker processes (parallel game collection)
_WORKER: dict[str, Any] = {}


def _worker_init(net_config: dict, bag_item_kinds: int | None) -> None:
    torch.set_num_threads(1)                                    # many small inferences: one thread per worker
    _WORKER["net"] = BattleNet(**net_config).eval()
    _WORKER["indexer"] = ActionIndexer(dex_for(Rules(preset="gen3_ou")), max_bag_item_kinds=bag_item_kinds)
    _WORKER["cache"] = {}


def _resolve_in_worker(spec: tuple, net: BattleNet) -> Any:
    from .pool import load_opponent, make_bot
    if spec[0] == "current":
        return net
    if spec[0] == "bot":
        return make_bot(spec[1], spec[2])
    return load_opponent(spec[1], _WORKER["cache"])


def _worker_play(job: tuple) -> list[tuple[list[Transition], int | None, int]]:
    state, games, cfg, deterministic = job
    net = _WORKER["net"]
    net.load_state_dict(state)
    net.eval()
    out = []
    for spec, rules, me, seed in games:
        with torch.no_grad():
            trs, winner = play_learner_game(net, _resolve_in_worker(spec, net), _WORKER["indexer"], rules, me, seed,
                                            cfg, deterministic)
        out.append(([] if deterministic else trs, winner, me))
    return out


class PPOTrainer:
    """Owns the learner net, its optimizer and the opponent pool; runs collect -> update cycles."""

    def __init__(self, net: BattleNet, dex: Dex, indexer: ActionIndexer,
                 pool: OpponentPool, cfg: PPOConfig | None = None) -> None:
        """Keep the parts, create the Adam optimizer, start the update counter."""
        self.net = net
        self.dex = dex
        self.indexer = indexer
        self.pool = pool
        self.cfg = cfg or PPOConfig()
        self.net.to("cpu")                               # games are played on the CPU
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr)
        self.update_count = 0
        self.games_played = 0
        self.rng = random.Random(self.cfg.seed)
        self.last_collect: dict[str, float] = {}
        self._executor = None
        self.anchor: BattleNet | None = None
        if self.cfg.anchor_kl_coef:
            self.anchor = copy.deepcopy(net).eval()          # the starting (cloned) policy, frozen
            for p in self.anchor.parameters():
                p.requires_grad_(False)

    def _game_specs(self, rules_sampler: Callable[[], Rules]) -> list[tuple]:
        """Opponent spec, rules, learner side and seed of each game of the next batch (drawn in this process)."""
        games: list[tuple] = []
        for g in range(self.cfg.n_games_per_update):
            if g % 2 == 0:
                spec, rules, seed = self.pool.sample_spec(), rules_sampler(), self.rng.randrange(2 ** 31)
            # paired games: the same opponent, rules and seed (so the same teams) with the learner on each side in
            # turn, which takes most of the team / first-move luck out of the batch's win rate
            games.append((spec, rules, g % 2, seed))
        return games

    def _pool_executor(self):
        if self._executor is None:
            import multiprocessing as mp
            bag = len(self.indexer.bag_item_ids) or None
            self._executor = mp.get_context("spawn").Pool(
                self.cfg.workers, initializer=_worker_init, initargs=(self.net.config, bag))
        return self._executor

    def close(self) -> None:
        """Stop the worker processes (if any)."""
        if self._executor is not None:
            self._executor.close()
            self._executor.join()
            self._executor = None

    def _play_games(self, games: list[tuple], *, deterministic: bool) -> list[tuple[list[Transition], int | None, int]]:
        """Play (spec, rules, side, seed) games with the current weights, in worker processes if configured."""
        self.net.eval()
        results: list[tuple[list[Transition], int | None, int]] = []
        if self.cfg.workers and self.cfg.workers > 1:
            state = {k: v.detach().cpu() for k, v in self.net.state_dict().items()}
            chunks = [games[i::self.cfg.workers] for i in range(self.cfg.workers)]
            jobs = [(state, chunk, self.cfg, deterministic) for chunk in chunks if chunk]
            for part in self._pool_executor().map(_worker_play, jobs):
                results.extend(part)
        else:
            for spec, rules, me, seed in games:
                opponent = self.pool.resolve(spec, self.net)
                with torch.no_grad():
                    trs, winner = play_learner_game(self.net, opponent, self.indexer, rules, me, seed, self.cfg,
                                                    deterministic)
                results.append(([] if deterministic else trs, winner, me))
        return results

    def evaluate(self, eval_rules: list[Rules]) -> dict[str, float]:
        """Win rate of the current net (most likely action) against each of ``cfg.eval_bots``; the same games
        (rules, teams, seeds) every time, so successive evaluations are directly comparable."""
        results = {}
        for b, name in enumerate(self.cfg.eval_bots):
            games = [(("bot", name, 1_000 + i), eval_rules[i % len(eval_rules)], i % 2, 900_000 + i)
                     for i in range(self.cfg.eval_games)]
            out = self._play_games(games, deterministic=True)
            results[name] = sum(1 for _, winner, me in out if winner == me) / max(1, len(out))
        return results

    def collect_selfplay_batch(self, rules_sampler: Callable[[], Rules]) -> list[Transition]:
        """Play ``cfg.n_games_per_update`` games; return the learner's transitions with advantages filled in.

        With ``cfg.workers > 1`` the games are split between worker processes, each with a copy of the current
        weights (the games are independent, so the result is the same as playing them here).
        """
        t0 = time.time()
        results = self._play_games(self._game_specs(rules_sampler), deterministic=False)
        batch: list[Transition] = []
        wins = losses = draws = 0
        for trs, winner, me in results:
            self.games_played += 1
            if winner is None:
                draws += 1
            elif winner == me:
                wins += 1
            else:
                losses += 1
            batch.extend(trs)
        n = max(1, wins + losses + draws)
        self.last_collect = {"games": float(n), "decisions": float(len(batch)), "win_rate": wins / n,
                             "draw_rate": draws / n, "collect_s": time.time() - t0}
        return batch

    def update(self, transitions: list[Transition]) -> dict[str, float]:
        """Shuffled minibatch steps on ``ppo_loss`` for up to ``ppo_epochs`` passes; returns averaged metrics.

        The first ``value_warmup_updates`` updates train only the value head. The passes stop early once the
        policy has moved more than 1.5 x ``target_kl`` from the one that played the games (standard PPO guard
        against a destructive update). Advantages are standardised once over the whole batch.
        """
        if not transitions:
            return {}
        device = self.cfg.device
        self.net.to(device)
        if self.anchor is not None:
            self.anchor.to(device)
        self.net.train()
        train_policy = self.update_count >= self.cfg.value_warmup_updates
        batch = {k: v.to(device) for k, v in stack_transitions(transitions).items() if v is not None}
        n = len(transitions)
        adv = batch["advantage"]
        if n > 1:                                        # standardise once over the whole batch (not per minibatch)
            batch["advantage"] = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        sums: dict[str, float] = defaultdict(float)
        steps = epochs_run = 0
        stop = False
        last_metrics: dict[str, float] = {}
        for _ in range(self.cfg.ppo_epochs):
            epochs_run += 1
            for idx in torch.randperm(n, device=device).split(self.cfg.minibatch_size):
                mb = {k: v[idx] for k, v in batch.items()}
                anchor_logits = None
                if self.anchor is not None and train_policy:
                    with torch.no_grad():
                        anchor_logits = self.anchor(mb["obs_vec"], mb["rules_vec"], mb["action_mask"]).policy_logits
                loss, metrics = ppo_loss(self.net, mb, self.cfg, train_policy=train_policy,
                                         anchor_logits=anchor_logits, normalize_adv=False)
                last_metrics = metrics
                if train_policy and self.cfg.target_kl and metrics["approx_kl"] > 1.5 * self.cfg.target_kl:
                    stop = True                          # this minibatch is not applied
                    break
                self.optimizer.zero_grad()
                loss.backward()
                if not train_policy:
                    # value warm-up: only the value head learns (the shared layers would otherwise move the policy)
                    for name, p in self.net.named_parameters():
                        if not name.startswith("value_head."):
                            p.grad = None
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()
                for k, v in metrics.items():
                    sums[k] += v
                steps += 1
            if stop:
                break
        self.net.to("cpu")                               # back to the CPU for the next games
        self.update_count += 1
        out = {k: v / steps for k, v in sums.items()} if steps else dict(last_metrics)
        out.update(epochs=float(epochs_run), steps=float(steps), policy=float(train_policy))
        return out

    def train(self, n_updates: int, rules_sampler: Callable[[], Rules],
              *, checkpoint_every: int = 50, checkpoint_dir: str = "checkpoints/ppo",
              eval_rules: list[Rules] | None = None) -> BattleNet:
        """Main loop: collect, update, log (console + ``train_log.csv``); every ``cfg.eval_every`` updates
        evaluate against the heuristic bots; every ``checkpoint_every`` updates save, add to the pool, write
        ``latest.pt`` and the pool manifest."""
        out = Path(checkpoint_dir)
        out.mkdir(parents=True, exist_ok=True)
        try:
            self._train_loop(n_updates, rules_sampler, checkpoint_every, out,
                             eval_rules or [Rules(preset="gen3_ou")])
        finally:
            self.close()
        return self.net

    def _train_loop(self, n_updates: int, rules_sampler: Callable[[], Rules], checkpoint_every: int,
                    out: Path, eval_rules: list[Rules]) -> None:
        log_path = out / "train_log.csv"
        writer, log_file, columns = None, None, None
        best: float | None = None
        try:
            if self.cfg.eval_every:
                ev0 = self.evaluate(eval_rules)
                self._log_eval(ev0, "start")
                best = self._save_if_best(ev0, best, out)          # the clone is the first baseline
            for u in range(1, n_updates + 1):
                transitions = self.collect_selfplay_batch(rules_sampler)
                metrics = self.update(transitions)
                c = self.last_collect
                print(f"update {self.update_count:5d}: games {int(c['games'])}, decisions {int(c['decisions'])}, "
                      f"learner win {c['win_rate']:.0%}, collect {c['collect_s']:.0f}s | "
                      + ", ".join(f"{k} {v:.3f}" for k, v in metrics.items() if k != "loss_belief"), flush=True)
                row = {"update": self.update_count, **c, **metrics}
                if self.cfg.eval_every and (u % self.cfg.eval_every == 0 or u == n_updates):
                    ev = self.evaluate(eval_rules)
                    self._log_eval(ev, f"update {self.update_count}")
                    row.update({f"eval_{k}": v for k, v in ev.items()})
                    best = self._save_if_best(ev, best, out)
                if writer is None:
                    columns = list(row) + [f"eval_{b}" for b in self.cfg.eval_bots if f"eval_{b}" not in row]
                    new = not log_path.exists()
                    log_file = open(log_path, "a", newline="")
                    writer = csv.DictWriter(log_file, fieldnames=columns, extrasaction="ignore")
                    if new:
                        writer.writeheader()
                writer.writerow(row)
                log_file.flush()
                self._checkpoint(u, n_updates, checkpoint_every, out)
        finally:
            if log_file is not None:
                log_file.close()

    def _save_if_best(self, ev: dict[str, float], best: float | None, out: Path) -> float | None:
        """Write ``best.pt`` when the mean evaluation win rate beats every earlier evaluation (the latest weights
        are not always the best ones: evaluations are noisy and a run can drift)."""
        score = sum(ev.values()) / max(1, len(ev))
        if best is None or score > best:
            self.net.save(str(out / "best.pt"))
            print(f"  new best evaluation ({score:.1%} mean) -> {out / 'best.pt'}", flush=True)
            return score
        return best

    def _log_eval(self, ev: dict[str, float], when: str) -> None:
        n = max(1, self.cfg.eval_games)
        print(f"eval ({when}, {n} games each, most likely action): "
              + ", ".join(f"vs {k} {v:.1%} +-{1.96 * math.sqrt(v * (1 - v) / n):.1%}" for k, v in ev.items()),
              flush=True)

    def _checkpoint(self, u: int, n_updates: int, checkpoint_every: int, out: Path) -> None:
        """Every ``checkpoint_every`` updates (and after the last): save, add to the pool, latest.pt, manifest."""
        if u % checkpoint_every and u != n_updates:
            return
        path = out / f"ppo-{self.update_count:05d}.pt"
        self.pool.add_checkpoint(str(path), self.net, step=self.update_count, tag=path.stem)
        self.net.save(str(out / "latest.pt"))
        self.pool.save_manifest(str(out / "pool.json"))
