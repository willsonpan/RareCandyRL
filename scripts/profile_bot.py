"""Where does our bot spend its time? cProfile over its decisions in engine games, one thread (like a worker).

    python scripts/profile_bot.py --spec "adaptive@model=/home/huyic/probe/models/opp_v2.pt:sharp:checkpoints/vq100k.pt" \\
        --opponent "learned@temp=0:/home/huyic/probe/models/opp_v2.pt" --decisions 80
"""
from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--opponent", default="greedy")
    ap.add_argument("--decisions", type=int, default=80)
    ap.add_argument("--flips", default="0")
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(1)
    from battle_bot.h2h import make_bot
    from bridge.rule_sweep import RuleSweep
    sweep, prof, n, spent, pair = RuleSweep(a.flips, 9_300_000), cProfile.Profile(), 0, 0.0, 0
    while n < a.decisions:
        battle, _ = sweep.build(pair, 0, battle_seed=9_390_000 + pair, max_turns=1000)
        bot = make_bot(a.spec, battle.dex, battle.rules, 11 + pair)
        opp = make_bot(a.opponent, battle.dex, battle.rules, 99 + pair)
        step = 0
        while not battle.ended and step < 3000 and n < a.decisions:
            choice = {}
            t0 = time.perf_counter()
            prof.enable()
            act = bot(battle, 1, step)
            prof.disable()
            if act is not None:
                spent += time.perf_counter() - t0
                n += 1
                choice[1] = act
            o = opp(battle, 0, step)
            if o is not None:
                choice[0] = o
            battle.step(choice)
            step += 1
        pair += 1
    print(f"{n} decisions over {pair} games: {spent / max(1, n):.3f} s per decision (profiled)\n")
    for key in ("tottime", "cumulative"):
        s = io.StringIO()
        pstats.Stats(prof, stream=s).sort_stats(key).print_stats(a.top)
        print(f"===== top {a.top} by {key}")
        print("\n".join(s.getvalue().splitlines()[4:4 + a.top + 6]))


if __name__ == "__main__":
    main()