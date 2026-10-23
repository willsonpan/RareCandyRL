"""Parallel Metamon-agent runs: N independent façade servers, each serving a slice of the pairs with one client, so N
games are played at once on N cores (the single façade runs our bot in threads, on about one core).

    python scripts/kakuna_shards.py --spec "<bot spec>" --name step5x --k 0 --pairs 200 --shards 6
    python scripts/kakuna_shards.py ... --rules-seed 9100000 --battle-seed-base 9200000 --house-seed-base 9250000

Shard i serves pairs [offset_i, offset_i + n_i) on port --port-base + i (RARECANDY_PAIR_OFFSET), with the battle and
house seeds shifted by 2 * offset_i. Every game therefore gets exactly the rules, teams and seeds it gets in the
single-façade runner (bridge/runner.sh rules_facade), and results pair with earlier runs on the same block.
Clients start staggered; a client that dies or stalls is restarted for the games its slice still needs (--retries).
The shards' results are merged into $BENCH/<agent>_vs_b_<name>_k<k>.jsonl (the runner's name, so
`python -m bridge.sweep_report` reads it): one row per (pair, swap), sorted. Environment switches (RARECANDY_MODEL_TEAM, RARECANDY_OPP_TEAM_SET,
RARECANDY_BELIEF_LOG, RARECANDY_DECISION_LOG, RARECANDY_RULE_SET, ...) pass through to the servers; --rule-set and
--decision-log set the last two.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
K_INDEX = {"0": 1, "1": 2, "2": 3, "4": 4, "all": 5}      # bridge/runner.sh: seed index of each k
LOBBY = "is in the lobby"


def slices(pairs: int, shards: int) -> list[tuple[int, int]]:
    """[(offset, size)] covering pairs 0..pairs-1 in nearly equal consecutive slices."""
    n = max(1, min(shards, pairs))
    base, extra = divmod(pairs, n)
    out, off = [], 0
    for i in range(n):
        size = base + (1 if i < extra else 0)
        out.append((off, size))
        off += size
    return out


def load_rows(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        pass
    return rows


def in_slice(rows: list[dict], lo: int, hi: int) -> dict:
    """{(pair, swap): first error-free row} for pairs lo <= pair < hi."""
    out = {}
    for r in rows:
        a = r.get("assignment") or {}
        if r.get("error") or "pair" not in a:
            continue
        key = (int(a["pair"]), int(a.get("swap", 0)))
        if lo <= key[0] < hi and key not in out:
            out[key] = r
    return out


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0

def mem_available_gb() -> float:
    """MemAvailable from /proc/meminfo, in GB (a large number if unknown)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return 1e9


THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")

class Shard:
    def __init__(self, i: int, offset: int, size: int, port: int, tmp: Path):
        self.i, self.lo, self.hi, self.port = i, offset, offset + size, port
        self.results = tmp / f"shard{i}.jsonl"
        self.flog, self.clog = tmp / f"shard{i}.facade.log", tmp / f"shard{i}.client.log"
        self.server = self.client = None
        self.retries, self.done = 0, False
        self.last_games, self.last_change = 0, time.time()

    def games(self) -> int:
        return len(in_slice(load_rows(self.results), self.lo, self.hi))

    def target(self) -> int:
        return 2 * (self.hi - self.lo)


def start_server(sh: Shard, a, kidx: int) -> None:
    seed = a.battle_seed_base + 1000 * kidx + 2 * sh.lo
    hseed = a.house_seed_base + 1000 * kidx + 2 * sh.lo
    env = dict(os.environ, RARECANDY_PAIR_OFFSET=str(sh.lo), **{v: "1" for v in THREAD_VARS})
    cmd = [sys.executable, "-m", "bridge.server", "--backend", "random-rules", "--results", str(sh.results),
           "--formats", "gen3ou", "--house", a.house, "--house-workers", "1", "--flips", a.k,
           "--rules-seed", str(a.rules_seed), "--house-spec", a.spec, "--seed", str(seed),
           "--house-seed", str(hseed), "--port", str(sh.port)]
    sh.server = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(sh.flog, "w"), stderr=subprocess.STDOUT,
                                 start_new_session=True)


def start_client(sh: Shard, a, games: int) -> None:
    user = f"{a.agent}S{sh.i}"[:18]
    cmd = [sys.executable, str(ROOT / "scripts" / "metamon_client.py"), "--port", str(sh.port), "--",
           "--agent", a.agent, "--eval_type", "challenge", "--role", "challenger", "--username", user,
           "--opponent_username", a.house, "--gens", "3", "--formats", "ou", "--total_battles", str(games),
           "--team_set", "competitive_rc"]
    env = dict(os.environ, **{v: str(a.client_threads) for v in THREAD_VARS})
    with open(sh.clog, "a") as f:
        f.write(f"\n===== start {time.strftime('%H:%M:%S')}: {games} games\n")
    sh.client = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(sh.clog, "a"), stderr=subprocess.STDOUT,
                                 start_new_session=True)
    sh.last_change = time.time()

def wait_ready(sh: Shard, timeout: float = 180) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if sh.server.poll() is not None:
            return False
        if port_open(sh.port) and LOBBY in sh.flog.read_text(encoding="utf-8", errors="ignore"):
            return True
        time.sleep(1)
    return False


def stop(proc) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=15)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True, help="our bot's spec (battle_bot.h2h.make_bot)")
    ap.add_argument("--name", required=True, help="run name: results <agent>_vs_b_<name>_k<k>.jsonl")
    ap.add_argument("--k", default="0", help="rules changed: 0 (Gen 3 OU), 1, 2, 4 or all")
    ap.add_argument("--pairs", type=int, default=200)
    ap.add_argument("--start", type=int, default=0,
                    help="first pair: the run covers pairs START .. START + PAIRS - 1, with the same rules, teams and seeds "
                         "as those pairs of a longer run (a confirmation on the half of a base the screens did not use)")
    ap.add_argument("--shards", default="auto", help="number of shards, or 'auto' (memory and cores allow)")
    ap.add_argument("--gb-per-shard", type=float, default=3.5, help="memory one shard needs (server + client)")
    ap.add_argument("--client-threads", type=int, default=2, help="BLAS/OpenMP threads per Metamon client")
    ap.add_argument("--agent", default="Kakuna")
    ap.add_argument("--house", default="RareCandy")
    ap.add_argument("--rules-seed", type=int, default=7_770_000)
    ap.add_argument("--battle-seed-base", type=int, default=7_800_000)
    ap.add_argument("--house-seed-base", type=int, default=7_850_000)
    ap.add_argument("--port-base", type=int, default=8100)
    ap.add_argument("--stagger", type=float, default=8.0, help="seconds between client starts")
    ap.add_argument("--retries", type=int, default=4, help="restarts per shard")
    ap.add_argument("--stall-minutes", type=float, default=15.0, help="restart a client with no new game this long")
    ap.add_argument("--bench", default=os.environ.get("BENCH", str(Path.home() / "bench")))
    ap.add_argument("--force", action="store_true", help="run even if the merged results file is complete")
    ap.add_argument("--rule-set", choices=("v1", "v2"), default=None,
                    help="random-rules list: v1 (default, the original block) or v2 (also R1-R8); sets RARECANDY_RULE_SET")
    ap.add_argument("--decision-log", default=None,
                    help="directory for the L7 decision logs (RARECANDY_DECISION_LOG; one shard file per server process)")
    a = ap.parse_args(argv)
    if a.rule_set:
        os.environ["RARECANDY_RULE_SET"] = a.rule_set
    if a.decision_log:
        os.environ["RARECANDY_DECISION_LOG"] = os.path.expanduser(a.decision_log)
    avail = mem_available_gb()
    fit = max(1, int(avail // a.gb_per_shard))
    cores = max(1, (os.cpu_count() or 4) // 2)
    if str(a.shards) == "auto":
        a.shards = max(1, min(8, fit, cores))
        print(f"auto shards: {a.shards} ({avail:.1f} GB available, {a.gb_per_shard} GB per shard, "
              f"{os.cpu_count()} cores)", flush=True)
    else:
        a.shards = int(a.shards)
        if a.shards > fit:
            print(f"warning: {a.shards} shards need about {a.shards * a.gb_per_shard:.0f} GB but only "
                  f"{avail:.1f} GB is available: expect swapping (try --shards {fit})", flush=True)
    if a.k not in K_INDEX:
        raise SystemExit(f"--k must be one of {sorted(K_INDEX)}")
    bench = Path(os.path.expanduser(a.bench))
    out = bench / f"{a.agent.lower()}_vs_b_{a.name}_k{a.k}.jsonl"
    if out.exists() and len(load_rows(out)) >= 2 * a.pairs and not a.force:
        print(f"{out} is complete; nothing to do (--force to rerun)")
        return 0
    tmp = bench / ".shards" / f"{a.agent.lower()}_{a.name}_k{a.k}"
    tmp.mkdir(parents=True, exist_ok=True)
    plan = [(off + a.start, n) for off, n in slices(a.pairs, a.shards)]
    shards = [Shard(i, off, n, a.port_base + i, tmp) for i, (off, n) in enumerate(plan)]
    busy = [sh.port for sh in shards if port_open(sh.port)]
    if busy:
        raise SystemExit(f"ports {busy} are busy: another shard run is active (or use --port-base)")
    for sh in shards:
        sh.results.unlink(missing_ok=True)
    kidx = K_INDEX[a.k]
    print(f"{a.agent} vs {a.name} at k={a.k}: {a.pairs} pairs in {len(shards)} shards "
          f"(ports {shards[0].port}-{shards[-1].port}), rules seed {a.rules_seed}", flush=True)
    t0, last_print = time.time(), 0.0
    try:
        for sh in shards:
            start_server(sh, a, kidx)
        for sh in shards:
            if not wait_ready(sh):
                print(f"shard {sh.i}: façade did not start; see {sh.flog}")
                return 1
        for sh in shards:
            start_client(sh, a, sh.target())
            time.sleep(a.stagger)
        while not all(sh.done for sh in shards):
            time.sleep(10)
            for sh in shards:
                if sh.done:
                    continue
                got = sh.games()
                if got != sh.last_games:
                    sh.last_games, sh.last_change = got, time.time()
                if got >= sh.target():
                    stop(sh.client)
                    sh.done = True
                    continue
                stalled = time.time() - sh.last_change > 60 * a.stall_minutes
                if sh.client.poll() is None and not stalled:
                    continue
                if stalled:
                    stop(sh.client)
                if sh.retries >= a.retries:
                    print(f"shard {sh.i}: giving up after {sh.retries} restarts with {got}/{sh.target()} games")
                    sh.done = True
                    continue
                sh.retries += 1
                why = "stalled" if stalled else f"client exited ({sh.client.returncode})"
                print(f"shard {sh.i}: {why} at {got}/{sh.target()} games; restart {sh.retries}", flush=True)
                time.sleep(a.stagger)
                start_client(sh, a, sh.target() - got)
            if time.time() - last_print > 60:
                last_print = time.time()
                done = sum(sh.games() for sh in shards)
                el = time.time() - t0
                rate = done / max(1e-9, el / 60)
                eta = (2 * a.pairs - done) / rate if rate > 0 else float("nan")
                print(f"{done}/{2 * a.pairs} games, {el / 60:.1f} min, {rate:.1f} games/min, ETA {eta:.0f} min",
                      flush=True)
    except KeyboardInterrupt:
        print("interrupted: stopping shards (finished games are merged)")
    finally:
        for sh in shards:
            stop(sh.client)
            stop(sh.server)
    merged = {}
    for sh in shards:
        merged.update(in_slice(load_rows(sh.results), sh.lo, sh.hi))
    with out.open("w", encoding="utf-8") as f:
        for key in sorted(merged):
            f.write(json.dumps(merged[key]) + "\n")
    el = time.time() - t0
    rows = list(merged.values())
    pairs = sum(1 for p in {k[0] for k in merged} if (p, 0) in merged and (p, 1) in merged)
    s = sum(1.0 if r.get("winner") == r.get("p2") else 0.5 if r.get("winner") is None else 0.0 for r in rows)
    print(f"== {out.name}: {len(rows)} games ({pairs} complete pairs) in {el / 60:.1f} min "
          f"({len(rows) / max(1e-9, el / 60):.1f} games/min); our score {s / max(1, len(rows)):.1%}; "
          f"restarts {sum(sh.retries for sh in shards)}")
    subprocess.run([sys.executable, "-m", "bridge.eval_metamon", str(out), "--house", a.house], cwd=ROOT)
    return 0


if __name__ == "__main__":
    sys.exit(main())