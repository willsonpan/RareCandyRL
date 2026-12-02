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


def in_slice(rows: list[dict], lo: int, hi: int, errors: bool = False) -> dict:
    """{(pair, swap): first error-free row} for pairs lo <= pair < hi. ``errors``: error rows count too (games played,
    for progress: a game lost to a dropped client is not replayed, its pair just drops out of the comparison)."""
    out = {}
    for r in rows:
        a = r.get("assignment") or {}
        if (r.get("error") and not errors) or "pair" not in a:
            continue
        key = (int(a["pair"]), int(a.get("swap", 0)))
        if lo <= key[0] < hi and key not in out:
            out[key] = r
    return out


def first_missing(rows: list[dict], lo: int, hi: int) -> int:
    """First pair in [lo, hi) that lacks a finished game for one of its two swaps; hi if every pair is complete.
    A shard plays its pairs in order, so the pairs before this one are complete and a resumed shard can start here."""
    done = in_slice(rows, lo, hi)
    for p in range(lo, hi):
        if (p, 0) not in done or (p, 1) not in done:
            return p
    return hi


def settings_fingerprint(a, shards: int) -> dict:
    """What a shard run's saved games depend on. A resumed run must match it, or its games would mix two setups."""
    return {"agent": a.agent, "house": a.house, "spec": a.spec, "name": a.name, "k": str(a.k), "pairs": a.pairs,
            "start": a.start, "shards": shards, "rules_seed": a.rules_seed, "battle_seed_base": a.battle_seed_base,
            "house_seed_base": a.house_seed_base, "kakuna_seed_base": a.kakuna_seed_base, "rule_set": a.rule_set,
            "force_rule": a.force_rule}


def _stop_on_term(signum, frame) -> None:
    """Slurm preemption sends SIGTERM: treat it like Ctrl-C, so the finished games are merged before exit."""
    raise KeyboardInterrupt


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0

UNKNOWN_GB = 1e9      # what a probe returns when the platform gives no answer (no memory limit assumed)
SYSTEM_RESERVE_GB = 3.0  # kept free for macOS/Linux itself, the window server and the editor (measured: ~3.8 GB wired on an 8 GB Mac)


def usable_cpus() -> int:
    """CPUs this process may use. On a Slurm/Linux job that is the allocation (os.cpu_count() is the whole node)."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 4


def _cgroup_dirs() -> list:
    """Memory cgroup directories to try: this process's own cgroup (from /proc/self/cgroup), then the top level."""
    dirs = []
    try:
        for line in open("/proc/self/cgroup"):
            _, ctrl, path = line.rstrip("\n").split(":", 2)
            if ctrl == "":                                   # cgroup v2 (unified hierarchy)
                dirs.append(("/sys/fs/cgroup" + path, "v2"))
            elif "memory" in ctrl.split(","):                 # cgroup v1 memory controller
                dirs.append(("/sys/fs/cgroup/memory" + path, "v1"))
    except (OSError, ValueError):
        pass
    return dirs + [("/sys/fs/cgroup", "v2"), ("/sys/fs/cgroup/memory", "v1")]


def _cgroup_mem_gb() -> tuple[float, float] | None:
    """(memory limit GB, memory in use GB) from a cgroup with a real limit; None if none is readable."""
    for d, ver in _cgroup_dirs():
        if ver == "v2":
            limit_f, usage_f = f"{d}/memory.max", f"{d}/memory.current"
        else:
            limit_f, usage_f = f"{d}/memory.limit_in_bytes", f"{d}/memory.usage_in_bytes"
        try:
            raw = open(limit_f).read().strip()
            used = int(open(usage_f).read().strip())
        except (OSError, ValueError):
            continue
        if not raw.isdigit() or int(raw) >= 2 ** 60:      # "max", or v1's "no limit" value
            continue
        return int(raw) / 1024 ** 3, used / 1024 ** 3
    return None


def _job_mem_gb() -> tuple[float, float] | None:
    """(memory limit GB, memory in use GB) for this job. Slurm's --mem (SLURM_MEM_PER_NODE, in MB) is the
    authoritative limit when it is set; otherwise the cgroup limit; None if neither is known."""
    cg = _cgroup_mem_gb()
    slurm_mb = os.environ.get("SLURM_MEM_PER_NODE", "")
    if slurm_mb.isdigit():
        return int(slurm_mb) / 1024, (cg[1] if cg is not None else 0.0)
    return cg


def mem_total_gb() -> float:
    """RAM in GB that this job may use: the cgroup limit if there is one (Slurm --mem), else physical RAM."""
    try:
        node = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1024 ** 3
    except (ValueError, OSError, AttributeError):
        node = UNKNOWN_GB
    cg = _job_mem_gb()
    if cg is not None and cg[0] < node:
        return cg[0]
    return node


def mem_available_gb() -> float:
    """Memory that can be used without swapping, in GB.

    Linux: MemAvailable from /proc/meminfo. macOS: free + inactive + speculative pages from vm_stat (the inactive pages
    are reclaimable). Returns UNKNOWN_GB if neither can be read.
    """
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) / 1024 / 1024
                    cg = _job_mem_gb()          # inside a Slurm job: what is left of --mem
                    if cg is not None:
                        avail = min(avail, cg[0] - cg[1])
                    return avail
    except OSError:
        pass
    try:
        import re
        import subprocess
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10).stdout
        page = int(re.search(r"page size of (\d+) bytes", out).group(1))
        pages = 0
        for label in ("Pages free", "Pages inactive", "Pages speculative"):
            m = re.search(rf"{label}:\s+(\d+)", out)
            pages += int(m.group(1)) if m else 0
        if pages:
            return pages * page / 1024 ** 3
    except (OSError, subprocess.SubprocessError, AttributeError, ValueError):
        pass
    return UNKNOWN_GB


def shards_that_fit(total_gb: float, per_shard_gb: float, reserve_gb: float = SYSTEM_RESERVE_GB) -> int:
    """How many shards fit in RAM: (total - reserve) / per-shard, at least 1 (a run always has one shard)."""
    if total_gb >= UNKNOWN_GB:
        return 10 ** 6
    return max(1, int((total_gb - reserve_gb) // per_shard_gb))


THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")

class Shard:
    def __init__(self, i: int, offset: int, size: int, port: int, tmp: Path):
        self.i, self.lo, self.hi, self.port = i, offset, offset + size, port
        self.prior = 0                       # games kept from an earlier interrupted run (resume)
        self.results = tmp / f"shard{i}.jsonl"
        self.flog, self.clog = tmp / f"shard{i}.facade.log", tmp / f"shard{i}.client.log"
        self.server = self.client = None
        self.retries, self.done = 0, False
        self.last_games, self.last_change = 0, time.time()

    def games(self) -> int:
        return len(in_slice(load_rows(self.results), self.lo, self.hi, errors=True))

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


def client_seed(base: int, k, lo: int, retries: int) -> int:
    """Seed of one Kakuna client process: distinct for every shard (offset lo), every k index and every restart."""
    return base + 1000 * K_INDEX[str(k)] + 2 * lo + 100_000 * retries


def start_client(sh: Shard, a, games: int) -> None:
    user = f"{a.agent}S{sh.i}"[:18]
    cmd = [sys.executable, str(ROOT / "scripts" / "metamon_client.py"), "--port", str(sh.port), "--",
           "--agent", a.agent, "--eval_type", "challenge", "--role", "challenger", "--username", user,
           "--opponent_username", a.house, "--gens", "3", "--formats", "ou", "--total_battles", str(games),
           "--team_set", "competitive_rc"]
    env = dict(os.environ, **{v: str(a.client_threads) for v in THREAD_VARS})
    # Kakuna samples its actions (metamon custom_agent: sample=True), so its games are only reproducible with a seed.
    # One seed per client process: shard offset, k index, and restart count (a restarted client must not replay draws).
    env["RC_TORCH_SEED"] = str(client_seed(a.kakuna_seed_base, a.k, sh.lo, sh.retries))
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
    ap.add_argument("--kakuna-seed-base", type=int, default=7_900_000,
                    help="seeds the Kakuna sampler (one seed per client process); same value = same games")
    ap.add_argument("--port-base", type=int, default=int(os.environ.get("RC_PORT_BASE", "8100")))
    ap.add_argument("--stagger", type=float, default=8.0, help="seconds between client starts")
    ap.add_argument("--retries", type=int, default=4, help="restarts per shard")
    ap.add_argument("--stall-minutes", type=float, default=15.0, help="restart a client with no new game this long")
    ap.add_argument("--bench", default=os.environ.get("BENCH", str(Path(__file__).resolve().parents[1] / "runs" / "bench")))
    ap.add_argument("--force", action="store_true", help="run even if the merged results file is complete")
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted run (e.g. a Slurm preemption): keep the finished games in the shard "
                         "folder and start each shard at its first unfinished pair. The settings must match the run that "
                         "wrote the folder; without --resume the folder is cleared and the run starts over")
    ap.add_argument("--rule-set", choices=("v1", "v2"), default=None,
                    help="random-rules list: v1 (default, the original block) or v2 (also R1-R8); sets RARECANDY_RULE_SET")
    ap.add_argument("--decision-log", default=None,
                    help="directory for the L7 decision logs (RARECANDY_DECISION_LOG; one shard file per server process)")
    ap.add_argument("--force-rule", default="",
                    help="rules set on in every draw, e.g. category_rule=by_move (a paired test; the control run has none); "
                         "sets RARECANDY_FORCE_RULE")
    a = ap.parse_args(argv)
    if a.rule_set:
        os.environ["RARECANDY_RULE_SET"] = a.rule_set
    if a.force_rule:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from bridge.rule_sweep import parse_forced, FORCE_RULE_ENV
        parse_forced(a.force_rule)                       # fail here, not in every shard server
        os.environ[FORCE_RULE_ENV] = a.force_rule
    if a.decision_log:
        os.environ["RARECANDY_DECISION_LOG"] = os.path.expanduser(a.decision_log)
    total, avail = mem_total_gb(), mem_available_gb()
    fit = shards_that_fit(total, a.gb_per_shard)
    cores = max(1, usable_cpus() // 2)     # each shard keeps about two cores busy (Kakuna client + façade)
    mem_note = (f"{total:.1f} GB RAM, {avail:.1f} GB available now, {SYSTEM_RESERVE_GB} GB reserved, "
                f"{a.gb_per_shard} GB per shard, room for {fit}")
    if str(a.shards) == "auto":
        a.shards = max(1, min(8, fit, cores))
        print(f"auto shards: {a.shards} ({mem_note}; {usable_cpus()} usable cores)", flush=True)
    else:
        a.shards = int(a.shards)
        if a.shards > fit:
            print(f"warning: {a.shards} shards need about {a.shards * a.gb_per_shard:.0f} GB but RAM allows {fit} "
                  f"({mem_note}): expect swapping (try --shards {fit})", flush=True)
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
    settings_path = tmp / "settings.json"
    fp = settings_fingerprint(a, len(shards))
    if a.resume:
        if settings_path.exists() and json.loads(settings_path.read_text(encoding="utf-8")) != fp:
            raise SystemExit(f"{tmp} holds a run with other settings; rerun without --resume to start over")
        existing = [r for sh in shards for r in load_rows(sh.results)]
        for sh in shards:
            lo = first_missing(existing, sh.lo, sh.hi)
            sh.prior = 2 * (lo - sh.lo)
            sh.lo = lo
            sh.done = lo >= sh.hi
            print(f"shard {sh.i}: resume at pair {lo} ({sh.prior} games kept"
                  f"{', complete' if sh.done else ''})", flush=True)
    else:
        for sh in shards:
            sh.results.unlink(missing_ok=True)
    settings_path.write_text(json.dumps(fp, indent=1), encoding="utf-8")
    active = [sh for sh in shards if not sh.done]
    kidx = K_INDEX[a.k]
    print(f"{a.agent} vs {a.name} at k={a.k}: {a.pairs} pairs in {len(shards)} shards "
          f"(ports {shards[0].port}-{shards[-1].port}), rules seed {a.rules_seed}", flush=True)
    t0, last_print = time.time(), 0.0
    signal.signal(signal.SIGTERM, _stop_on_term)
    try:
        for sh in active:
            start_server(sh, a, kidx)
        for sh in active:
            if not wait_ready(sh):
                print(f"shard {sh.i}: façade did not start; see {sh.flog}")
                return 1
        for sh in active:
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
                session = sum(sh.games() for sh in shards)
                done = session + sum(sh.prior for sh in shards)
                el = time.time() - t0
                rate = session / max(1e-9, el / 60)
                eta = (2 * a.pairs - done) / rate if rate > 0 else float("nan")
                print(f"{done}/{2 * a.pairs} games, {el / 60:.1f} min, {rate:.1f} games/min, ETA {eta:.0f} min",
                      flush=True)
    except KeyboardInterrupt:
        print("interrupted: stopping shards (finished games are merged)", flush=True)
    finally:
        for sh in shards:
            stop(sh.client)
            stop(sh.server)
    all_rows = [r for sh in shards for r in load_rows(sh.results)]
    merged = in_slice(all_rows, a.start, a.start + a.pairs)
    if len(merged) < 2 * a.pairs:
        print(f"partial: {len(merged)}/{2 * a.pairs} games saved; rerun with --resume to finish", flush=True)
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