"""Random-rules comparison through the façade: Gen 3 OU with k rules changed.

Pair p of a sweep (seed, k) is one rule set and two teams, drawn deterministically from (seed, k, p), so every
matchup in the sweep (Kakuna vs RareCandy, Kakuna vs Greedy, RareCandy vs Greedy) plays exactly the same games.
The pair's two games swap the teams, so team strength cancels.

k counts rules changed from the Gen 3 OU preset: k = 0 is the preset itself; 'all' draws every eligible rule at
random. These rules stay fixed:
    species_pool, tier            the Pokemon stay Gen 3 OU's, so the format Metamon is told (gen3ou) stays true
    team_size                     Metamon's parser refuses any team size but 6 (UnusualTeamSize)
    team_preview, open_info,      Showdown's protocol cannot express them
    bag_items, bag_contents
    turn_limit                    the server applies Showdown's 1000 turns itself
Metamon is not told the changed rules (Showdown only tells a client the format name), so the comparison measures
how each bot copes with rules it was not built for. Both teams are random usage-based teams from our engine.

    python -m bridge.rule_sweep describe --flips 2 --pairs 5     # eligible rules, and the changes of the first pairs
    python -m bridge.rule_sweep local --flips 2 --pairs 200 --a greedy --b search:sharp:checkpoints/vq100k.pt \\
        --names Greedy,RareCandy --out ~/rules/rarecandy_vs_greedy_k2.jsonl
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


PRESET = "gen3_ou"
FORMAT = "gen3ou"
RULES_SEED = 7_770_000          # rules and teams of every pair (keep it the same across matchups)
BATTLE_SEED = 7_790_000         # battles of the engine-only (local) runs
FIXED = ("species_pool", "tier", "team_size", "team_preview", "open_info", "bag_items", "bag_contents",
         "turn_limit")
MAX_ATTEMPTS = 200
LOCAL_MAX_STEPS = 5000          # safety cap for local games; the 1000-turn limit ends them long before
MODEL_TEAM_ENV = "RARECANDY_MODEL_TEAM"            # "1": one side brings a team-model team (RuleSweep.build)
MODEL_TEAM_SIDE_ENV = "RARECANDY_MODEL_TEAM_SIDE"  # which side: 1 (default; the façade's house, seat p2) or 0
_SELECTOR = None
PAIR_OFFSET_ENV = "RARECANDY_PAIR_OFFSET"        # façade shards: this server's first pair (scripts/kakuna_shards.py)
def model_team(dex, rules, rng: random.Random):
    """A team built by the team model for these rules (against random opponent teams)."""
    global _SELECTOR
    from heuristics.select import ModelSelector
    if not ModelSelector.available:
        raise RuntimeError("team model unavailable (heuristics.select.ModelSelector)")
    if _SELECTOR is None:
        _SELECTOR = ModelSelector()
    return _SELECTOR.build(dex, rules, rng)

OPP_TEAM_SET_ENV = "RARECANDY_OPP_TEAM_SET"      # e.g. "competitive_rc": one side brings a team of this Metamon set
OPP_TEAM_SIDE_ENV = "RARECANDY_OPP_TEAM_SIDE"    # which side: 0 (default; the façade's client, seat p1) or 1
_SET_FILES: dict[str, list] = {}
HP_STATS = ("hp", "atk", "def", "spa", "spd", "spe")


def _set_psets(path, dex, gen: int, rules, rng: random.Random):
    """(engine sets of one team file, the façade's conversion; the problems normalize_set reports under ``rules``)."""
    from bridge.engine_battle import to_pokemon_set
    from bridge.team_audit import packed_from_file
    from bridge.teams import unpack
    from engine.hidden_power import normalize_set
    psets, problems = [], []
    for s in unpack(packed_from_file(path)):
        pset = to_pokemon_set(s, dex, gen, rng)
        problems += normalize_set(pset, dex, rules)
        psets.append(pset)
    return psets, problems


def _hp_move_id(dex, hp_type: str):
    """The typed Hidden Power move of ``hp_type`` (e.g. hiddenpowersteel) if this Dex has it, else None."""
    for mid, mv in dex.moves.items():
        if mv.base_id == "hiddenpower" and mid != "hiddenpower" and mv.type == hp_type:
            return mid
    return None


def _hp_target(dex, hp_type: str):
    """The move a rule-blind player ends up with when its IVs give ``hp_type``: the typed Hidden Power if the Dex has
    it, else the generic Hidden Power (its type follows the IVs in battle), else None."""
    return _hp_move_id(dex, hp_type) or ("hiddenpower" if "hiddenpower" in dex.moves else None)


def _legal_move(dex, sp, move: str, banned: set, rules) -> bool:
    try:
        from engine.team import SLEEP_MOVES_STATUS
    except ImportError:
        SLEEP_MOVES_STATUS = "slp"
    if move not in dex.moves or move in banned:
        return False
    if not (sp.can_sketch or move in sp.learnset_pool):
        return False
    if rules["sleep_moves_clause"] and dex.moves[move].status == SLEEP_MOVES_STATUS:
        return False
    return True


def _replacement_move(dex, sp, pset, banned: set, rules):
    """The species' most-used legal move not already in the set (no second Hidden Power, no Baton Pass)."""
    have = set(pset.moves)
    has_hp = any(m in dex.moves and dex.moves[m].base_id == "hiddenpower" for m in pset.moves)
    usage = (sp.usage or {}).get("moves", {})
    pool = set(dex.moves) if sp.can_sketch else set(sp.learnset_pool)
    cands = [m for m in pool if m not in have and m != "batonpass" and _legal_move(dex, sp, m, banned, rules)
             and not (has_hp and dex.moves[m].base_id == "hiddenpower")]
    cands.sort(key=lambda m: (-usage.get(m, 0.0), m))
    return cands[0] if cands else None


def _rule_blind_repair(psets, dex, rules) -> list[str]:
    """The smallest change a player who does not know the rules would end up with, in place; returns what changed:
    hidden_power (keep the IVs; the move becomes the Hidden Power they now give, typed or generic, or the species'
    best legal move if neither exists), moves (banned / outside the pool -> best legal one), items (forbidden),
    item_clause (duplicates removed), ability (banned -> first allowed)."""
    from engine.hidden_power import hidden_power, normalize_set
    tags: list[str] = []
    dv = rules["stat_formula"] == "dv_statexp"
    bl = rules.banlist()
    banned_moves, banned_items, banned_abilities = set(bl["moves"]), set(bl["items"]), set(bl["abilities"])
    for p in psets:
        sp = dex.species.get(p.species) if hasattr(dex.species, "get") else None
        for j, m in enumerate(list(p.moves)):
            mv = dex.moves.get(m)
            if mv is None or mv.base_id != "hiddenpower" or m == "hiddenpower":
                continue
            ivs = {s: (p.ivs or {}).get(s, 31) for s in HP_STATS}
            have = hidden_power(ivs, dv)[0]
            if have == mv.type:
                continue
            new = _hp_target(dex, have)
            if new is None and sp is not None:
                p.moves[j] = "__hp_removed__"                       # free the slot, then pick a legal move
                new = _replacement_move(dex, sp, p, banned_moves, rules)
            if new:
                p.moves[j] = new
                tags.append("hidden_power")
            elif p.moves[j] == "__hp_removed__":
                p.moves[j] = m
        if sp is None:
            continue
        for j, m in enumerate(list(p.moves)):
            if not _legal_move(dex, sp, m, banned_moves, rules):
                new = _replacement_move(dex, sp, p, banned_moves, rules)
                if new:
                    p.moves[j] = new
                    tags.append("moves")
        if p.item and (not rules["held_items"] or p.item in banned_items):
            p.item = None
            tags.append("items")
        if p.ability and p.ability in banned_abilities:
            alt = next((a for a in sp.abilities if a not in banned_abilities), None)
            if alt:
                p.ability = alt
                tags.append("ability")
    if rules["item_clause"] and rules["held_items"]:
        seen = set()
        for p in psets:
            if p.item and p.item in seen:
                p.item = None
                tags.append("item_clause")
            elif p.item:
                seen.add(p.item)
    for p in psets:
        normalize_set(p, dex, rules)
    return sorted(set(tags))


def _drop_baton_pass(psets, dex, rules) -> bool:
    """Replace Baton Pass with a legal move in every set that has it (the Baton Pass clauses)."""
    banned = set(rules.banlist()["moves"])
    changed = False
    for p in psets:
        if "batonpass" in p.moves:
            sp = dex.species.get(p.species) if hasattr(dex.species, "get") else None
            new = _replacement_move(dex, sp, p, banned, rules) if sp is not None else None
            p.moves = [new if m == "batonpass" else m for m in p.moves] if new else \
                [m for m in p.moves if m != "batonpass"] or p.moves
            changed = True
    return changed


def set_team(set_name: str, dex, rules, seed: str, fmt: str = FORMAT):
    """(team or None, info) from Metamon's team set ``set_name`` for one pair. In the pair's seeded order:
    1. the first team that is legal under ``rules`` as it is;
    2. else the first team the rule-blind repair makes legal (_rule_blind_repair, then Baton Pass if needed);
    3. else None: the caller keeps its sweep team.
    info: opp_team (file name or "sweep-fallback"), opp_team_repaired, opp_team_repairs, opp_team_species."""
    from engine.team import TeamValidationError, validate_team
    key = f"{set_name}/{fmt}"
    files = _SET_FILES.get(key)
    if files is None:
        cache = Path(os.environ.get("METAMON_CACHE_DIR", Path.home() / "metamon_cache"))
        files = _SET_FILES[key] = sorted((cache / "teams" / set_name / fmt).glob(f"*.{fmt}_team"))
        if not files:
            raise RuntimeError(f"no {fmt} teams in {cache / 'teams' / set_name / fmt}")
    order = list(files)
    random.Random(seed).shuffle(order)

    def build(path):
        return _set_psets(path, dex, rules.gen, rules, random.Random(f"{seed}-{path.name}"))

    def info(path, psets, tags):
        return {"opp_team": path.name, "opp_team_repaired": bool(tags), "opp_team_repairs": tags,
                "opp_team_species": [str(p.species) for p in psets]}

    for path in order:                                   # 1. legal as it is
        psets, problems = build(path)
        if problems:
            continue
        try:
            validate_team(dex, psets, rules)
            return psets, info(path, psets, [])
        except TeamValidationError:
            continue
    for path in order:                                   # 2. the smallest rule-blind repair
        psets, _ = build(path)
        tags = _rule_blind_repair(psets, dex, rules)
        try:
            validate_team(dex, psets, rules)
            return psets, info(path, psets, tags)
        except TeamValidationError as exc:
            if "Baton Pass" in str(exc) and _drop_baton_pass(psets, dex, rules):
                try:
                    validate_team(dex, psets, rules)
                    return psets, info(path, psets, sorted(set(tags + ["batonpass"])))
                except TeamValidationError:
                    pass
    return None, {"opp_team": "sweep-fallback", "opp_team_repaired": False, "opp_team_repairs": []}

def parse_flips(flips) -> int | None:
    """'all' -> None (every eligible rule drawn at random); otherwise the number of rules to change (>= 0)."""
    if flips is None or str(flips).lower() == "all":
        return None
    k = int(flips)
    if k < 0:
        raise ValueError("flips must be >= 0 or 'all'")
    return k


def flips_label(flips) -> str:
    k = parse_flips(flips)
    return "all" if k is None else str(k)


def parse_forced(text: str | None) -> dict:
    """Forced rule values from "key=value,key=value" ($RARECANDY_FORCE_RULE). '' gives {}.

    Keys are engine rule fields that the sweep does not fix; values are enum options, true/false, or integers. The
    forced set must make a valid rule configuration on its own. Raises ValueError with the reason otherwise."""
    from engine.rules import FIELD_MAP, Rules
    text = (text or "").strip()
    if not text:
        return {}
    forced = {}
    for part in text.split(","):
        key, sep, raw = part.partition("=")
        key, raw = key.strip(), raw.strip()
        if not sep or not key or not raw:
            raise ValueError(f"{FORCE_RULE_ENV}: expected key=value, got {part.strip()!r}")
        f = FIELD_MAP.get(key)
        if f is None or not f.engine:
            raise ValueError(f"{FORCE_RULE_ENV}: {key!r} is not an engine rule field")
        if key in FIXED:
            raise ValueError(f"{FORCE_RULE_ENV}: {key!r} is fixed in the sweep and cannot be forced")
        if f.type == "bool":
            if raw.lower() not in ("true", "false", "1", "0", "on", "off", "yes", "no"):
                raise ValueError(f"{FORCE_RULE_ENV}: {key} takes true or false, not {raw!r}")
            value = raw.lower() in ("true", "1", "on", "yes")
        elif f.type == "int":
            value = int(raw)
        else:                                       # enum: the option key itself; Rules() checks it
            value = raw
        forced[key] = value
    try:
        Rules(values=dict(forced), preset=PRESET)
    except ValueError as exc:
        raise ValueError(f"{FORCE_RULE_ENV}={text!r} is not a valid rule set: {exc}") from exc
    return forced


def force_rules(rules, forced: dict, preset: str = PRESET):
    """The rules with the forced values set, everything else as drawn: (Rules, keys that differ from the preset)."""
    from engine.rules import PRESETS, Rules
    values = dict(rules.values)
    values.update(forced)
    out = Rules(values=values, preset=preset)
    base = PRESETS[preset]
    return out, sorted(key for key in base if out.values.get(key) != base[key])


def _other_value(f, current, rng: random.Random):
    """A random legal value of rule field f other than `current`, or None if there is none."""
    if f.type == "enum":
        opts = [o.value for o in f.options if o.available and o.value != current]
        return rng.choice(opts) if opts else None
    if f.type == "bool":
        return not current
    if f.type == "int":
        if f.key == "level":
            return 50 if current != 50 else 100
        lo = f.minimum if f.minimum is not None else (1 if f.key == "team_size" else 0)
        hi = f.maximum if f.maximum is not None else (6 if f.key == "team_size" else 1)
        opts = [n for n in range(lo, hi + 1) if n != current]
        return rng.choice(opts) if opts else None
    return None                                   # flags / counts: only fixed fields use them


RULE_SET_ENV = "RARECANDY_RULE_SET"        # "v1" (default): the original random-rules block; "v2": also R1-R8
RULE_SETS = ("v1", "v2")
FORCE_RULE_ENV = "RARECANDY_FORCE_RULE"    # "key=value,key=value": these rules are set in every draw (a paired test)


def rule_set_name(name: str | None = None) -> str:
    """The rule list of a sweep: ``name``, else $RARECANDY_RULE_SET, else v1. v1 draws exactly the rules it always drew
    (the later-generation rules R1-R8 are excluded); v2 also draws them, a separate benchmark."""
    name = (name or os.environ.get(RULE_SET_ENV, "") or "v1").strip().lower()
    if name not in RULE_SETS:
        raise ValueError(f"{RULE_SET_ENV}={name!r}: choose one of {RULE_SETS}")
    return name


def v2_only_keys() -> frozenset:
    """The rule fields of the v2 expansion (engine.rules.V2_FIELD_KEYS); empty before they exist."""
    from engine import rules
    return frozenset(getattr(rules, "V2_FIELD_KEYS", ()))


def eligible_fields(preset: str = PRESET, rule_set: str | None = None) -> list:
    """Engine rule fields the sweep may change: implemented, not fixed, and with some other legal value. Under v1 the
    R1-R8 fields are left out, so the v1 list (and every draw from it) is exactly the original."""
    from engine import rules as _rules
    from engine.rules import FIELDS, PRESETS
    base, probe = PRESETS[preset], random.Random(0)
    skip = v2_only_keys() if rule_set_name(rule_set) == "v1" else frozenset()
    skip = skip | frozenset(getattr(_rules, "PARITY_FIELD_KEYS", ()))   # preset-only parity fields: never swept
    return [f for f in FIELDS
            if f.engine and f.key not in FIXED and f.key not in skip
            and _other_value(f, base.get(f.key), probe) is not None]


def sample_rules(flips, rng: random.Random, preset: str = PRESET, rule_set: str | None = None):
    """(Rules, changed keys): the preset with `flips` eligible rules changed (None / 'all': all drawn at random).

    A draw is kept only if, after the engine's own consistency fixes (e.g. Item Clause needs held items), it differs
    from the preset in exactly `flips` rules, leaves the fixed rules alone, validates, and can still fill two teams."""
    from engine.rules import PRESETS, Rules, _legal_pool_size, _sample_field_value
    k = parse_flips(flips)
    base = dict(PRESETS[preset])
    fields = eligible_fields(preset, rule_set)
    if k is not None and k > len(fields):
        raise ValueError(f"only {len(fields)} rules can change, not {k}")
    for _ in range(MAX_ATTEMPTS):
        values = dict(base)
        if k is None:
            for f in fields:
                values[f.key] = _sample_field_value(f, rng)
        else:
            for f in rng.sample(fields, k):
                values[f.key] = _other_value(f, base[f.key], rng)
        try:
            rules = Rules(values=values, preset=preset)
        except ValueError:
            continue
        changed = sorted(key for key in base if rules.values.get(key) != base[key])
        if any(key in FIXED for key in changed):
            continue
        if k is not None and len(changed) != k:
            continue
        need = int(rules["team_size"]) if rules["species_clause"] else 1
        if _legal_pool_size(rules) < need:
            continue
        return rules, changed
    raise RuntimeError(f"no valid rule set with {flips} changed rules after {MAX_ATTEMPTS} draws")


class RuleSweep:
    """Backend factory for the façade (and the engine-only runs): game 2p and 2p+1 are pair p, teams swapped.

    The server sees ``assigns_teams`` and passes no client teams: both teams come from the pair."""

    assigns_teams = True

    def __init__(self, flips="1", seed: int = RULES_SEED, preset: str = PRESET, max_turns: int | None = None):
        self.k = parse_flips(flips)
        self.label = flips_label(flips)
        self.seed, self.preset, self.max_turns = seed, preset, max_turns
        self.rule_set = rule_set_name()                  # v1 (default) or v2; read once, when the sweep is made
        self.forced = parse_forced(os.environ.get(FORCE_RULE_ENV, ""))   # {} unless a forced test is running
        self.count = 0
        self.offset = int(os.environ.get(PAIR_OFFSET_ENV, "0") or 0)   # a shard serves pairs offset, offset + 1, ...

    def __call__(self, fmt: str, teams, seed: int):
        from bridge.engine_battle import EngineBattle
        if fmt != FORMAT:
            raise ValueError(f"the random-rules sweep serves {FORMAT} only, not {fmt}")
        pair, swap = divmod(self.count, 2)
        pair += self.offset
        self.count += 1
        battle, assignment = self.build(pair, swap, seed)
        backend = EngineBattle(battle)
        backend.assignment = assignment
        return backend
    
    def draw(self, pair: int):
        """(rules, changed keys, dex, team A, team B) of a pair: the same for every matchup with this seed and k."""
        from battle_bot.rulesets import random_team
        from engine.dex import Dex
        rng = random.Random(f"{self.seed}-{self.label}-{pair}" + ("-v2" if self.rule_set == "v2" else ""))
        for _ in range(MAX_ATTEMPTS):
            rules, changed = sample_rules(self.k, rng, self.preset, self.rule_set)
            if self.forced:                       # no rng draws here: the teams stay the same as the unforced sweep
                rules, changed = force_rules(rules, self.forced, self.preset)
            dex = Dex.load(rules.gen, rules.chart)
            try:
                team_a = random_team(dex, rng=rng, rules=rules)
                team_b = random_team(dex, rng=rng, rules=rules)
            except Exception:
                continue                          # this rule set's pool can't build the teams: draw again
            return rules, changed, dex, team_a, team_b
        raise RuntimeError(f"pair {pair}: no rule set could build two teams")

    def build(self, pair: int, swap: int, battle_seed: int, max_turns: int | None = None):
        """(started Battle, assignment record) of one game of a pair.

        RARECANDY_OPP_TEAM_SET=<set>: side RARECANDY_OPP_TEAM_SIDE (default 0) brings a team of Metamon's team set
        <set> (competitive_rc: Kakuna's own evaluation teams), drawn per pair (set_team), the same in every run.
        RARECANDY_MODEL_TEAM=1: side RARECANDY_MODEL_TEAM_SIDE (default 1) brings a team built by the team model for
        this pair's rules. A side with neither keeps exactly its sweep team. The assignment records what was used."""
        from bridge.engine_battle import ENGINE_MAX_TURNS
        from engine.battle import Battle
        rules, changed, dex, team_a, team_b = self.draw(pair)
        if swap:
            team_a, team_b = team_b, team_a
        extra = {}
        model_on = os.environ.get(MODEL_TEAM_ENV, "") == "1"
        mside = int(os.environ.get(MODEL_TEAM_SIDE_ENV, "1"))
        opp_set = os.environ.get(OPP_TEAM_SET_ENV, "")
        if opp_set:
            oside = int(os.environ.get(OPP_TEAM_SIDE_ENV, "0"))
            if model_on and oside == mside:
                raise ValueError("the model team and the team-set team must go to different sides")
            team, info = set_team(opp_set, dex, rules, f"{self.seed}-{self.label}-{pair}-opp")
            if team is not None:
                if oside == 0:
                    team_a = team
                else:
                    team_b = team
            extra.update({"opp_team_side": oside, **info})
        if model_on:
            team = model_team(dex, rules, random.Random(f"{self.seed}-{self.label}-{pair}-{swap}-model"))
            if mside == 0:
                team_a = team
            else:
                team_b = team
            extra.update({"model_team_side": mside, "model_team": [str(s.species) for s in team]})
        battle = Battle(dex, team_a, team_b, seed=battle_seed, rules=rules, log=False,
                        max_turns=max_turns or self.max_turns or ENGINE_MAX_TURNS)
        battle.start()
        if self.rule_set != "v1":
            extra["rule_set"] = self.rule_set                # v1 assignments stay exactly as they were
        if self.forced:
            extra["forced"] = dict(self.forced)              # which rules this run forced on (a paired test)
        return battle, {"pair": pair, "swap": swap, "k": self.label,
                        "changed": {key: rules.values[key] for key in changed}, **extra}


# ---------------------------------------------------------------- engine-only runs (RareCandy vs Greedy)
def play_pair(job: dict) -> list[dict]:
    """Both games of one pair between two of our bots, straight in the engine. Rows match the façade's results."""
    from battle_bot.h2h import make_bot
    sweep = RuleSweep(job["flips"], job["seed"])
    names, rows = tuple(job["names"]), []
    for swap in (0, 1):
        battle_seed = job["battle_seed"] + 2 * job["pair"] + swap
        row = {"format": FORMAT, "p1": names[0], "p2": names[1], "winner": None, "turns": 0,
               "warnings": 0, "error": False}
        try:
            battle, row["assignment"] = sweep.build(job["pair"], swap, battle_seed, max_turns=1000)
            policies = [make_bot(job["bots"][s], battle.dex, battle.rules, 2 * battle_seed + s) for s in (0, 1)]
            for s, policy in enumerate(policies):             # the L7 decision log records which game this is
                if callable(getattr(policy, "set_context", None)):
                    policy.set_context({"room": f"local-{job['pair']}-{swap}-{s}", **row["assignment"]})
            step = 0
            while not battle.ended and step < LOCAL_MAX_STEPS:
                choices = {}
                for s in (0, 1):
                    action = policies[s](battle, s, step)
                    if action is not None:
                        choices[s] = action
                battle.step(choices)
                step += 1
            if battle.ended and battle.winner in (0, 1):
                row["winner"] = names[battle.winner]
            row["turns"], row["finished"] = battle.turn, bool(battle.ended)
        except Exception as exc:                  # recorded and excluded from the scores
            row["error"], row["error_text"] = True, f"{type(exc).__name__}: {exc}"[:300]
        rows.append(row)
    return rows


def run_local(args) -> None:
    jobs = [{"flips": args.flips, "seed": args.seed, "pair": p, "battle_seed": args.battle_seed,
             "bots": (args.a, args.b), "names": tuple(args.names.split(","))} for p in range(args.pairs)]
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    ctx = multiprocessing.get_context("spawn")
    done = 0
    with out.open("w", encoding="utf-8") as fh, ProcessPoolExecutor(args.workers, mp_context=ctx) as pool:
        for fut in as_completed([pool.submit(play_pair, job) for job in jobs]):
            for row in fut.result():
                fh.write(json.dumps(row) + "\n")
            fh.flush()
            done += 1
            if done % 20 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} pairs", flush=True)


def describe(args) -> None:
    fields = eligible_fields()
    print(f"{len(fields)} rules can change: {', '.join(f.key for f in fields)}")
    print(f"fixed: {', '.join(FIXED)}")
    sweep = RuleSweep(args.flips, args.seed)
    for p in range(args.pairs):
        rules, changed, _, team_a, team_b = sweep.draw(p)
        change_text = ", ".join(f"{key}={rules.values[key]}" for key in changed) or "(Gen 3 OU)"
        print(f"pair {p}: {change_text}")
        print(f"    A: {' '.join(s.species for s in team_a)}   B: {' '.join(s.species for s in team_b)}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("describe", "local"):
        p = sub.add_parser(name)
        p.add_argument("--flips", default="1", help="rules changed per pair: 0, 1, 2, ... or 'all'")
        p.add_argument("--pairs", type=int, default=5)
        p.add_argument("--seed", type=int, default=RULES_SEED)
        p.add_argument("--rule-set", choices=RULE_SETS, default=None,
                       help=f"rule list: v1 (default, the original block) or v2 (also R1-R8); sets {RULE_SET_ENV}")
    loc = sub.choices["local"]
    loc.add_argument("--a", default="greedy", help="bot in seat p1 (h2h spec)")
    loc.add_argument("--b", default="search:sharp:checkpoints/vq100k.pt", help="bot in seat p2 (h2h spec)")
    loc.add_argument("--names", default="Greedy,RareCandy", help="names of seats p1,p2 in the results")
    loc.add_argument("--battle-seed", type=int, default=BATTLE_SEED)
    loc.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    loc.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.rule_set:
        os.environ[RULE_SET_ENV] = args.rule_set          # inherited by the spawned workers
    (describe if args.command == "describe" else run_local)(args)


if __name__ == "__main__":
    main()