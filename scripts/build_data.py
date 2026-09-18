"""Build the per-entity JSON data files for the gen 3 battle project.

Reads the raw sources fetched by ``fetch_raw.py`` and writes:

    data/pokemon/<id>.json     one file per species in the species pool
    data/move/<id>.json        one file per move in the move pool
    data/ability/<id>.json     one file per ability carried by a pool species
    data/item/<id>.json        one file per item in the item pool
    data/typechart.json        gen 3 type chart (+ status immunities, Hidden Power IVs)
    data/natures.json          nature stat multipliers
    data/format_gen3ou.json    Smogon [Gen 3] OU ruleset / banlist
    data/pools.json            pool membership, selection parameters, coverage numbers
    data/reference/*.json      (only with --with-reference) complete gen 3 tables for
                               out-of-pool legality checks and future expansion

Pool selection (all from Smogon gen3ou usage stats at the chosen cutoff):
  * species: most-used species until cumulative usage >= --species-coverage
  * moves:   usage weighted over pool species until >= --move-coverage, plus any
             move with >= --per-species-min share on some pool species, plus
             mandatory engine moves (Struggle, Hidden Power base)
  * items:   same scheme with --item-coverage / --per-species-item-min
  * abilities: every ability a pool species can have

Field names follow Pokemon Showdown's dex schema (camelCase) so entries can be
cross-referenced with Showdown's implementation.  Fields we add are documented
in the README.

Usage:
    python scripts/build_data.py [--month 2026-08] [--cutoff 1760]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tsparse import FUNC, UNDEFINED, parse_exported_object, split_handlers  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DATA = ROOT / "data"

GEN = 3
MAX_SPECIES_NUM = 386
MAX_MOVE_NUM = 354
MAX_ABILITY_NUM = 76

# Gen 1-3: damage category is decided by the move's type, not the move.
PHYSICAL_TYPES = {"Normal", "Fighting", "Flying", "Poison", "Ground", "Rock", "Bug", "Ghost", "Steel"}

# Showdown fields that only exist for later generations / other contexts.
MOVE_STRIP = {"contestType", "zMove", "maxMove", "isZ", "isMax", "realMove", "gmaxPower", "zMovePower"}
SPECIES_STRIP = {"otherFormes", "formeOrder", "cosmeticFormes", "canGigantamax", "cannotDynamax",
                 "requiredItem", "requiredItems", "requiredAbility", "requiredMove", "battleOnly",
                 "changesFrom", "canHatch", "maxHP", "tags", "color", "eggGroups", "baseSpecies",
                 "baseForme", "forme", "isNonstandard", "unreleasedHidden", "maleOnlyHidden",
                 "evoType", "evoCondition", "evoItem", "evoMove", "evoRegion", "gender", "genderRatio"}
ITEM_STRIP = {"spritenum", "fling", "megaStone", "megaEvolves", "zMove", "zMoveType", "zMoveFrom",
              "onPlate", "onDrive", "onMemory", "forcedForme", "isPokeball", "isGem", "isNonstandard",
              "inherit"}
ABILITY_STRIP = {"isNonstandard", "inherit"}

STAT_ORDER = ["hp", "atk", "def", "spa", "spd", "spe"]


# --------------------------------------------------------------------------- helpers
def to_id(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def load_json(rel: str):
    return json.loads((RAW / rel).read_text(encoding="utf-8"))


def load_ts(rel: str) -> dict:
    p = RAW / rel
    if not p.exists():
        return {}
    return parse_exported_object(p.read_text(encoding="utf-8"))


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def move_gen(num: int) -> int:
    return 1 if num <= 165 else 2 if num <= 251 else 3 if num <= 354 else 4


def species_gen(num: int) -> int:
    return 1 if num <= 151 else 2 if num <= 251 else 3 if num <= 386 else 4


def gen3_text(entry: dict | None) -> dict:
    """Pick desc/shortDesc valid for gen 3 from a Showdown text entry.

    ``genN`` sub-objects describe behaviour in generation N *and earlier*, so
    the applicable override is the smallest N >= 3 that is present.
    """
    out: dict = {}
    if not entry:
        return out
    for key in ("desc", "shortDesc"):
        if key in entry:
            out[key] = entry[key]
    overrides = sorted((int(k[3:]), v) for k, v in entry.items() if re.fullmatch(r"gen\d", k) and isinstance(v, dict))
    for n, sub in overrides:
        if n >= GEN:
            for key in ("desc", "shortDesc"):
                if key in sub:
                    out[key] = sub[key]
            break
    return out


def apply_mod_chain(base: dict, mods: list[dict]) -> dict:
    """Apply Showdown mod tables (outermost gen first) on top of *base* entries.

    Entries with ``inherit: true`` patch the base entry; ``undefined`` values
    delete the inherited key.  Entries without ``inherit`` replace it.
    """
    out = {k: dict(v) for k, v in base.items() if isinstance(v, dict)}
    for mod in mods:
        for k, v in mod.items():
            if not isinstance(v, dict):
                continue
            if v.get("inherit") and k in out:
                cur = out[k]
                for kk, vv in v.items():
                    if kk == "inherit":
                        continue
                    if vv is UNDEFINED:
                        cur.pop(kk, None)
                    else:
                        cur[kk] = vv
            else:
                out[k] = {kk: vv for kk, vv in v.items() if vv is not UNDEFINED}
    return out


def coverage_pool(weights: Counter, coverage: float) -> list[str]:
    total = sum(weights.values())
    picked, cum = [], 0.0
    for name, w in weights.most_common():
        picked.append(name)
        cum += w / total
        if cum >= coverage:
            break
    return picked


def parse_spread(s: str) -> dict | None:
    m = re.fullmatch(r"([A-Za-z]+):(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)", s)
    if not m:
        return None
    return {"nature": m.group(1), "evs": dict(zip(STAT_ORDER, map(int, m.groups()[1:])))}


def poke_env_handlers(obj: dict) -> tuple[dict, list[str]]:
    """poke-env exports function-valued fields as ``"onTry": "onTry"``."""
    data, handlers = {}, []
    for k, v in obj.items():
        if isinstance(v, str) and v == k:
            handlers.append(k)
        elif isinstance(v, dict):
            sub, sub_h = poke_env_handlers(v)
            sub = {kk: vv for kk, vv in sub.items() if vv is not None}  # null == "no inherit"
            if sub_h:
                sub["handlers"] = sub_h
            data[k] = sub
        else:
            data[k] = v
    return data, sorted(handlers)


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", default="2026-08")
    ap.add_argument("--cutoff", type=int, default=1760, help="Smogon rating cutoff used for pool selection")
    ap.add_argument("--species-coverage", type=float, default=0.995)
    ap.add_argument("--move-coverage", type=float, default=0.995)
    ap.add_argument("--per-species-min", type=float, default=0.10, help="include a move if >= this share on some pool species")
    ap.add_argument("--item-coverage", type=float, default=0.999)
    ap.add_argument("--per-species-item-min", type=float, default=0.02)
    ap.add_argument("--clean", action="store_true", help="delete generated folders before writing")
    ap.add_argument("--with-reference", action="store_true",
                    help="also write data/reference/ (complete gen 3 tables; only needed for out-of-pool legality / Showdown play)")
    args = ap.parse_args()

    # ---- load raw --------------------------------------------------------------
    moves_raw = load_json("poke_env/gen3moves.json")
    dex_raw = load_json("poke_env/gen3pokedex.json")
    typechart = load_json("poke_env/gen3typechart.json")
    learnsets = load_json("poke_env/learnset.json")
    natures = load_json("poke_env/natures.json")
    usage = load_json(f"usage/gen3ou-{args.cutoff}-{args.month}.json")

    items_ts = load_ts("showdown/data/items.ts")
    abilities_ts = load_ts("showdown/data/abilities.ts")
    text_items = load_ts("showdown/data/text/items.ts")
    text_abilities = load_ts("showdown/data/text/abilities.ts")
    text_moves = load_ts("showdown/data/text/moves.ts")
    formats_data = load_ts("showdown/data/mods/gen3/formats-data.ts")
    rulesets_gen3 = load_ts("showdown/data/mods/gen3/rulesets.ts")
    formats_src = (RAW / "showdown/config/formats.ts").read_text(encoding="utf-8")

    # gen3 <- gen4 <- ... <- gen8 <- base: apply from gen8 down to gen3
    item_mods = [load_ts(f"showdown/data/mods/gen{g}/items.ts") for g in range(8, 2, -1)]
    ability_mods = [load_ts(f"showdown/data/mods/gen{g}/abilities.ts") for g in range(8, 2, -1)]
    items_all = apply_mod_chain(items_ts, item_mods)
    abilities_all = apply_mod_chain(abilities_ts, ability_mods)

    # ---- gen 3 universe --------------------------------------------------------
    GEN3_FORMES = {"Attack", "Defense", "Speed", "Sunny", "Rainy", "Snowy"}  # Deoxys / Castform
    species_gen3 = {
        sid: sp for sid, sp in dex_raw.items()
        if 1 <= sp.get("num", 0) <= MAX_SPECIES_NUM
        and (not sp.get("forme") or sp.get("forme") in GEN3_FORMES)
        and not sp.get("isNonstandard")
    }
    name_to_id = {sp["name"]: sid for sid, sp in species_gen3.items()}

    moves_gen3 = {
        mid: mv for mid, mv in moves_raw.items()
        if 1 <= mv.get("num", 0) <= MAX_MOVE_NUM and not mv.get("isNonstandard")
    }
    abilities_gen3 = {
        aid: ab for aid, ab in abilities_all.items()
        if 1 <= ab.get("num", 0) <= MAX_ABILITY_NUM and not ab.get("isNonstandard")
    }
    items_gen3 = {
        iid: it for iid, it in items_all.items()
        if 1 <= it.get("gen", 99) <= GEN and not it.get("isNonstandard")
    }
    # poke-env's gen 3 pokedex keeps later-gen ability slots (e.g. Porygon2's
    # Download); Showdown rejects those in the validator, so drop them here.
    for sp in species_gen3.values():
        sp["abilities"] = {slot: ab for slot, ab in sp["abilities"].items()
                           if slot in ("0", "1") and to_id(ab) in abilities_gen3}
    print(f"gen 3 universe: {len(species_gen3)} species, {len(moves_gen3)} moves, "
          f"{len(abilities_gen3)} abilities, {len(items_gen3)} items")

    # ---- format ----------------------------------------------------------------
    m = re.search(r'name:\s*"\[Gen 3\] OU",\s*mod:\s*\'gen3\',\s*ruleset:\s*\[(.*?)\],\s*banlist:\s*\[(.*?)\]',
                  formats_src, re.S)
    if not m:
        raise SystemExit("could not find [Gen 3] OU in formats.ts")
    ruleset = re.findall(r"'([^']+)'", m.group(1))
    banlist = re.findall(r"'([^']+)'", m.group(2))
    standard = rulesets_gen3.get("standard", {}).get("ruleset", [])
    banned_ids = {to_id(b) for b in banlist}
    fmt = OrderedDict(
        name="[Gen 3] OU",
        mod="gen3",
        ruleset=ruleset,
        standardRulesetExpanded=standard,
        banlist=banlist,
        source="pokemon-showdown config/formats.ts + data/mods/gen3/rulesets.ts",
        notes=[
            "'Uber' bans every species whose gen 3 tier is Uber (see reference/species_gen3_all.json).",
            "Entries with '+' are combination bans (e.g. Baton Pass + Mean Look on one set).",
            "No Team Preview in gen 3; Sleep Clause Mod: only one opposing Pokemon may be put to sleep at a time.",
        ],
    )

    # ---- usage-derived pools -----------------------------------------------------
    udata = usage["data"]
    species_weights = Counter()
    for name, d in udata.items():
        sid = to_id(name)
        if sid in species_gen3:
            species_weights[sid] = d["usage"]
        else:
            print(f"  warn: usage species {name!r} not in gen 3 dex, skipped")
    pool_species = coverage_pool(species_weights, args.species_coverage)
    species_cov = sum(species_weights[s] for s in pool_species) / sum(species_weights.values())

    def usage_entry(sid: str) -> dict:
        for name, d in udata.items():
            if to_id(name) == sid:
                return d
        return {}

    move_weights, item_weights = Counter(), Counter()
    per_species_moves: dict[str, dict[str, float]] = {}
    per_species_items: dict[str, dict[str, float]] = {}
    for sid in pool_species:
        d = usage_entry(sid)
        count = sum(d["Abilities"].values()) or 1.0
        mv = {k: w / count for k, w in d["Moves"].items() if k}
        it = {k: w / count for k, w in d["Items"].items() if k and k != "nothing"}
        per_species_moves[sid] = mv
        per_species_items[sid] = it
        for k, w in d["Moves"].items():
            if k:
                move_weights[k] += w
        for k, w in d["Items"].items():
            if k and k != "nothing":
                item_weights[k] += w

    pool_moves = set(coverage_pool(move_weights, args.move_coverage))
    for sid, mv in per_species_moves.items():
        pool_moves |= {k for k, f in mv.items() if f >= args.per_species_min}
    pool_moves |= {"struggle", "hiddenpower"}
    unknown = sorted(k for k in pool_moves if k not in moves_gen3)
    if unknown:
        print(f"  warn: usage moves not in gen 3 dex, dropped: {unknown}")
    pool_moves = sorted(k for k in pool_moves if k in moves_gen3 and k not in banned_ids)
    move_cov = sum(move_weights[k] for k in pool_moves) / sum(move_weights.values())

    pool_items = set(coverage_pool(item_weights, args.item_coverage))
    for sid, it in per_species_items.items():
        pool_items |= {k for k, f in it.items() if f >= args.per_species_item_min}
    unknown = sorted(k for k in pool_items if k not in items_gen3)
    if unknown:
        print(f"  warn: usage items not in gen 3 dex, dropped: {unknown}")
    pool_items = sorted(k for k in pool_items if k in items_gen3 and k not in banned_ids)
    item_cov = sum(item_weights[k] for k in pool_items) / sum(item_weights.values())

    pool_abilities = set()
    for sid in pool_species:
        for slot, ab in species_gen3[sid]["abilities"].items():
            if slot in ("0", "1"):
                pool_abilities.add(to_id(ab))
    pool_abilities = sorted(pool_abilities)

    print(f"pools: {len(pool_species)} species ({species_cov:.2%}), {len(pool_moves)} moves ({move_cov:.2%}), "
          f"{len(pool_abilities)} abilities, {len(pool_items)} items ({item_cov:.2%})")

    # ---- learnsets ---------------------------------------------------------------
    def chain(sid: str) -> list[str]:
        out, cur, seen = [sid], sid, {sid}
        while True:
            prevo = species_gen3.get(cur, {}).get("prevo")
            if not prevo:
                break
            pid = to_id(prevo)
            if pid not in species_gen3 or pid in seen:
                break
            out.append(pid)
            seen.add(pid)
            cur = pid
        return out

    def gen3_learnset(sid: str) -> dict[str, dict[str, list[str]]]:
        """{move_id: {species_in_evo_chain: [gen3 source codes]}}"""
        result: dict[str, dict[str, list[str]]] = {}
        for sp in chain(sid):
            ls = learnsets.get(sp, {}).get("learnset", {})
            for mid, sources in ls.items():
                s3 = sorted(s for s in sources if s.startswith("3"))
                if s3 and mid in moves_gen3:
                    result.setdefault(mid, {})[sp] = s3
        return dict(sorted(result.items()))

    learnsets_gen3 = {sid: gen3_learnset(sid) for sid in species_gen3}

    # ---- species files -----------------------------------------------------------
    if args.clean:
        for sub in ("pokemon", "move", "ability", "item", "reference"):
            shutil.rmtree(DATA / sub, ignore_errors=True)

    hp_variants = [m_ for m_ in pool_moves if m_.startswith("hiddenpower") and m_ != "hiddenpower"]

    def species_record(sid: str, full: bool) -> OrderedDict:
        sp = species_gen3[sid]
        rec: OrderedDict = OrderedDict()
        rec["id"] = sid
        rec["name"] = sp["name"]
        rec["num"] = sp["num"]
        rec["gen"] = species_gen(sp["num"])
        if sp.get("forme"):
            rec["forme"] = sp["forme"]
            rec["baseSpecies"] = to_id(sp.get("baseSpecies", sp["name"]))
        rec["types"] = sp["types"]
        rec["baseStats"] = OrderedDict((k, sp["baseStats"][k]) for k in STAT_ORDER)
        rec["abilities"] = [to_id(v) for k, v in sorted(sp["abilities"].items()) if k in ("0", "1")]
        rec["heightm"] = sp.get("heightm")
        rec["weightkg"] = sp.get("weightkg")
        if "gender" in sp:
            rec["gender"] = sp["gender"]
        else:
            rec["genderRatio"] = sp.get("genderRatio", {"M": 0.5, "F": 0.5})
        rec["prevo"] = to_id(sp["prevo"]) if sp.get("prevo") and to_id(sp["prevo"]) in species_gen3 else None
        rec["evos"] = [to_id(e) for e in sp.get("evos", []) if to_id(e) in species_gen3]
        if sp.get("evoLevel"):
            rec["evoLevel"] = sp["evoLevel"]
        rec["tierGen3"] = formats_data.get(sid, {}).get("tier")
        rec["bannedInGen3OU"] = rec["tierGen3"] == "Uber"
        rec["canSketch"] = "sketch" in learnsets_gen3[sid]
        rec["inPool"] = sid in pool_species
        if full:
            ls = learnsets_gen3[sid]
            rec["learnsetGen3"] = ls
            lp = [m_ for m_ in pool_moves if m_ in ls]
            if "hiddenpower" in ls:
                lp += hp_variants
            if rec["canSketch"]:
                lp = list(pool_moves)
            rec["learnsetPool"] = sorted(set(lp))
            d = usage_entry(sid)
            if d:
                count = sum(d["Abilities"].values()) or 1.0
                spreads = []
                for s, w in sorted(d["Spreads"].items(), key=lambda kv: -kv[1])[:10]:
                    p = parse_spread(s)
                    if p:
                        p["share"] = round(w / count, 4)
                        spreads.append(p)
                rec["usageGen3OU"] = OrderedDict(
                    source=f"smogon.com/stats/{args.month}/chaos/gen3ou-{args.cutoff}.json",
                    usage=round(d["usage"], 5),
                    rawCount=d["Raw count"],
                    weightedCount=round(count, 2),
                    moves=OrderedDict((k, round(v, 4)) for k, v in sorted(per_species_moves[sid].items(), key=lambda kv: -kv[1]) if v >= 0.001),
                    abilities=OrderedDict((k, round(w / count, 4)) for k, w in sorted(d["Abilities"].items(), key=lambda kv: -kv[1])),
                    items=OrderedDict((k, round(v, 4)) for k, v in sorted(per_species_items[sid].items(), key=lambda kv: -kv[1]) if v >= 0.005),
                    spreads=spreads,
                    teammates=OrderedDict((to_id(k), round(w / count, 4)) for k, w in sorted(d["Teammates"].items(), key=lambda kv: -kv[1])[:15]),
                )
        return rec

    for sid in pool_species:
        dump(DATA / "pokemon" / f"{sid}.json", species_record(sid, full=True))
    if args.with_reference:
        dump(DATA / "reference" / "species_gen3_all.json",
             OrderedDict((sid, species_record(sid, full=False)) for sid in sorted(species_gen3, key=lambda s: (species_gen3[s]["num"], s))))
        dump(DATA / "reference" / "learnsets_gen3.json", learnsets_gen3)

    # ---- move files ---------------------------------------------------------------
    def move_record(mid: str) -> OrderedDict:
        raw = moves_gen3[mid]
        data, handlers = poke_env_handlers(raw)
        rec: OrderedDict = OrderedDict()
        rec["id"] = mid
        rec["name"] = data["name"]
        rec["num"] = data["num"]
        rec["gen"] = move_gen(data["num"])
        rec["type"] = data["type"]
        modern = data.get("category", "Status")
        rec["category"] = "Status" if modern == "Status" else ("Physical" if data["type"] in PHYSICAL_TYPES else "Special")
        rec["categoryModern"] = modern
        rec["basePower"] = data.get("basePower", 0)
        rec["accuracy"] = data.get("accuracy", True)   # true == never misses (Showdown convention)
        rec["pp"] = data.get("pp")
        rec["priority"] = data.get("priority", 0)
        rec["target"] = data.get("target")
        rec["flags"] = data.get("flags", {})
        skip = set(rec) | MOVE_STRIP | {"isNonstandard", "condition"}
        for k in sorted(data):
            if k not in skip and data[k] is not None:
                rec[k] = data[k]
        if "condition" in data:
            rec["condition"] = data["condition"]
        rec["handlers"] = handlers
        rec.update(gen3_text(text_moves.get(mid)))
        rec["bannedInGen3OU"] = mid in banned_ids
        rec["inPool"] = mid in pool_moves
        if move_weights.get(mid):
            rec["usageGen3OU"] = OrderedDict(
                shareOfMoveSlots=round(move_weights[mid] / sum(move_weights.values()), 5),
                speciesUsing=sorted(sid for sid, mv in per_species_moves.items() if mv.get(mid, 0) >= 0.01),
            )
        return rec

    for mid in pool_moves:
        dump(DATA / "move" / f"{mid}.json", move_record(mid))
    if args.with_reference:
        dump(DATA / "reference" / "moves_gen3_all.json",
             OrderedDict((mid, move_record(mid)) for mid in sorted(moves_gen3, key=lambda m_: (moves_gen3[m_]["num"], m_))))

    # ---- ability files ------------------------------------------------------------
    species_by_ability = defaultdict(list)
    for sid, sp in species_gen3.items():
        for slot, ab in sp["abilities"].items():
            if slot in ("0", "1"):
                species_by_ability[to_id(ab)].append(sid)

    def ability_record(aid: str) -> OrderedDict:
        data, handlers = split_handlers(abilities_gen3[aid])
        rec: OrderedDict = OrderedDict()
        rec["id"] = aid
        rec["name"] = data["name"]
        rec["num"] = data["num"]
        rec["rating"] = data.get("rating")
        rec["flags"] = data.get("flags", {})
        for k in sorted(data):
            if k not in rec and k not in ABILITY_STRIP and k not in ("name", "num", "rating", "flags"):
                rec[k] = data[k]
        rec["handlers"] = handlers
        rec.update(gen3_text(text_abilities.get(aid)))
        rec["bannedInGen3OU"] = aid in banned_ids
        rec["inPool"] = aid in pool_abilities
        rec["species"] = sorted(species_by_ability.get(aid, []))
        return rec

    for aid in pool_abilities:
        dump(DATA / "ability" / f"{aid}.json", ability_record(aid))
    if args.with_reference:
        dump(DATA / "reference" / "abilities_gen3_all.json",
             OrderedDict((aid, ability_record(aid)) for aid in sorted(abilities_gen3, key=lambda a: abilities_gen3[a]["num"])))

    # ---- item files ---------------------------------------------------------------
    def item_record(iid: str) -> OrderedDict:
        data, handlers = split_handlers(items_gen3[iid])
        rec: OrderedDict = OrderedDict()
        rec["id"] = iid
        rec["name"] = data["name"]
        rec["num"] = data.get("num")
        rec["gen"] = data.get("gen")
        rec["isBerry"] = bool(data.get("isBerry", False))
        rec["isChoice"] = bool(data.get("isChoice", False))
        for k in sorted(data):
            if k not in rec and k not in ITEM_STRIP and k not in ("name", "num", "gen", "isBerry", "isChoice", "naturalGift"):
                rec[k] = data[k]
        rec["handlers"] = handlers
        rec.update(gen3_text(text_items.get(iid)))
        rec["bannedInGen3OU"] = iid in banned_ids
        rec["inPool"] = iid in pool_items
        if item_weights.get(iid):
            rec["usageGen3OU"] = OrderedDict(
                shareOfItemSlots=round(item_weights[iid] / sum(item_weights.values()), 5),
                speciesUsing=sorted(sid for sid, it in per_species_items.items() if it.get(iid, 0) >= 0.01),
            )
        return rec

    for iid in pool_items:
        dump(DATA / "item" / f"{iid}.json", item_record(iid))
    if args.with_reference:
        dump(DATA / "reference" / "items_gen3_all.json",
             OrderedDict((iid, item_record(iid)) for iid in sorted(items_gen3, key=lambda i: (items_gen3[i].get("num", 0), i))))

    # ---- misc tables --------------------------------------------------------------
    tc = OrderedDict()
    tc["legend"] = {"damageTaken": {"0": "neutral (x1)", "1": "weak (x2)", "2": "resist (x0.5)", "3": "immune (x0)"},
                    "statusKeys": "brn/par/prankster/psn/tox/frz/sandstorm/hail etc. = immunity to that status/weather",
                    "HPivs": "IVs (all others 31) that produce this Hidden Power type in gen 3+",
                    "HPdvs": "gen 2 DVs, not used in gen 3"}
    tc["types"] = OrderedDict((k.capitalize(), v) for k, v in sorted(typechart.items()))
    dump(DATA / "typechart.json", tc)
    dump(DATA / "natures.json", natures)
    dump(DATA / "format_gen3ou.json", fmt)

    pools = OrderedDict(
        source=OrderedDict(metagame="gen3ou", month=args.month, cutoff=args.cutoff,
                           battles=usage["info"]["number of battles"]),
        parameters=OrderedDict(speciesCoverage=args.species_coverage, moveCoverage=args.move_coverage,
                               perSpeciesMoveMin=args.per_species_min, itemCoverage=args.item_coverage,
                               perSpeciesItemMin=args.per_species_item_min,
                               mandatoryMoves=["struggle", "hiddenpower"]),
        coverage=OrderedDict(species=round(species_cov, 5), moves=round(move_cov, 5), items=round(item_cov, 5)),
        counts=OrderedDict(species=len(pool_species), moves=len(pool_moves), abilities=len(pool_abilities), items=len(pool_items)),
        species=pool_species,
        speciesUsage=OrderedDict((s, round(species_weights[s], 5)) for s in pool_species),
        moves=pool_moves,
        abilities=pool_abilities,
        items=pool_items,
    )
    dump(DATA / "pools.json", pools)

    # moves whose Showdown implementation needs custom code (informational)
    custom = sorted(m_ for m_ in pool_moves if move_record(m_)["handlers"] or "condition" in move_record(m_))
    print(f"pool moves needing custom handlers: {len(custom)} / {len(pool_moves)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
