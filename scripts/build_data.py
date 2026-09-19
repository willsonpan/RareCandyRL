"""Build the per-generation, per-entity JSON data files.

Reads the raw sources fetched by ``fetch_raw.py`` and writes, for each generation G in 1..3:

    data/genG/pokemon/<id>.json   species in the genGou pool (one file each)
    data/genG/move/<id>.json      moves in the pool
    data/genG/ability/<id>.json   abilities carried by pool species (gen 3 only; none before)
    data/genG/item/<id>.json      items in the pool (gen 2-3; none in gen 1)
    data/genG/format.json         Smogon [Gen G] OU ruleset / banlist
    data/genG/pools.json          pool membership, selection parameters, coverage
    data/typecharts/<chart>.json  selectable type charts (gen1: 15 types, gen2_5: 17 types)
    data/natures.json             shared nature table

Species carry ``typesByChart`` and moves ``typeByChart``: their typing in each chart's era
(None if they did not exist then), used by ``Dex.load(gen, chart)`` to derive modified pools.
    data/genG/reference/*.json    (--with-reference) complete tables for that generation

Pool selection (from Smogon usage statistics at the chosen cutoff):
  * species: most-used until cumulative usage >= --species-coverage
  * moves:   usage weighted over pool species until >= --move-coverage, plus any move with
             >= --per-species-min share on some pool species, plus Struggle / base Hidden Power;
             moves the engine does not implement (UNSUPPORTED_MOVES) are excluded and reported
  * items:   same scheme with --item-coverage / --per-species-item-min
  * abilities: every ability a pool species can have

Field names follow Pokemon Showdown's dex schema (camelCase).  Move ``category`` is derived
from the type for gens 1-3.

Usage:
    python scripts/build_data.py [--gen 1 2 3] [--month 2026-08] [--cutoff 1760] [--clean]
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
from tsparse import UNDEFINED, parse_exported_object, split_handlers  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DATA = ROOT / "data"

# Gen 1-3: damage category is decided by the move's type.
PHYSICAL_TYPES = {"Normal", "Fighting", "Flying", "Poison", "Ground", "Rock", "Bug", "Ghost", "Steel"}
GEN1_TYPES = ["Normal", "Fire", "Water", "Electric", "Grass", "Ice", "Fighting", "Poison", "Ground", "Flying", "Psychic",
              "Bug", "Rock", "Ghost", "Dragon"]
# selectable type charts: id -> (poke-env chart file, type names, max species/move dex numbers that carry that era's native typing)
CHARTS = {
    "gen1": ("gen1", GEN1_TYPES, 151, 165),
    "gen2_5": ("gen3", GEN1_TYPES + ["Dark", "Steel"], 386, 354),
}
MAX_SPECIES = {1: 151, 2: 251, 3: 386}
MAX_MOVE = {1: 165, 2: 251, 3: 354}
MAX_ABILITY = {1: 0, 2: 0, 3: 76}
GEN_FORMES = {"Attack", "Defense", "Speed", "Sunny", "Rainy", "Snowy"}   # Deoxys / Castform (gen 3)

# Moves whose behaviour the engine does not implement faithfully; excluded from every pool.
UNSUPPORTED_MOVES = {
    "rollout", "bide", "mimic", "transform", "metronome", "sketch", "rage", "thrash", "petaldance", "outrage",
    "furycutter", "conversion", "conversion2", "mirrormove", "disable", "spite", "magnitude", "triplekick",
    "dig", "fly", "skullbash", "skyattack", "razorwind", "attract", "snore", "dreameater", "assist", "focusenergy",
    "lockon", "mindreader",
}

MOVE_STRIP = {"contestType", "zMove", "maxMove", "isZ", "isMax", "realMove", "gmaxPower", "zMovePower"}
ITEM_STRIP = {"spritenum", "fling", "megaStone", "megaEvolves", "zMove", "zMoveType", "zMoveFrom", "onPlate", "onDrive",
              "onMemory", "forcedForme", "isPokeball", "isGem", "isNonstandard", "inherit"}
ABILITY_STRIP = {"isNonstandard", "inherit"}
STAT_ORDER = ["hp", "atk", "def", "spa", "spd", "spe"]


# --------------------------------------------------------------------------- helpers
def to_id(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def load_json(rel: str):
    return json.loads((RAW / rel).read_text(encoding="utf-8"))


def load_ts(rel: str) -> dict:
    p = RAW / rel
    return parse_exported_object(p.read_text(encoding="utf-8")) if p.exists() else {}


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def move_gen(num: int) -> int:
    return 1 if num <= 165 else 2 if num <= 251 else 3 if num <= 354 else 4


def species_gen(num: int) -> int:
    return 1 if num <= 151 else 2 if num <= 251 else 3 if num <= 386 else 4


def gen_text(entry: dict | None, gen: int) -> dict:
    """desc/shortDesc valid for *gen*: ``genN`` overrides describe generation N and earlier."""
    out: dict = {}
    if not entry:
        return out
    for key in ("desc", "shortDesc"):
        if key in entry:
            out[key] = entry[key]
    overrides = sorted((int(k[3:]), v) for k, v in entry.items() if re.fullmatch(r"gen\d", k) and isinstance(v, dict))
    for n, sub in overrides:
        if n >= gen:
            for key in ("desc", "shortDesc"):
                if key in sub:
                    out[key] = sub[key]
            break
    return out


def apply_mod_chain(base: dict, mods: list[dict]) -> dict:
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
    data, handlers = {}, []
    for k, v in obj.items():
        if isinstance(v, str) and v == k:
            handlers.append(k)
        elif isinstance(v, dict):
            sub, sub_h = poke_env_handlers(v)
            sub = {kk: vv for kk, vv in sub.items() if vv is not None}
            if sub_h:
                sub["handlers"] = sub_h
            data[k] = sub
        else:
            data[k] = v
    return data, sorted(handlers)


# --------------------------------------------------------------------------- one generation
def build_generation(gen: int, args, shared) -> None:
    fmt_id = f"gen{gen}ou"
    out_dir = DATA / f"gen{gen}"
    if args.clean:
        for sub in ("pokemon", "move", "ability", "item", "reference"):
            shutil.rmtree(out_dir / sub, ignore_errors=True)

    moves_raw = load_json(f"poke_env/gen{gen}moves.json")
    dex_raw = load_json(f"poke_env/gen{gen}pokedex.json")
    usage_path = RAW / f"usage/{fmt_id}-{args.cutoff}-{args.month}.json"
    if not usage_path.exists():   # gen 1/2 ladders publish 1630 instead of 1760 some months
        for alt in (1630, 1500):
            if (RAW / f"usage/{fmt_id}-{alt}-{args.month}.json").exists():
                usage_path = RAW / f"usage/{fmt_id}-{alt}-{args.month}.json"
                break
    cutoff = int(usage_path.stem.split("-")[1])
    usage = json.loads(usage_path.read_text(encoding="utf-8"))
    formats_data = load_ts(f"showdown/data/mods/gen{gen}/formats-data.ts")
    rulesets = load_ts(f"showdown/data/mods/gen{gen}/rulesets.ts")

    learnsets, text_moves, text_items, text_abilities, formats_src, items_all, abilities_all, era_dex = shared

    def types_by_chart(sid: str, num: int) -> dict[str, list[str] | None]:
        """Historical typing of a species under each selectable chart (None: species did not exist in that era)."""
        return {chart: (list(era_dex[chart][0][sid]["types"]) if num <= CHARTS[chart][2] and sid in era_dex[chart][0] else None)
                for chart in CHARTS}

    def type_by_chart(mid: str, num: int) -> dict[str, str | None]:
        return {chart: (era_dex[chart][1][mid]["type"] if num <= CHARTS[chart][3] and mid in era_dex[chart][1] else None)
                for chart in CHARTS}
    # item/ability mod chain for this generation: base <- gen8 <- ... <- genG
    item_mods = [load_ts(f"showdown/data/mods/gen{g}/items.ts") for g in range(8, gen - 1, -1)]
    items_gen_all = apply_mod_chain(items_all, item_mods)

    # ---- universe ------------------------------------------------------------------
    species = {
        sid: sp for sid, sp in dex_raw.items()
        if 1 <= sp.get("num", 0) <= MAX_SPECIES[gen] and (not sp.get("forme") or (gen == 3 and sp.get("forme") in GEN_FORMES))
        and not sp.get("isNonstandard")
    }
    moves = {mid: mv for mid, mv in moves_raw.items() if 1 <= mv.get("num", 0) <= MAX_MOVE[gen] and not mv.get("isNonstandard")}
    abilities = {aid: ab for aid, ab in abilities_all.items() if 1 <= ab.get("num", 0) <= MAX_ABILITY[gen] and not ab.get("isNonstandard")}
    items = {iid: it for iid, it in items_gen_all.items() if gen >= 2 and 1 <= it.get("gen", 99) <= gen and not it.get("isNonstandard")}
    for sp in species.values():   # only abilities that exist in this generation
        sp["abilities"] = {slot: ab for slot, ab in sp.get("abilities", {}).items() if slot in ("0", "1") and to_id(ab) in abilities}
    type_names = sorted({t for sp in species.values() for t in sp["types"]} | {mv["type"] for mv in moves.values() if mv.get("type") != "???"})
    print(f"gen {gen} universe: {len(species)} species, {len(moves)} moves, {len(abilities)} abilities, {len(items)} items, {len(type_names)} types")

    # ---- format --------------------------------------------------------------------
    m = re.search(r'name:\s*"\[Gen %d\] OU",\s*(?:desc:.*?,\s*)?mod:\s*\'gen%d\',\s*ruleset:\s*\[(.*?)\],\s*(?:banlist:\s*\[(.*?)\])?' % (gen, gen), formats_src, re.S)
    if not m:
        raise SystemExit(f"could not find [Gen {gen}] OU in formats.ts")
    ruleset = re.findall(r"'([^']+)'", m.group(1))
    banlist = re.findall(r"'([^']+)'", m.group(2) or "")
    standard = rulesets.get("standard", {})
    standard_banlist = [b if isinstance(b, str) else str(b) for b in standard.get("banlist", [])]
    banned_ids = {to_id(b) for b in banlist + standard_banlist if "+" not in b}
    fmt = OrderedDict(
        name=f"[Gen {gen}] OU", mod=f"gen{gen}", ruleset=ruleset,
        standardRulesetExpanded=standard.get("ruleset", []), banlist=banlist, standardBanlist=standard_banlist,
        source="pokemon-showdown config/formats.ts + data/mods/gen%d/rulesets.ts" % gen,
    )

    # ---- usage-derived pools -----------------------------------------------------------
    udata = usage["data"]
    species_weights = Counter()
    for name, d in udata.items():
        sid = to_id(name)
        if sid in species:
            species_weights[sid] = d["usage"]
        else:
            print(f"  warn: usage species {name!r} not in gen {gen} dex, skipped")
    pool_species = coverage_pool(species_weights, args.species_coverage)
    species_cov = sum(species_weights[s] for s in pool_species) / sum(species_weights.values())
    by_id = {to_id(name): d for name, d in udata.items()}

    move_weights, item_weights = Counter(), Counter()
    per_moves: dict[str, dict[str, float]] = {}
    per_items: dict[str, dict[str, float]] = {}
    for sid in pool_species:
        d = by_id[sid]
        count = sum(d["Abilities"].values()) or 1.0
        per_moves[sid] = {k: w / count for k, w in d["Moves"].items() if k}
        per_items[sid] = {k: w / count for k, w in d["Items"].items() if k and k != "nothing"}
        for k, w in d["Moves"].items():
            if k:
                move_weights[k] += w
        for k, w in d["Items"].items():
            if k and k != "nothing":
                item_weights[k] += w

    pool_moves = set(coverage_pool(move_weights, args.move_coverage))
    for mv in per_moves.values():
        pool_moves |= {k for k, f in mv.items() if f >= args.per_species_min}
    pool_moves |= {"struggle"}
    if any(k.startswith("hiddenpower") for k in pool_moves):
        pool_moves.add("hiddenpower")
    unknown = sorted(k for k in pool_moves if k not in moves)
    if unknown:
        print(f"  warn: usage moves not in gen {gen} dex, dropped: {unknown}")
    unsupported = sorted(k for k in pool_moves if k in UNSUPPORTED_MOVES)
    if unsupported:
        print(f"  note: excluded unsupported moves: {unsupported}")
    pool_moves = sorted(k for k in pool_moves if k in moves and k not in banned_ids and k not in UNSUPPORTED_MOVES)
    move_cov = sum(move_weights[k] for k in pool_moves) / (sum(move_weights.values()) or 1)

    pool_items: set[str] = set()
    if items:
        pool_items = set(coverage_pool(item_weights, args.item_coverage)) if item_weights else set()
        for it in per_items.values():
            pool_items |= {k for k, f in it.items() if f >= args.per_species_item_min}
        unknown = sorted(k for k in pool_items if k not in items)
        if unknown:
            print(f"  warn: usage items not in gen {gen} dex, dropped: {unknown}")
    pool_items = sorted(k for k in pool_items if k in items and k not in banned_ids)
    item_cov = sum(item_weights[k] for k in pool_items) / (sum(item_weights.values()) or 1)

    pool_abilities = sorted({to_id(ab) for sid in pool_species for ab in species[sid]["abilities"].values()})
    print(f"  pools: {len(pool_species)} species ({species_cov:.2%}), {len(pool_moves)} moves ({move_cov:.2%}), "
          f"{len(pool_abilities)} abilities, {len(pool_items)} items ({item_cov:.2%}) [cutoff {cutoff}]")

    # ---- learnsets ----------------------------------------------------------------------
    def chain(sid: str) -> list[str]:
        out, cur, seen = [sid], sid, {sid}
        while True:
            prevo = species.get(cur, {}).get("prevo")
            pid = to_id(prevo) if prevo else None
            if not pid or pid not in species or pid in seen:
                return out
            out.append(pid)
            seen.add(pid)
            cur = pid

    # gen 1-2 learnsets live in Showdown's per-gen mods; poke-env's learnset.json covers gen 3+.
    # Gen 2 may also use gen 1 sources (Time Capsule); gen 1 OU disallows tradebacks.
    prefixes = {1: ("1",), 2: ("1", "2"), 3: ("3",)}[gen]
    if gen <= 2:   # Showdown's gen 2 learnset file carries both "1X" and "2X" sources
        mod_learnsets = load_ts("showdown/data/mods/gen2/learnsets.ts")
        learnset_src = {sid: {"learnset": (v.get("learnset") or {})} for sid, v in mod_learnsets.items() if isinstance(v, dict)}
    else:
        learnset_src = learnsets

    def gen_learnset(sid: str) -> dict[str, dict[str, list[str]]]:
        result: dict[str, dict[str, list[str]]] = {}
        for sp in chain(sid):
            for mid, sources in learnset_src.get(sp, {}).get("learnset", {}).items():
                sg = sorted(s for s in sources if isinstance(s, str) and s[:1] in prefixes)
                if sg and mid in moves:
                    result.setdefault(mid, {})[sp] = sg
        return dict(sorted(result.items()))

    learnsets_gen = {sid: gen_learnset(sid) for sid in species}
    hp_variants = [m_ for m_ in pool_moves if m_.startswith("hiddenpower") and m_ != "hiddenpower"]

    # ---- species -------------------------------------------------------------------------
    def species_record(sid: str, full: bool) -> OrderedDict:
        sp = species[sid]
        rec: OrderedDict = OrderedDict()
        rec["id"] = sid
        rec["name"] = sp["name"]
        rec["num"] = sp["num"]
        rec["gen"] = species_gen(sp["num"])
        if sp.get("forme"):
            rec["forme"] = sp["forme"]
            rec["baseSpecies"] = to_id(sp.get("baseSpecies", sp["name"]))
        rec["types"] = sp["types"]
        rec["typesByChart"] = types_by_chart(sid, sp["num"])
        rec["baseStats"] = OrderedDict((k, sp["baseStats"][k]) for k in STAT_ORDER)
        rec["abilities"] = [to_id(v) for k, v in sorted(sp["abilities"].items())]
        rec["heightm"] = sp.get("heightm")
        rec["weightkg"] = sp.get("weightkg")
        if "gender" in sp:
            rec["gender"] = sp["gender"]
        else:
            rec["genderRatio"] = sp.get("genderRatio", {"M": 0.5, "F": 0.5})
        rec["prevo"] = to_id(sp["prevo"]) if sp.get("prevo") and to_id(sp["prevo"]) in species else None
        rec["evos"] = [to_id(e) for e in sp.get("evos", []) if to_id(e) in species]
        if sp.get("evoLevel"):
            rec["evoLevel"] = sp["evoLevel"]
        rec["tier"] = formats_data.get(sid, {}).get("tier")
        rec["bannedInOU"] = rec["tier"] == "Uber"
        rec["canSketch"] = "sketch" in learnsets_gen[sid]
        rec["inPool"] = sid in pool_species
        if full:
            ls = learnsets_gen[sid]
            rec["learnset"] = ls
            lp = [m_ for m_ in pool_moves if m_ in ls]
            if "hiddenpower" in ls:
                lp += hp_variants
            if rec["canSketch"]:
                lp = list(pool_moves)
            rec["learnsetPool"] = sorted(set(lp))
            d = by_id.get(sid)
            if d:
                count = sum(d["Abilities"].values()) or 1.0
                spreads = []
                for s, w in sorted(d["Spreads"].items(), key=lambda kv: -kv[1])[:10]:
                    p = parse_spread(s)
                    if p:
                        p["share"] = round(w / count, 4)
                        spreads.append(p)
                rec["usage"] = OrderedDict(
                    source=f"smogon.com/stats/{args.month}/chaos/{fmt_id}-{cutoff}.json",
                    usage=round(d["usage"], 5), rawCount=d["Raw count"], weightedCount=round(count, 2),
                    moves=OrderedDict((k, round(v, 4)) for k, v in sorted(per_moves[sid].items(), key=lambda kv: -kv[1]) if v >= 0.001),
                    abilities=OrderedDict((k, round(w / count, 4)) for k, w in sorted(d["Abilities"].items(), key=lambda kv: -kv[1]) if k != "noability"),
                    items=OrderedDict((k, round(v, 4)) for k, v in sorted(per_items[sid].items(), key=lambda kv: -kv[1]) if v >= 0.005),
                    spreads=spreads,
                    teammates=OrderedDict((to_id(k), round(w / count, 4)) for k, w in sorted(d["Teammates"].items(), key=lambda kv: -kv[1])[:15]),
                )
        return rec

    for sid in pool_species:
        dump(out_dir / "pokemon" / f"{sid}.json", species_record(sid, full=True))
    if args.with_reference:
        dump(out_dir / "reference" / "species_all.json",
             OrderedDict((sid, species_record(sid, full=False)) for sid in sorted(species, key=lambda s: (species[s]["num"], s))))
        dump(out_dir / "reference" / "learnsets.json", learnsets_gen)

    # ---- moves ----------------------------------------------------------------------------
    def move_record(mid: str) -> OrderedDict:
        data, handlers = poke_env_handlers(moves[mid])
        rec: OrderedDict = OrderedDict()
        rec["id"] = mid
        rec["name"] = data["name"]
        rec["num"] = data["num"]
        rec["gen"] = move_gen(data["num"])
        rec["type"] = data["type"]
        rec["typeByChart"] = type_by_chart(mid, data["num"])
        modern = data.get("category", "Status")
        rec["category"] = "Status" if modern == "Status" else ("Physical" if data["type"] in PHYSICAL_TYPES else "Special")
        rec["categoryModern"] = modern
        rec["basePower"] = data.get("basePower", 0)
        rec["accuracy"] = data.get("accuracy", True)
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
        rec.update(gen_text(text_moves.get(mid), gen))
        rec["bannedInOU"] = mid in banned_ids
        rec["inPool"] = mid in pool_moves
        if move_weights.get(mid):
            rec["usage"] = OrderedDict(shareOfMoveSlots=round(move_weights[mid] / sum(move_weights.values()), 5),
                                       speciesUsing=sorted(sid for sid, mv in per_moves.items() if mv.get(mid, 0) >= 0.01))
        return rec

    for mid in pool_moves:
        dump(out_dir / "move" / f"{mid}.json", move_record(mid))
    if args.with_reference:
        dump(out_dir / "reference" / "moves_all.json",
             OrderedDict((mid, move_record(mid)) for mid in sorted(moves, key=lambda m_: (moves[m_]["num"], m_))))

    # ---- abilities ---------------------------------------------------------------------------
    species_by_ability = defaultdict(list)
    for sid, sp in species.items():
        for ab in sp["abilities"].values():
            species_by_ability[to_id(ab)].append(sid)

    def ability_record(aid: str) -> OrderedDict:
        data, handlers = split_handlers(abilities[aid])
        rec: OrderedDict = OrderedDict(id=aid, name=data["name"], num=data["num"], rating=data.get("rating"), flags=data.get("flags", {}))
        for k in sorted(data):
            if k not in rec and k not in ABILITY_STRIP:
                rec[k] = data[k]
        rec["handlers"] = handlers
        rec.update(gen_text(text_abilities.get(aid), gen))
        rec["bannedInOU"] = aid in banned_ids
        rec["inPool"] = aid in pool_abilities
        rec["species"] = sorted(species_by_ability.get(aid, []))
        return rec

    shutil.rmtree(out_dir / "ability", ignore_errors=True)
    (out_dir / "ability").mkdir(parents=True, exist_ok=True)
    for aid in pool_abilities:
        dump(out_dir / "ability" / f"{aid}.json", ability_record(aid))
    if args.with_reference and abilities:
        dump(out_dir / "reference" / "abilities_all.json", OrderedDict((aid, ability_record(aid)) for aid in sorted(abilities, key=lambda a: abilities[a]["num"])))

    # ---- items ----------------------------------------------------------------------------------
    def item_record(iid: str) -> OrderedDict:
        data, handlers = split_handlers(items[iid])
        rec: OrderedDict = OrderedDict(id=iid, name=data["name"], num=data.get("num"), gen=data.get("gen"),
                                       isBerry=bool(data.get("isBerry", False)), isChoice=bool(data.get("isChoice", False)))
        for k in sorted(data):
            if k not in rec and k not in ITEM_STRIP and k != "naturalGift":
                rec[k] = data[k]
        rec["handlers"] = handlers
        rec.update(gen_text(text_items.get(iid), gen))
        rec["bannedInOU"] = iid in banned_ids
        rec["inPool"] = iid in pool_items
        if item_weights.get(iid):
            rec["usage"] = OrderedDict(shareOfItemSlots=round(item_weights[iid] / sum(item_weights.values()), 5),
                                       speciesUsing=sorted(sid for sid, it in per_items.items() if it.get(iid, 0) >= 0.01))
        return rec

    shutil.rmtree(out_dir / "item", ignore_errors=True)
    (out_dir / "item").mkdir(parents=True, exist_ok=True)
    for iid in pool_items:
        dump(out_dir / "item" / f"{iid}.json", item_record(iid))
    if args.with_reference and items:
        dump(out_dir / "reference" / "items_all.json", OrderedDict((iid, item_record(iid)) for iid in sorted(items, key=lambda i: (items[i].get("num", 0), i))))

    # ---- tables ------------------------------------------------------------------------------------
    (out_dir / "typechart.json").unlink(missing_ok=True)   # charts are shared: data/typecharts/<chart>.json
    dump(out_dir / "format.json", fmt)
    dump(out_dir / "pools.json", OrderedDict(
        generation=gen,
        source=OrderedDict(metagame=fmt_id, month=args.month, cutoff=cutoff, battles=usage["info"]["number of battles"]),
        parameters=OrderedDict(speciesCoverage=args.species_coverage, moveCoverage=args.move_coverage, perSpeciesMoveMin=args.per_species_min,
                               itemCoverage=args.item_coverage, perSpeciesItemMin=args.per_species_item_min, unsupportedMovesExcluded=unsupported),
        coverage=OrderedDict(species=round(species_cov, 5), moves=round(move_cov, 5), items=round(item_cov, 5)),
        counts=OrderedDict(species=len(pool_species), moves=len(pool_moves), abilities=len(pool_abilities), items=len(pool_items)),
        species=pool_species, speciesUsage=OrderedDict((s, round(species_weights[s], 5)) for s in pool_species),
        moves=pool_moves, abilities=pool_abilities, items=pool_items, typeNames=type_names,
    ))
    custom = sorted(m_ for m_ in pool_moves if move_record(m_)["handlers"] or "condition" in move_record(m_))
    print(f"  pool moves with Showdown code handlers: {len(custom)} / {len(pool_moves)}: {custom}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--month", default="2026-08")
    ap.add_argument("--cutoff", type=int, default=1760)
    ap.add_argument("--species-coverage", type=float, default=0.995)
    ap.add_argument("--move-coverage", type=float, default=0.995)
    ap.add_argument("--per-species-min", type=float, default=0.10)
    ap.add_argument("--item-coverage", type=float, default=0.999)
    ap.add_argument("--per-species-item-min", type=float, default=0.02)
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--with-reference", action="store_true")
    args = ap.parse_args()

    learnsets = load_json("poke_env/learnset.json")
    text_moves = load_ts("showdown/data/text/moves.ts")
    text_items = load_ts("showdown/data/text/items.ts")
    text_abilities = load_ts("showdown/data/text/abilities.ts")
    formats_src = (RAW / "showdown/config/formats.ts").read_text(encoding="utf-8")
    items_all = apply_mod_chain(load_ts("showdown/data/items.ts"), [])
    abilities_all = apply_mod_chain(load_ts("showdown/data/abilities.ts"), [load_ts(f"showdown/data/mods/gen{g}/abilities.ts") for g in range(8, 2, -1)])
    # per-chart "era" dexes for historical typings, and the selectable charts themselves
    era_dex = {chart: (load_json(f"poke_env/{src}pokedex.json"), load_json(f"poke_env/{src}moves.json")) for chart, (src, _, _, _) in CHARTS.items()}
    for chart, (src, names, _, _) in CHARTS.items():
        raw = load_json(f"poke_env/{src}typechart.json")
        dump(DATA / "typecharts" / f"{chart}.json", OrderedDict(
            id=chart, typeNames=names,
            legend={"damageTaken": {"0": "neutral (x1)", "1": "weak (x2)", "2": "resist (x0.5)", "3": "immune (x0)"},
                    "statusKeys": "brn/par/psn/tox/frz/sandstorm/hail etc. = immunity to that status/weather"},
            types=OrderedDict((k.capitalize(), {**v, "damageTaken": {a: c for a, c in v["damageTaken"].items() if a in names or not a[0].isupper()}})
                              for k, v in sorted(raw.items()) if k.capitalize() in names),
        ))
    shared = (learnsets, text_moves, text_items, text_abilities, formats_src, items_all, abilities_all, era_dex)
    dump(DATA / "natures.json", load_json("poke_env/natures.json"))
    for gen in args.gen:
        build_generation(gen, args, shared)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
