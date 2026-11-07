"""What one player knows about the opponent, read from Showdown's protocol (the differential harness's --observe).

``SideView`` follows the log lines that player receives (``|split|`` blocks resolved to that side's copy) and keeps,
for every opposing Pokemon seen so far: HP as shown (x/100), status, stat stages while active, the moves it has used,
and its item / ability once the log has named them. ``view()`` returns it in the shape of the engine's
``observe()['opp']['team']`` entries, so the harness can compare the two at every decision.
"""

from __future__ import annotations

STAT_KEYS = ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")


def to_id(text: str) -> str:
    return "".join(c for c in str(text).lower() if c.isalnum())


def side_lines(log: list[str], side: str) -> list[str]:
    """Resolve ``|split|pN`` blocks: the next line is pN's private copy, the one after the public copy."""
    out, i = [], 0
    while i < len(log):
        line = log[i]
        if line.startswith("|split|"):
            owner = line.split("|")[2]
            out.append(log[i + 1] if owner == side else log[i + 2])
            i += 3
            continue
        out.append(line)
        i += 1
    return out


class SideView:
    def __init__(self, side: str):
        self.side = side                       # "p1" / "p2": whose view this is
        self.foe = "p2" if side == "p1" else "p1"
        self.mons: dict[str, dict] = {}        # foe Pokemon by nickname
        self.active: str | None = None
        self.last_move_bp = False              # the foe's last action was Baton Pass (the client copies boosts)
        self.own: dict[str, dict] = {}         # the viewer's own active Pokemon's stages

    def _own_boosts(self, cmd: str, args: list[str]) -> None:
        """The viewer's own active Pokemon's stages (needed when a foe Psych Ups them)."""
        _, name = self._ident(args[0])
        b = self.own.setdefault(name, {})
        if cmd in ("switch", "drag", "replace"):
            self.own = {name: {}}
        elif cmd in ("-boost", "-unboost"):
            b[args[1]] = max(-6, min(6, b.get(args[1], 0) + int(args[2]) * (1 if cmd == "-boost" else -1)))
        elif cmd == "-setboost":
            b[args[1]] = int(args[2])
        elif cmd == "-clearboost":
            b.clear()

    def _mon(self, name: str) -> dict:
        return self.mons.setdefault(name, {"species": "", "hpPct": 100.0, "status": "", "boosts": {}, "moves": set(),
                                           "item": None, "lostItem": None, "ability": None, "fainted": False})

    @staticmethod
    def _ident(arg: str) -> tuple[str, str]:
        pos, _, name = arg.partition(": ")
        return pos[:2], name

    def _condition(self, m: dict, cond: str) -> None:
        cond = cond.strip()
        if cond.startswith("0 fnt") or cond == "0":
            m.update(hpPct=0.0, status="", fainted=True)
            return
        hp, _, status = cond.partition(" ")
        num, _, den = hp.partition("/")
        if den:
            m["hpPct"] = float(num) if den == "100" else float(-(-100 * int(num) // int(den)))
        m["status"] = status if status != "fnt" else ""

    # messages whose "[from] ability: X" belongs to the [of] Pokemon (Rough Skin, Synchronize / Static / Effect Spore,
    # Sand Stream, Intimidate); on the others (-heal: Volt / Water Absorb, -immune, -curestatus: Natural Cure) it is
    # the subject's, as in Showdown's client
    OF_OWNS_ABILITY = {"-damage", "-status", "-weather", "-unboost", "-boost"}

    def _tags(self, parts: list[str], m: dict | None, cmd: str = "") -> None:
        """``[from] item: X`` names the subject's item; ``[from] ability: X`` the subject's ability, or the ``[of]``
        Pokemon's for the messages in OF_OWNS_ABILITY."""
        src = next((p[len("[from]"):].strip() for p in parts if p.startswith("[from]")), "")
        of = next((p[len("[of]"):].strip() for p in parts if p.startswith("[of]")), "")
        if src.startswith("ability:") and of and cmd in self.OF_OWNS_ABILITY:
            who, name = self._ident(of)
            m = self._mon(name) if who == self.foe else None
        if m is None:
            return
        if src.startswith("item:"):
            if m.get("lostItem") == src[len("item:"):].strip():
                return              # the berry it just ate (-enditem comes first): still gone
            m["item"] = src[len("item:"):].strip()
        elif src.startswith("ability:"):
            m["ability"] = src[len("ability:"):].strip()

    def feed(self, lines: list[str]) -> None:
        for line in lines:
            parts = line.split("|")
            if len(parts) < 2:
                continue
            cmd, args = parts[1], parts[2:]
            if cmd == "-clearallboost":                 # Haze: no arguments
                for mm in self.mons.values():
                    mm["boosts"] = {}
                self.own = {k: {} for k in self.own}
                continue
            if not args:
                continue
            who, name = self._ident(args[0]) if ": " in args[0] else ("", "")
            mine = who == self.foe
            m = self._mon(name) if mine else None
            if who == self.side:
                self._own_boosts(cmd, args)
            if cmd == "-copyboost" and mine and len(args) > 1:
                # Psych Up: the user takes the target's stages (the viewer's own Pokemon's or another foe's)
                twho, tname = self._ident(args[1])
                src = self.own.get(tname, {}) if twho == self.side else self._mon(tname)["boosts"]
                m["boosts"] = dict(src)
                continue
            if cmd in ("switch", "drag", "replace") and mine:
                if self.active and self.active in self.mons and not self.last_move_bp:
                    self.mons[self.active]["boosts"] = {}
                carried = self.mons[self.active]["boosts"] if self.active in self.mons and self.last_move_bp else {}
                if self.active in self.mons:
                    out = self.mons[self.active]
                    out["boosts"] = {}
                    if out.get("baseAbility"):
                        out["ability"] = out["baseAbility"]     # a traced ability ends when the tracer leaves
                m["species"] = args[1].split(",")[0]
                m["boosts"] = dict(carried)
                self._condition(m, args[2] if len(args) > 2 else "100/100")
                self.active, self.last_move_bp = name, False
            elif cmd == "move" and mine:
                move = args[1]
                if move == "Struggle":
                    pass                       # not one of its moves
                elif not any(a.startswith("[from]") and "lockedmove" not in a for a in args[2:]):
                    m["moves"].add(move)
                elif any(a.startswith("[from]") and ("Sleep Talk" in a or "Pursuit" in a) for a in args[2:]):
                    m["moves"].add(move)       # a called / intercepting move is one of its own moves
                self.last_move_bp = move == "Baton Pass"
            elif cmd in ("cant", "-activate", "-start", "-end") and mine and len(args) > 1 and args[1].startswith("ability: "):
                m["ability"] = args[1][len("ability: "):]     # "cant|X|ability: Truant", "-activate|X|ability: ..."
            elif cmd in ("cant", "-activate", "-start", "-end") and mine and len(args) > 1 and args[1].startswith("item: "):
                m["item"] = args[1][len("item: "):]           # "-activate|X|item: Focus Band"
            elif cmd in ("-damage", "-heal", "-sethp") and mine:
                self._condition(m, args[1])
                self._tags(args[2:], m, cmd)
            elif cmd == "-status" and mine:
                m["status"] = args[1]
                self._tags(args[2:], m, cmd)
            elif cmd == "-curestatus" and mine:
                m["status"] = ""
                # gen 3-4 print Natural Cure's cure with [silent], but the line names the ability and the cure is
                # visible at every switch (Showdown's comment: "always known to both players")
                self._tags(args[2:], m, cmd)
            elif cmd == "-cureteam" and mine:
                for mm in self.mons.values():          # Heal Bell / Aromatherapy: the whole team
                    mm["status"] = ""
            elif cmd == "faint" and mine:
                m.update(hpPct=0.0, status="", fainted=True)
            elif cmd in ("-boost", "-unboost") and mine:
                n = int(args[2]) * (1 if cmd == "-boost" else -1)
                m["boosts"][args[1]] = max(-6, min(6, m["boosts"].get(args[1], 0) + n))
            elif cmd == "-setboost" and mine:
                m["boosts"][args[1]] = int(args[2])
            elif cmd in ("-clearboost", "-clearallboost") and (mine or cmd == "-clearallboost"):
                for mm in self.mons.values():
                    if cmd == "-clearallboost" or mm is m:
                        if cmd == "-clearallboost":
                            self.own = {k: {} for k in self.own}
                        mm["boosts"] = {}
            elif cmd == "-item" and not mine and any(a.strip().startswith("[from] move: Thief") for a in args):
                # gen 2-3 Thief: "-item|THIEF|X|[from] move: Thief|[of] VICTIM" (gen 2 sends no -enditem for the victim)
                of = next((a[len("[of]"):].strip() for a in args if a.startswith("[of]")), "")
                if of and self._ident(of)[0] == self.foe:
                    victim = self._mon(self._ident(of)[1])
                    victim["lostItem"], victim["item"] = args[1], ""
            elif cmd == "-item" and mine:
                m["item"] = args[1]
                self._tags(args[2:], m, cmd)
            elif cmd == "-enditem" and mine:
                m["lostItem"], m["item"] = args[1], ""
            elif cmd == "-ability":
                if any(a.strip() == "[from] ability: Trace" for a in args[2:]):
                    # Trace: the tracer now has the target's ability, which this line reveals for both
                    of = next((a[len("[of]"):].strip() for a in args if a.startswith("[of]")), "")
                    if mine:
                        m["ability"], m["baseAbility"] = args[1], "Trace"
                    if of and self._ident(of)[0] == self.foe:
                        self._mon(self._ident(of)[1])["ability"] = args[1]
                elif mine:
                    m["ability"] = args[1]
            elif cmd != "move":
                self._tags(args[1:], m, cmd)

    def view(self) -> dict[str, dict]:
        out = {}
        for name, m in self.mons.items():
            if not m["species"]:
                continue
            out[to_id(m["species"])] = {
                "hpPct": m["hpPct"], "status": m["status"] or None, "fainted": m["fainted"],
                "boosts": {k: v for k, v in m["boosts"].items() if v}
                if name == self.active and not m["fainted"] else {},
                "moves": sorted(m["moves"]), "item": m["item"], "ability": m["ability"],
            }
        return out


def engine_view(obs: dict) -> dict[str, dict]:
    """The engine's observe()['opp'] in SideView.view()'s shape."""
    out = {}
    for p in obs["opp"]["team"]:
        if not p.get("revealed"):
            continue
        out[p["species"]] = {
            "hpPct": p["hpPct"], "status": p["status"], "fainted": p["fainted"],
            "boosts": dict(p.get("boosts") or {}) if p.get("isActive") else {},
            "moves": sorted(p.get("usedMoves") or []), "item": p.get("itemName") if "item" in p else None,
            "ability": p.get("abilityName") if "ability" in p else None,
        }
    return out


def diff_views(tag: str, eng: dict, sd: dict) -> list[str]:
    out = []
    for sp in sorted(set(eng) | set(sd)):
        if sp not in sd or sp not in eng:
            out.append(f"{tag} {sp} seen by {'engine' if sp in eng else 'showdown'} only")
            continue
        e, s = eng[sp], sd[sp]
        for k in ("hpPct", "status", "fainted", "boosts", "moves", "item", "ability"):
            ev, sv = e[k], s[k]
            if k == "item" and (ev or "") == (sv or ""):
                continue
            if ev != sv:
                out.append(f"{tag} {sp}.{k} {ev} vs {sv}")
    return out
