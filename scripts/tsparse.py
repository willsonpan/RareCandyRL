"""Tolerant parser for Pokemon Showdown TypeScript data files.

Showdown stores its dex data as TypeScript object literals, e.g.

    export const Items: ... = {
        leftovers: {
            name: "Leftovers",
            onResidual(pokemon) { this.heal(pokemon.baseMaxhp / 16); },
            num: 234,
            gen: 2,
        },
    };

We only need the *data* fields. Function-valued properties (method shorthand,
arrow functions, ``undefined`` overrides) are replaced with the ``FUNC``
sentinel so callers can record which event handlers exist without having to
execute JavaScript.  Anything else that is not a plain literal is skipped and
recorded as an ``Expr`` string.

This is intentionally small and permissive rather than a full JS parser; it is
good enough for ``data/*.ts``, ``data/text/*.ts`` and ``data/mods/*/*.ts``.
"""

from __future__ import annotations

import re
from typing import Any


class _Sentinel:
    def __init__(self, name: str):
        self.name = name

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<{self.name}>"


FUNC = _Sentinel("FUNC")        # method shorthand / arrow function
UNDEFINED = _Sentinel("UNDEFINED")  # explicit `undefined` (used by mods to un-inherit)


class Expr(str):
    """Non-literal expression we could not evaluate (kept as source text)."""


_NUMBER_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_IDENT_RE = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")
_WS = " \t\r\n"


class TSParser:
    def __init__(self, src: str):
        self.s = src
        self.n = len(src)

    # ------------------------------------------------------------------ utils
    def _skip_ws(self, i: int) -> int:
        s, n = self.s, self.n
        while i < n:
            c = s[i]
            if c in _WS:
                i += 1
            elif s.startswith("//", i):
                j = s.find("\n", i)
                i = n if j < 0 else j + 1
            elif s.startswith("/*", i):
                j = s.find("*/", i + 2)
                i = n if j < 0 else j + 2
            else:
                break
        return i

    def _skip_string(self, i: int) -> int:
        """i points at an opening quote; return index after closing quote."""
        s, n = self.s, self.n
        q = s[i]
        i += 1
        while i < n:
            c = s[i]
            if c == "\\":
                i += 2
                continue
            if c == q:
                return i + 1
            if q == "`" and s.startswith("${", i):
                # template expression: skip balanced braces
                i = self._skip_balanced(i + 1, "{", "}")
                continue
            i += 1
        return n

    def _skip_balanced(self, i: int, open_c: str, close_c: str) -> int:
        """i points at open_c; return index after the matching close_c."""
        s, n = self.s, self.n
        depth = 0
        while i < n:
            c = s[i]
            if c in "\"'`":
                i = self._skip_string(i)
                continue
            if s.startswith("//", i):
                j = s.find("\n", i)
                i = n if j < 0 else j + 1
                continue
            if s.startswith("/*", i):
                j = s.find("*/", i + 2)
                i = n if j < 0 else j + 2
                continue
            if c == open_c:
                depth += 1
            elif c == close_c:
                depth -= 1
                if depth == 0:
                    return i + 1
            i += 1
        return n

    def _skip_expression(self, i: int) -> int:
        """Skip an arbitrary expression up to a depth-0 ',' or closing bracket."""
        s, n = self.s, self.n
        while i < n:
            c = s[i]
            if c in "\"'`":
                i = self._skip_string(i)
                continue
            if s.startswith("//", i):
                j = s.find("\n", i)
                i = n if j < 0 else j + 1
                continue
            if s.startswith("/*", i):
                j = s.find("*/", i + 2)
                i = n if j < 0 else j + 2
                continue
            if c == "(":
                i = self._skip_balanced(i, "(", ")")
                continue
            if c == "{":
                i = self._skip_balanced(i, "{", "}")
                continue
            if c == "[":
                i = self._skip_balanced(i, "[", "]")
                continue
            if c in ",}]":
                return i
            i += 1
        return n

    # ---------------------------------------------------------------- values
    def parse_string(self, i: int) -> tuple[str, int]:
        j = self._skip_string(i)
        raw = self.s[i + 1:j - 1]
        q = self.s[i]
        if q == "`":
            return raw, j
        # JS escapes -> python
        out = []
        k = 0
        while k < len(raw):
            c = raw[k]
            if c == "\\" and k + 1 < len(raw):
                nxt = raw[k + 1]
                mapping = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", "'": "'", '"': '"', "0": "\0"}
                if nxt == "u" and k + 5 < len(raw):
                    out.append(chr(int(raw[k + 2:k + 6], 16)))
                    k += 6
                    continue
                out.append(mapping.get(nxt, nxt))
                k += 2
                continue
            out.append(c)
            k += 1
        return "".join(out), j

    def parse_value(self, i: int) -> tuple[Any, int]:
        s = self.s
        i = self._skip_ws(i)
        c = s[i]
        if c == "{":
            return self.parse_object(i)
        if c == "[":
            return self.parse_array(i)
        if c in "\"'`":
            return self.parse_string(i)
        if c == "(":
            # arrow function: (args) => body
            j = self._skip_balanced(i, "(", ")")
            j = self._skip_ws(j)
            if s.startswith("=>", j):
                j = self._skip_ws(j + 2)
                if j < self.n and s[j] == "{":
                    j = self._skip_balanced(j, "{", "}")
                else:
                    j = self._skip_expression(j)
                return FUNC, j
            j = self._skip_expression(i)
            return Expr(s[i:j].strip()), j
        m = _NUMBER_RE.match(s, i)
        if m and (c.isdigit() or c in "-+."):
            j = m.end()
            k = self._skip_ws(j)
            if k < self.n and s[k] in ",}]":
                txt = m.group(0)
                return (float(txt) if any(ch in txt for ch in ".eE") else int(txt)), j
            j = self._skip_expression(i)
            return Expr(s[i:j].strip()), j
        m = _IDENT_RE.match(s, i)
        if m:
            word = m.group(0)
            j = m.end()
            k = self._skip_ws(j)
            if k < self.n and s[k] in ",}]":
                if word == "true":
                    return True, j
                if word == "false":
                    return False, j
                if word == "null":
                    return None, j
                if word == "undefined":
                    return UNDEFINED, j
                return Expr(word), j
            # identifier followed by something else: `x => ...`, `this.foo`, calls...
            if s.startswith("=>", k):
                k = self._skip_ws(k + 2)
                if k < self.n and s[k] == "{":
                    k = self._skip_balanced(k, "{", "}")
                else:
                    k = self._skip_expression(k)
                return FUNC, k
            j = self._skip_expression(i)
            return Expr(s[i:j].strip()), j
        j = self._skip_expression(i)
        return Expr(s[i:j].strip()), j

    def parse_array(self, i: int) -> tuple[list, int]:
        s = self.s
        assert s[i] == "["
        i += 1
        out: list = []
        while True:
            i = self._skip_ws(i)
            if s[i] == "]":
                return out, i + 1
            if s[i] == ",":
                i += 1
                continue
            v, i = self.parse_value(i)
            out.append(v)

    def parse_object(self, i: int) -> tuple[dict, int]:
        s = self.s
        assert s[i] == "{", s[i:i + 20]
        i += 1
        out: dict = {}
        while True:
            i = self._skip_ws(i)
            c = s[i]
            if c == "}":
                return out, i + 1
            if c == ",":
                i += 1
                continue
            if s.startswith("...", i):
                i = self._skip_expression(i + 3)
                continue
            # key
            if c in "\"'":
                key, i = self.parse_string(i)
            elif c == "[":
                j = self._skip_balanced(i, "[", "]")
                key = Expr(s[i:j])
                i = j
            else:
                m = _IDENT_RE.match(s, i) or _NUMBER_RE.match(s, i)
                if not m:
                    raise ValueError(f"bad key at {i}: {s[i:i + 40]!r}")
                key = m.group(0)
                i = m.end()
            i = self._skip_ws(i)
            # getters/setters / async keyword before method name
            if key in ("get", "set", "async") and s[i] not in ":(":
                m = _IDENT_RE.match(s, i)
                key = m.group(0)
                i = self._skip_ws(m.end())
            if s[i] == "(":
                # method shorthand, possibly with TS type annotations
                i = self._skip_balanced(i, "(", ")")
                i = self._skip_ws(i)
                if s[i] == ":":  # return type annotation
                    while s[i] != "{":
                        i += 1
                i = self._skip_balanced(i, "{", "}")
                out[key] = FUNC
                continue
            if s[i] == "?":
                i = self._skip_ws(i + 1)
            if s[i] != ":":
                raise ValueError(f"expected ':' at {i}: {s[i:i + 40]!r}")
            v, i = self.parse_value(i + 1)
            out[key] = v


def parse_exported_object(src: str) -> dict:
    """Parse the first ``export const X = {...}`` object literal in *src*."""
    m = re.search(r"export\s+const\s+\w+\s*(?::[^=]+)?=\s*\{", src)
    if not m:
        raise ValueError("no exported object literal found")
    start = m.end() - 1
    obj, _ = TSParser(src).parse_object(start)
    return obj


def split_handlers(entry: dict) -> tuple[dict, list[str]]:
    """Return (data-only copy, sorted list of function-valued keys), recursively.

    Nested objects that contain handlers (e.g. ``condition``) get their own
    ``handlers`` list.  ``UNDEFINED`` values are dropped.
    """
    data: dict = {}
    handlers: list[str] = []
    for k, v in entry.items():
        if v is FUNC:
            handlers.append(k)
        elif v is UNDEFINED:
            continue
        elif isinstance(v, dict):
            sub, sub_h = split_handlers(v)
            if sub_h:
                sub["handlers"] = sub_h
            data[k] = sub
        elif isinstance(v, Expr):
            data[k] = f"<expr: {v}>"
        else:
            data[k] = v
    return data, sorted(handlers)
