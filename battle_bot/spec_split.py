"""Splitting bot specs such as ``sharp:checkpoints/vq100k.pt``, ``adaptive@model=...:fast`` or ``learned@temp=0:PATH``.

The first colon separates the head from the rest, except the colon of a Windows drive letter (``C:\\...`` or
``C:/...``), which belongs to a path. This module has no battle_bot imports, so every spec parser can use it.
"""
from __future__ import annotations

import re

# A drive letter is one ASCII letter at the start of the spec or right after a spec delimiter (``:``, ``=``, ``,``,
# ``@`` or whitespace), followed by ``:`` and a path separator. So ``learned:/x.pt`` keeps its separator, while
# ``learned@temp=0:C:\\x.pt`` and ``C:/x.pt`` keep their drive colon.
_DRIVE = re.compile(r"(?<=[:=,@\s])[A-Za-z]:[\\/]")   # not at the start: "q:/path" is procedure q, not drive q:


def split_spec(spec: str) -> tuple[str, str, str]:
    """``str.partition(":")`` for a bot spec, except that a drive letter's colon is not the separator."""
    drive_colons = {m.start() + 1 for m in _DRIVE.finditer(spec)}
    for i, ch in enumerate(spec):
        if ch == ":" and i not in drive_colons:
            return spec[:i], ":", spec[i + 1:]
    return spec, "", ""
