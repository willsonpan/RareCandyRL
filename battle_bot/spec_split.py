"""Splitting bot specs such as ``sharp:checkpoints/vq100k.pt``, ``adaptive@model=...:fast`` or ``learned@temp=0:PATH``.

The first colon separates the head from the rest, except the colon of a Windows drive letter (``C:\\...`` anywhere,
``C:/...`` after a spec delimiter), which belongs to a path. This module has no battle_bot imports, so every spec parser
can use it.
"""
from __future__ import annotations

import re

# A drive letter's colon is not the separator: ``C:\x`` anywhere, and ``C:/x`` after a spec delimiter (``:``, ``=``,
# ``,``, ``@`` or whitespace), as in ``learned@temp=0:C:/x.pt``. A bare ``q:/x`` at the very start is a head (``q``)
# followed by a path, e.g. the procedure ``q:/tmp/net.pt``: no spec starts with a drive path.
_DRIVE = re.compile(r"^[A-Za-z]:\\|(?<=[:=,@\s])[A-Za-z]:[\\/]")


def split_spec(spec: str) -> tuple[str, str, str]:
    """``str.partition(":")`` for a bot spec, except that a drive letter's colon is not the separator."""
    drive_colons = {m.start() + 1 for m in _DRIVE.finditer(spec)}
    for i, ch in enumerate(spec):
        if ch == ":" and i not in drive_colons:
            return spec[:i], ":", spec[i + 1:]
    return spec, "", ""
