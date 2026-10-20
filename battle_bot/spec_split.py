"""Splitting bot specs such as ``sharp:checkpoints/vq100k.pt``, ``adaptive@model=...:fast`` or ``learned@temp=0:PATH``.

The first colon separates the head from the rest, except the colon of a Windows drive letter (``C:\\...`` or
``C:/...``), which belongs to a path. This module has no battle_bot imports, so every spec parser can use it.
"""
from __future__ import annotations

import re

_SEPARATOR = re.compile(r":(?![\\/])")


def split_spec(spec: str) -> tuple[str, str, str]:
    """``str.partition(":")`` for a bot spec, except that a drive letter's colon is not the separator."""
    m = _SEPARATOR.search(spec)
    if m is None:
        return spec, "", ""
    return spec[:m.start()], ":", spec[m.end():]
