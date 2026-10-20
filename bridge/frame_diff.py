"""Shape-diff two poke_env frame logs: real Showdown vs the façade.

    python -m bridge.frame_diff frames_challenge.txt frames_challenge_facade.txt

For each client, lists in order every frame up to its first |request|: the
direction (<<< received, >>> sent), the room kind and the message types.
Values (names, HP, timestamps, teams) are ignored, and battle content after
|start is cut, since it depends on the battle itself.
"""
from __future__ import annotations

import difflib
import re
import sys

ENTRY = re.compile(r"^\d{4}-\d\d-\d\d [\d:,]+ - (\S+) - [A-Z_]+ - (.*)$")
ANSI = re.compile(r"\x1b?\[[0-9;]*m")


def read(path):
    clients, cur = {}, None
    for raw in open(path, encoding="utf-8", errors="replace"):
        line = ANSI.sub("", raw.rstrip("\n"))
        m = ENTRY.match(line)
        if m:
            client, msg = m.groups()
            cur = None
            if msg[:3] in ("<<<", ">>>"):
                cur = [msg[:3], msg[4:]]
                clients.setdefault(client, []).append(cur)
        elif cur is not None:
            cur[1] += "\n" + line
    return clients


def shape(direction, text):
    if direction == ">>>":
        room, _, cmd = text.partition("|")
        return f">>> {'battle' if room else 'global'} {cmd.split(' ')[0]}"
    lines = text.split("\n")
    battle = lines[0].startswith(">")
    types = []
    for line in lines[1:] if battle else lines:
        if not line.startswith("|"):
            continue
        t = line.split("|")[1] or "∅"
        if not (types and t == types[-1] == "rule"):
            types.append(t)
        if t == "start":
            break
    return f"<<< {'battle' if battle else 'global'} {' '.join(types)}"


def prefix(frames):
    out = []
    for direction, text in frames:
        out.append(shape(direction, text))
        if direction == "<<<" and "|request|" in text:
            break
    return out


def main(real_path, facade_path):
    real, facade = read(real_path), read(facade_path)
    same = True
    for client in sorted(set(real) | set(facade)):
        a, b = prefix(real.get(client, [])), prefix(facade.get(client, []))
        if a == b:
            print(f"{client}: identical ({len(a)} frames)")
            continue
        same = False
        print(f"{client}: differs  (- real, + façade)")
        for line in difflib.ndiff(a, b):
            print("   ", line)
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))