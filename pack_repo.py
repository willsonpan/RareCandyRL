"""Pack a repo's source files into one text file, and rebuild them from it.

    python pack_repo.py pack --out repo_src.txt                 # tracked .py + .md files, nothing skipped
    python pack_repo.py pack --out repo_src.txt --exclude web   # skip the web/ folder
    python pack_repo.py pack --out repo_src.txt --ext .py .md .toml .ps1 --exclude data
    python pack_repo.py pack --out repo_src.txt --ext .py .md .json .log --exclude data --all
                                                                # every matching file on disk, git-ignored ones too
    python pack_repo.py pack --out repo_src.txt --max-kb 500    # raise the size limit (0 = no limit)
    python pack_repo.py pack --out repo_src.txt --tree packed   # tree of the packed files only
    python pack_repo.py pack --out repo_src.txt --tree-depth 2  # tree two levels deep
    python pack_repo.py verify repo_src.txt                     # check the pack matches the files on disk
    python pack_repo.py unpack repo_src.txt --into restored     # rebuild the files under ./restored

Without --all, files come from `git ls-files` (tracked files only). With --all, the folder is walked instead, so
ignored files (runs/*.json, logs) are included; hidden folders (.git, .pytest_cache, ...) and __pycache__ are skipped.
Files bigger than --max-kb (default 150 KB, measured on disk) are skipped. JSON files longer than --max-json-lines
(default 3000) are skipped too: those are per-position QBench results, whose summaries can be rebuilt with
`qbench --from-json`. Text is read as UTF-8, or UTF-16 when the file starts with a UTF-16 mark (Windows PowerShell's
Tee-Object / Out-File writes logs that way; such files take about twice as much space on disk as their text).

The pack starts with a tree of the repository (between "##### TREE" and "##### END TREE"):
    --tree full     every file of the same source (git-tracked, or on disk with --all), any extension; excluded
                    folders appear as one collapsed line (default)
    --tree packed   only the files whose contents are in the pack
    --tree none     no tree
Files marked * have their contents in the pack; "(skipped: ...)" marks files that matched --ext but were too big or
too long. --tree-depth N stops descending after N levels (0 = all); --tree-max-files N lists at most N files per
folder (0 = all) and summarises the rest. unpack and verify ignore the tree.
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

HEADER = re.compile(r"^##### FILE (.+) \| (\d+) lines \| (eol|noeol)$")
END = "##### END FILE"
TREE_START, TREE_END = "##### TREE", "##### END TREE"


def read_source(path: Path) -> str:
    """File text, decoding UTF-16 (Windows PowerShell's Tee-Object / Out-File) and UTF-8 with or without BOM."""
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw[3:].decode("utf-8", errors="replace")
    return raw.decode("utf-8", errors="replace")


def candidate_files(root: Path, all_files: bool = False) -> list[str]:
    """Every file of the source (git-tracked, or every file on disk with ``all_files``), any extension."""
    files = None
    if not all_files:
        try:   # git's list: skips ignored files, caches, checkpoints and data that is not committed
            out = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, text=True,
                                 check=True).stdout
            files = [f for f in out.split("\0") if f]    # -z: paths with non-ASCII characters are not quoted
        except (OSError, subprocess.CalledProcessError):
            print("git not available: packing every matching file under the folder", file=sys.stderr)
    if files is None:   # every file on disk, ignored ones included; hidden folders and caches skipped
        files = [p.relative_to(root).as_posix() for p in root.rglob("*")
                 if p.is_file() and not any(part.startswith(".") or part == "__pycache__"
                                            for part in p.relative_to(root).parts[:-1])]
    return sorted(f for f in files if (root / f).is_file())


def _prefixes(exclude: list[str]) -> tuple[str, ...]:
    return tuple(e.strip("/") + "/" for e in exclude if e.strip("/"))


def _excluded(rel: str, prefixes: tuple[str, ...]) -> bool:
    return bool(prefixes) and rel.startswith(prefixes)


def list_files(root: Path, exts: set[str], exclude: list[str], all_files: bool = False) -> list[str]:
    prefixes = _prefixes(exclude)
    return [f for f in candidate_files(root, all_files)
            if Path(f).suffix.lower() in exts and not _excluded(f, prefixes)]


def split(text: str) -> tuple[list[str], bool]:
    text = text.replace("\r\n", "\n")
    eol = text.endswith("\n")
    lines = text.split("\n")
    if eol:
        lines.pop()
    return lines, eol


# ------------------------------------------------------------------ the tree
def _node() -> dict:
    return {"dirs": {}, "files": {}, "note": "", "collapsed": False, "n": 0}


def build_tree(files: list[str], notes: dict[str, str], excluded: dict[str, int]) -> dict:
    """Nested folders of ``files``; ``notes`` per file ("*" = packed); ``excluded`` {prefix: file count} becomes
    one collapsed folder each."""
    root = _node()
    for rel in files:
        parts = rel.split("/")
        node = root
        for d in parts[:-1]:
            node = node["dirs"].setdefault(d, _node())
        node["files"][parts[-1]] = notes.get(rel, "")
    for prefix, n in excluded.items():
        node = root
        for d in prefix.strip("/").split("/"):
            node = node["dirs"].setdefault(d, _node())
        node.update(note="excluded", collapsed=True, n=n, dirs={}, files={})
    return root


def _count(node: dict) -> int:
    if node["collapsed"]:
        return node["n"]
    return len(node["files"]) + sum(_count(c) for c in node["dirs"].values())


def render_tree(root: dict, name: str, depth_limit: int = 0, max_files: int = 40) -> list[str]:
    out = [f"{name}/  ({_count(root)} files)"]

    def walk(node: dict, prefix: str, depth: int) -> None:
        files = sorted(node["files"].items())
        more = 0
        if max_files and len(files) > max_files:
            more, files = len(files) - max_files, files[:max_files]
        items = [("d", n, c) for n, c in sorted(node["dirs"].items())] + [("f", n, note) for n, note in files]
        if more:
            items.append(("m", f"… {more} more files", None))
        for i, (kind, label, val) in enumerate(items):
            last = i == len(items) - 1
            conn = "└── " if last else "├── "
            if kind == "d":
                extra = f", {val['note']}" if val["note"] else ""
                out.append(f"{prefix}{conn}{label}/  ({_count(val)} files{extra})")
                if not val["collapsed"] and (depth_limit == 0 or depth + 1 < depth_limit):
                    walk(val, prefix + ("    " if last else "│   "), depth + 1)
            elif kind == "f":
                out.append(f"{prefix}{conn}{label}" + (" *" if val == "*" else f"  {val}" if val else ""))
            else:
                out.append(f"{prefix}{conn}{label}")

    walk(root, "", 0)
    return out


# ------------------------------------------------------------------ pack / unpack / verify
def pack(root: Path, out: Path, exts: set[str], exclude: list[str], all_files: bool = False,
         max_kb: float = 150, max_json_lines: int = 3000, tree: str = "full", tree_depth: int = 0,
         tree_max_files: int = 40) -> None:
    everything = candidate_files(root, all_files)
    prefixes = _prefixes(exclude)
    try:
        out_rel = out.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        out_rel = None
    everything = [f for f in everything if f != out_rel]          # never pack (or list) the pack itself
    files = [f for f in everything if Path(f).suffix.lower() in exts and not _excluded(f, prefixes)]

    packed, too_big, too_long = [], [], []
    for rel in files:
        size_kb = (root / rel).stat().st_size / 1024
        if max_kb and size_kb > max_kb:                  # checked before reading, so huge files are never loaded
            too_big.append((rel, size_kb))
            continue
        lines, eol = split(read_source(root / rel))
        if Path(rel).suffix.lower() == ".json" and max_json_lines and len(lines) > max_json_lines:
            too_long.append((rel, len(lines)))
            continue
        packed.append((rel, lines, eol))

    tree_lines: list[str] = []
    if tree != "none":
        notes = {rel: "*" for rel, _, _ in packed}
        notes.update({rel: f"(skipped: {kb:.0f} KB)" for rel, kb in too_big})
        notes.update({rel: f"(skipped: {n} lines)" for rel, n in too_long})
        if tree == "full":
            shown = [f for f in everything if not _excluded(f, prefixes)]
            excluded = {p: n for p in prefixes if (n := sum(1 for f in everything if f.startswith(p)))}
        else:
            shown, excluded = [rel for rel, _, _ in packed], {}
        tree_lines = render_tree(build_tree(shown, notes, excluded), root.resolve().name, tree_depth, tree_max_files)

    with open(out, "w", encoding="utf-8", newline="\n") as w:
        if tree_lines:
            source = "every file on disk" if all_files else "git-tracked files"
            w.write(f"{TREE_START} | {source} | * = contents included below\n")
            for line in tree_lines:
                w.write(line + "\n")
            w.write(TREE_END + "\n\n")
        for rel, lines, eol in packed:
            w.write(f"##### FILE {rel} | {len(lines)} lines | {'eol' if eol else 'noeol'}\n")
            for line in lines:
                w.write(line + "\n")
            w.write(END + "\n")

    by_ext: dict[str, int] = {}
    for rel, _, _ in packed:
        by_ext[Path(rel).suffix.lower()] = by_ext.get(Path(rel).suffix.lower(), 0) + 1
    counts = ", ".join(f"{n} {e}" for e, n in sorted(by_ext.items()))
    skipped = f"; skipped {', '.join(e.strip('/') + '/' for e in exclude)}" if exclude else ""
    source = "every file on disk" if all_files else "git-tracked files"
    tree_note = f"; tree: {len(tree_lines) - 1} entries ({tree})" if tree_lines else ""
    print(f"packed {len(packed)} {source} ({counts}) into {out} ({out.stat().st_size / 1024:.0f} KB)"
          f"{skipped}{tree_note}")
    for rel, kb in too_big:
        print(f"  skipped {rel}: {kb:.0f} KB (over {max_kb:g} KB)")
    for rel, n in too_long:
        print(f"  skipped {rel}: {n} lines (over {max_json_lines})")


def read_pack(path: Path):
    """(path, text) of every file in the pack; everything outside FILE blocks (the tree) is ignored."""
    lines = path.read_text(encoding="utf-8").replace("\r\n", "\n").split("\n")
    i = 0
    while i < len(lines):
        m = HEADER.match(lines[i])
        if not m:
            i += 1
            continue
        rel, n, eol = m.group(1), int(m.group(2)), m.group(3) == "eol"
        body = lines[i + 1:i + 1 + n]
        if len(body) != n or i + 1 + n >= len(lines) or lines[i + 1 + n] != END:
            raise SystemExit(f"{rel}: the pack is cut off or damaged here")
        yield rel, "\n".join(body) + ("\n" if eol else "")
        i += n + 2


def safe_target(base: Path, rel: str) -> Path:
    target = (base / rel).resolve()
    if base.resolve() not in target.parents:
        raise SystemExit(f"refusing to write outside {base}: {rel}")
    return target


def unpack(pack_file: Path, into: Path) -> None:
    n = 0
    for rel, text in read_pack(pack_file):
        target = safe_target(into, rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
        n += 1
    print(f"restored {n} files under {into.resolve()}")


def verify(pack_file: Path, root: Path) -> None:
    bad = n = 0
    for rel, text in read_pack(pack_file):
        n += 1
        disk = root / rel
        if not disk.exists() or split(read_source(disk)) != split(text):
            bad += 1
            print(f"DIFFERS: {rel}")
    print(f"{n} files checked, {bad} differ")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pack")
    a.add_argument("--out", default="repo_src.txt")
    a.add_argument("--root", default=".")
    a.add_argument("--ext", nargs="+", default=[".py", ".md"])
    a.add_argument("--exclude", nargs="*", default=[],
                   help="top-level folders (or path prefixes) to skip, e.g. --exclude web data (default: none)")
    a.add_argument("--all", action="store_true",
                   help="walk the folder instead of git's list: includes ignored files such as runs/*.json and logs")
    a.add_argument("--max-kb", type=float, default=150,
                   help="skip files bigger than this many KB on disk (0 = no limit)")
    a.add_argument("--max-json-lines", type=int, default=3000,
                   help="skip .json files longer than this many lines (0 = keep all)")
    a.add_argument("--tree", choices=("full", "packed", "none"), default="full",
                   help="repository tree at the top: every file of the source (full), the packed files only, or none")
    a.add_argument("--tree-depth", type=int, default=0, help="tree levels to show (0 = all)")
    a.add_argument("--tree-max-files", type=int, default=40,
                   help="files listed per folder before summarising the rest (0 = all)")
    b = sub.add_parser("unpack")
    b.add_argument("pack_file")
    b.add_argument("--into", default="restored")
    c = sub.add_parser("verify")
    c.add_argument("pack_file")
    c.add_argument("--root", default=".")
    args = p.parse_args()
    if args.cmd == "pack":
        exts = {e.lower() if e.startswith(".") else "." + e.lower() for e in args.ext}
        pack(Path(args.root), Path(args.out), exts, args.exclude, args.all, args.max_kb, args.max_json_lines,
             args.tree, args.tree_depth, args.tree_max_files)
    elif args.cmd == "unpack":
        unpack(Path(args.pack_file), Path(args.into))
    else:
        verify(Path(args.pack_file), Path(args.root))


if __name__ == "__main__":
    main()