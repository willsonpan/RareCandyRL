"""Metamon client for a façade on any port (Metamon itself always connects to localhost:8000).

    python scripts/metamon_client.py --port 8101 -- --agent Kakuna --eval_type challenge --role challenger ...

Everything after "--" goes to metamon.rl.evaluate unchanged. Before it starts, metamon.env.wrappers'
LocalhostServerConfiguration is rebound to a configuration for --port, and the missing PokeAgentPlayer name some agents
need (Minikazam, Abra, ...) is filled in, as in scripts/probe_kakuna_probs.py.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import re
import runpy
import sys


def server_config(port: int):
    """poke-env's localhost configuration with the port changed (both the old server_url and the new websocket_url
    field layouts are handled)."""
    from poke_env.ps_client.server_configuration import LocalhostServerConfiguration, ServerConfiguration
    base = LocalhostServerConfiguration
    fields = getattr(base, "_fields", ())
    if "websocket_url" in fields:
        return base._replace(websocket_url=f"ws://localhost:{port}/showdown/websocket")
    if "server_url" in fields:
        return base._replace(server_url=f"localhost:{port}")
    url = getattr(base, "websocket_url", None)
    if url is not None:
        return ServerConfiguration(f"ws://localhost:{port}/showdown/websocket", getattr(base, "authentication_url", None))
    return ServerConfiguration(f"localhost:{port}", getattr(base, "authentication_url", None))


def _patch_missing_player() -> None:
    import metamon.env.wrappers as wrappers
    if hasattr(wrappers, "PokeAgentPlayer"):
        return
    pattern = re.compile(r"^\s*class\s+PokeAgentPlayer\b|^\s*PokeAgentPlayer\s*=", re.M)
    for pkg in ("metamon", "poke_env"):
        spec = importlib.util.find_spec(pkg)
        if spec is None or not spec.submodule_search_locations:
            continue
        root = list(spec.submodule_search_locations)[0]
        for dirpath, _, files in os.walk(root):
            for fn in files:
                if not fn.endswith(".py"):
                    continue
                path = os.path.join(dirpath, fn)
                try:
                    with open(path, encoding="utf-8") as f:
                        if not pattern.search(f.read()):
                            continue
                except OSError:
                    continue
                name = os.path.relpath(path, os.path.dirname(root))[:-3].replace(os.sep, ".")
                if name.endswith(".__init__"):
                    name = name[: -len(".__init__")]
                try:
                    wrappers.PokeAgentPlayer = getattr(importlib.import_module(name), "PokeAgentPlayer")
                    return
                except Exception:
                    continue


def main() -> None:
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit("usage: metamon_client.py --port PORT -- <metamon.rl.evaluate arguments>")
    cut = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    a = ap.parse_args(argv[:cut])
    import metamon.env.wrappers as wrappers
    wrappers.LocalhostServerConfiguration = server_config(a.port)
    _patch_missing_player()
    seed = os.environ.get("RC_TORCH_SEED")
    if seed:                                   # kakuna_shards.py sets RC_TORCH_SEED: Kakuna samples its actions
        import random
        import numpy
        import torch
        random.seed(int(seed))
        numpy.random.seed(int(seed))
        torch.manual_seed(int(seed))
    print(f"metamon_client: façade port {a.port}", flush=True)
    sys.argv = ["metamon.rl.evaluate"] + argv[cut + 1:]
    runpy.run_module("metamon.rl.evaluate", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()