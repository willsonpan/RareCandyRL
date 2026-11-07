"""Live Showdown smoke test: a few labeled-RNG, strict, observation-checked differential battles per format.

Needs Node and a built Showdown (``SHOWDOWN_DIR``), so it is skipped outside the parity Docker image:

    bash scripts/parity_docker.sh test tests/test_showdown_live.py
"""

import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "showdown_differential"))

pytestmark = [
    pytest.mark.showdown,
    pytest.mark.skipif(not (os.environ.get("SHOWDOWN_DIR") and shutil.which("node")),
                       reason="needs SHOWDOWN_DIR and Node (run it in the parity Docker image)"),
]


@pytest.mark.parametrize("fmt", ["gen3ou", "gen2ou", "gen1ou"])
def test_engine_matches_showdown(fmt):
    import run as R
    from engine import Dex, Rules
    R.FORMAT, R.STRICT, R.RNG_MODE, R.OBSERVE, R.POLICY, R.COVERAGE = fmt, True, "labeled", True, "mix", None
    rules = Rules(preset=R.PRESETS[fmt])
    dex = Dex.load(rules.gen, rules.chart)
    bridge = R.Bridge(Path(os.environ["SHOWDOWN_DIR"]))
    try:
        hpivs = bridge.call(cmd="hpivs", gen=rules.gen)
        bad = []
        for cid in range(2_000_000, 2_000_015):
            r = R.run_case(cid, 20261003, dex, rules, bridge, hpivs, 60, Counter())
            if r["outcome"] not in ("matched_end", "matched_cutoff"):
                bad.append((cid, r.get("diffs") or r.get("error")))
        assert not bad, f"{fmt}: diverged from Showdown: {bad[:3]}"
    finally:
        bridge.close()
