"""Record the raw websocket frames real Showdown sends poke_env clients, as ground truth for the façade (Step 2).

    python bridge/capture_frames.py challenge > ~/frames_challenge.txt 2>&1
    python bridge/capture_frames.py ladder    > ~/frames_ladder.txt 2>&1

Needs the local Showdown server (port 8000) and the metamon environment. Plays one random-vs-random gen3ou battle
with every frame logged ("<<<" received, ">>>" sent)."""

import asyncio
import logging
import sys

from poke_env.player import RandomPlayer

try:
    from poke_env import AccountConfiguration, LocalhostServerConfiguration
except ImportError:                                      # older poke_env layouts
    from poke_env.player import AccountConfiguration
    from poke_env.ps_client.server_configuration import LocalhostServerConfiguration

from metamon.env import get_metamon_teams


async def main(mode: str) -> None:
    teams = get_metamon_teams("gen3ou", "competitive")
    kw = dict(battle_format="gen3ou", team=teams, log_level=logging.INFO,
              server_configuration=LocalhostServerConfiguration, max_concurrent_battles=1)
    a = RandomPlayer(account_configuration=AccountConfiguration(f"cap{mode[:3]}a", None), **kw)
    b = RandomPlayer(account_configuration=AccountConfiguration(f"cap{mode[:3]}b", None), **kw)
    if mode == "challenge":
        await a.battle_against(b, n_battles=1)
    else:
        await asyncio.gather(a.ladder(1), b.ladder(1))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "challenge"))