"""Container cleanup must never remove another live run's containers."""

import asyncio
import os
import subprocess
import sys

from gamemaster.players import docker


def test_cleanup_removes_own_and_orphaned_but_not_other_live_runs(monkeypatch):
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        me = docker._owner()
        live = f"{other.pid}-{docker._start_time(other.pid)}"
        dead = f"{other.pid}-999999999"          # same pid, different start time: a recycled pid
        listing = "\n".join([f"c-mine {me}", f"c-live {live}", f"c-dead {dead}", "c-unlabelled "])
        calls = []

        async def fake_docker(*args, check=True):
            calls.append(args)
            return 0, listing if args[0] == "ps" else ""

        monkeypatch.setattr(docker, "_docker", fake_docker)
        assert asyncio.run(docker.cleanup_containers()) == 3
        assert calls[-1] == ("rm", "-f", "c-mine", "c-dead", "c-unlabelled")
        assert asyncio.run(docker.cleanup_containers("all")) == 4
        assert calls[-1] == ("rm", "-f", "c-mine", "c-live", "c-dead", "c-unlabelled")
    finally:
        other.kill()
        other.wait()
    assert me.startswith(f"{os.getpid()}-")
