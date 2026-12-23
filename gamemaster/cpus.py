"""CPU placement for timed players (DESIGN.md D22).

Hybrid CPUs (such as the Ryzen AI 300 series, with full Zen 5 and compact Zen 5c
cores) run the same Python code at very different speeds depending on the core.
A player's 5 s per move would then depend on where the OS happens to schedule it.
Tournaments therefore pin each game's player containers to one of the fastest
cores, and keep the game master and baseline players off those cores.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Iterable
from pathlib import Path

SYS_CPU = Path("/sys/devices/system/cpu")


def max_freqs(sys_cpu: Path = SYS_CPU, cpus: Iterable[int] | None = None) -> dict[int, int]:
    """Maximum frequency (kHz) of each CPU in `cpus` (default: every CPU this process may
    use); empty if unknown."""
    if cpus is not None:
        allowed = set(cpus)
    else:
        try:
            allowed = os.sched_getaffinity(0)
        except (AttributeError, OSError):
            allowed = set(range(os.cpu_count() or 1))
    out = {}
    for cpu in sorted(allowed):
        f = sys_cpu / f"cpu{cpu}" / "cpufreq" / "cpuinfo_max_freq"
        try:
            out[cpu] = int(f.read_text().strip())
        except (OSError, ValueError):
            return {}
    return out


def fast_cores(sys_cpu: Path = SYS_CPU, tolerance: float = 0.05) -> list[int]:
    """The CPUs within ``tolerance`` of the highest maximum frequency.

    On a machine whose cores are all alike (or where frequencies are unknown) this
    is every usable CPU.
    """
    freqs = max_freqs(sys_cpu)
    if not freqs:
        try:
            return sorted(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            return list(range(os.cpu_count() or 1))
    top = max(freqs.values())
    return [cpu for cpu, f in freqs.items() if f >= top * (1 - tolerance)]


def siblings(cpu: int, sys_cpu: Path = SYS_CPU) -> set[int]:
    """The hardware threads that share ``cpu``'s physical core (including ``cpu``)."""
    f = sys_cpu / f"cpu{cpu}" / "topology" / "thread_siblings_list"
    try:
        text = f.read_text().strip()
    except OSError:
        return {cpu}
    out: set[int] = set()
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out or {cpu}


def choose_game_cores(concurrency: int, sys_cpu: Path = SYS_CPU) -> list[int]:
    """Cores for player containers: one per concurrent game, from the fast set.

    Only one hardware thread per physical core is used (its siblings are kept idle,
    see reserved_cpus), so two games never share a core. At least one physical core
    is always left for the game master and the baselines.
    """
    fast = fast_cores(sys_cpu)
    try:
        usable = set(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        usable = set(range(os.cpu_count() or 1))
    picked: list[int] = []
    covered: set[int] = set()
    for cpu in fast:
        if cpu not in covered:
            picked.append(cpu)
            covered |= siblings(cpu, sys_cpu)
    # Keep back a physical core if the fast cores would take every CPU.
    while len(picked) > 1 and usable <= reserved_cpus(picked, sys_cpu):
        picked.pop()
    return picked[:max(1, concurrency)]


def reserved_cpus(game_cores: list[int], sys_cpu: Path = SYS_CPU) -> set[int]:
    """Every hardware thread of the physical cores that games are pinned to."""
    out: set[int] = set()
    for c in game_cores:
        out |= siblings(c, sys_cpu)
    return out


class CorePool:
    """Hands out one core per game; a game waits if every core is in use."""

    def __init__(self, cores: list[int]):
        self.cores = list(cores)
        self._free: asyncio.Queue[int] = asyncio.Queue()
        for c in self.cores:
            self._free.put_nowait(c)

    async def acquire(self) -> int:
        return await self._free.get()

    def release(self, core: int) -> None:
        self._free.put_nowait(core)


def keep_off(cores: list[int]) -> list[int] | None:
    """Restrict this process (and children started later) to the other CPUs.

    ``cores`` are the game cores; their sibling threads are avoided as well.

    Returns the previous affinity so it can be restored, or None if unchanged.
    """
    try:
        before = os.sched_getaffinity(0)
    except (AttributeError, OSError):
        return None
    rest = before - reserved_cpus(cores)
    if not rest or rest == before:
        return None
    os.sched_setaffinity(0, rest)
    return sorted(before)


def restore(previous: list[int] | None) -> None:
    if previous:
        try:
            os.sched_setaffinity(0, previous)
        except OSError:
            pass
