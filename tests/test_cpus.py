"""CPU placement for timed players (DESIGN.md D22), against a fake sysfs."""

import asyncio
import os

import pytest

from gamemaster import cpus


def fake_sysfs(tmp_path, layout):
    """layout: {cpu: (max_khz, siblings string)}"""
    for cpu, (khz, sib) in layout.items():
        d = tmp_path / f"cpu{cpu}"
        (d / "cpufreq").mkdir(parents=True)
        (d / "topology").mkdir()
        (d / "cpufreq" / "cpuinfo_max_freq").write_text(f"{khz}\n")
        (d / "topology" / "thread_siblings_list").write_text(f"{sib}\n")
    return tmp_path


@pytest.fixture
def ryzen_ai_350(tmp_path, monkeypatch):
    # This machine: cpus 0-7 are physical cores 0-7 and 8-15 their SMT siblings;
    # even cores are full Zen 5 (5.09 GHz), odd ones Zen 5c (3.5 GHz).
    layout = {}
    for cpu in range(16):
        core = cpu % 8
        layout[cpu] = (5090910 if core % 2 == 0 else 3506494, f"{core},{core + 8}")
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(16)))
    return fake_sysfs(tmp_path, layout)


def test_fast_cores_are_the_full_speed_threads(ryzen_ai_350):
    assert cpus.fast_cores(ryzen_ai_350) == [0, 2, 4, 6, 8, 10, 12, 14]


def test_one_game_per_physical_fast_core(ryzen_ai_350):
    assert cpus.choose_game_cores(6, ryzen_ai_350) == [0, 2, 4, 6]
    assert cpus.choose_game_cores(2, ryzen_ai_350) == [0, 2]
    assert cpus.reserved_cpus([0, 2], ryzen_ai_350) == {0, 2, 8, 10}


def test_uniform_machine_keeps_a_core_for_the_game_master(tmp_path, monkeypatch):
    layout = {cpu: (4000000, f"{cpu % 4},{cpu % 4 + 4}") for cpu in range(8)}
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(8)))
    sys_cpu = fake_sysfs(tmp_path, layout)
    assert cpus.choose_game_cores(8, sys_cpu) == [0, 1, 2]
    assert cpus.choose_game_cores(1, sys_cpu) == [0]


def test_unknown_frequencies_fall_back_to_all_cpus(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1})
    assert cpus.fast_cores(tmp_path) == [0, 1]


def test_core_pool_hands_out_each_core_once():
    asyncio.run(_core_pool())


async def _core_pool():
    pool = cpus.CorePool([3, 5])
    a, b = await pool.acquire(), await pool.acquire()
    assert {a, b} == {3, 5}
    waiter = asyncio.ensure_future(pool.acquire())
    await asyncio.sleep(0)
    assert not waiter.done()
    pool.release(a)
    assert await waiter == a


def test_max_freqs_of_the_game_cores_not_the_own_affinity(ryzen_ai_350, monkeypatch):
    # After keep_off the game master runs on the slow cores; the record must still
    # describe the cores the games run on.
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {1, 3, 5, 7})
    assert set(cpus.max_freqs(ryzen_ai_350).values()) == {3506494}
    assert cpus.max_freqs(ryzen_ai_350, cpus=[0, 2, 4, 6]) == dict.fromkeys([0, 2, 4, 6], 5090910)
