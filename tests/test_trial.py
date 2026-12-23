import asyncio
import json
import shutil
from pathlib import Path

from gamemaster.generation import harness
from gamemaster.generation.models import ModelEntry
from gamemaster.players import docker
from gamemaster.players.baselines import make_baseline
from gamemaster.trial import TrialSettings, run_trial, schedule

ROOT = Path(__file__).resolve().parents[1]


def test_schedule_is_balanced_at_every_cycle():
    s = schedule([("standard", []), ("o1", ["c4", "e3", "f5", "b4"])], ("random", "positional"))
    first = [next(s) for _ in range(8)]
    assert [(o, c) for _, _, o, c in first[:4]] == [
        ("random", "B"), ("positional", "B"), ("random", "W"), ("positional", "W")]
    assert [oid for oid, *_ in first] == ["standard"] * 4 + ["o1"] * 4


def test_trial_counts_by_opponent_and_colour():
    player = make_baseline("minimax2")
    player.name = "m2"
    r = asyncio.run(run_trial(player, TrialSettings(budget_s=30, max_games=8)))
    assert r["games"] == 8 and r["hit_max_games"]
    for opp in ("random", "positional"):
        t = r["opponents"][opp]
        assert t["all"]["games"] == 4 and t["B"]["games"] == 2 and t["W"]["games"] == 2
        assert t["all"]["wins"] + t["all"]["draws"] + t["all"]["losses"] == 4
    assert r["opponents"]["random"]["all"]["wins"] >= 3   # a working search beats random
    assert not r["infractions"]
    assert "random" in r["summary"] and "8 games" in r["summary"]
    assert len(r["game_list"]) == 8


def test_trial_stops_at_budget():
    player = make_baseline("random", seed=3)
    player.name = "r"
    r = asyncio.run(run_trial(player, TrialSettings(budget_s=0.0)))
    assert r["games"] == 0 and r["opponents"]["random"]["all"]["score"] is None


def test_harness_trials_passing_players_after_the_model(tmp_path, monkeypatch):
    monkeypatch.setattr(docker, "docker_available", lambda: False)   # subprocess players
    out = tmp_path / "generated"
    for n, status in ((1, "passed"), (2, "timeout")):
        d = out / "m" / f"gen-{n}"
        d.mkdir(parents=True)
        shutil.copyfile(ROOT / "players" / "reference" / "player.py", d / "player.py")
        (d / "generation.json").write_text(json.dumps({"slug": "m", "generation": n, "status": status}))
    settings = harness.GenerationSettings(output_root=out, trial_s=2)
    asyncio.run(harness._trial_model(ModelEntry("m:x", "m"), [1, 2], settings, lambda msg: None))
    passed = json.loads((out / "m" / "gen-1" / "generation.json").read_text())
    failed = json.loads((out / "m" / "gen-2" / "generation.json").read_text())
    assert passed["trial"]["games"] >= 1 and passed["trial"]["launcher"] == "subprocess"
    assert "game_list" not in passed["trial"]
    assert "trial" not in failed
