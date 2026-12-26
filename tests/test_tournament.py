"""Phase 3: openings, ratings, storage, scheduling and tournament runs."""

import asyncio
import json
import shutil
import textwrap
from pathlib import Path

import pytest

from gamemaster.match import apply_opening
from gamemaster.players.docker import docker_available
from gamemaster.ratings import bradley_terry, cross_table, group_summary, standings, to_elo
from gamemaster.storage import Storage
from gamemaster.tournament import ConfigError, load_config, run_tournament, schedule

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "players" / "reference"


def write_config(tmp_path: Path, body: str, name: str = "t.yaml") -> Path:
    p = tmp_path / name
    p.write_text(textwrap.dedent(body))
    return p


def quiet(_msg: str) -> None:
    pass


# ---- openings --------------------------------------------------------------

def test_openings_file_is_valid():
    data = json.loads((ROOT / "openings" / "v1.json").read_text())
    ids = [o["id"] for o in data["openings"]]
    assert ids[0] == "standard" and len(ids) == 9 and len(set(ids)) == 9  # D10
    positions = set()
    for o in data["openings"]:
        pos, _ = apply_opening(o["moves"])
        assert pos.has_move()
        positions.add((pos.black, pos.white, pos.to_move))
    assert len(positions) == 9


# ---- ratings ---------------------------------------------------------------

def test_bradley_terry_orders_players():
    games = [("a", "b", 1.0)] * 8 + [("a", "b", 0.0)] * 2 + [("b", "c", 1.0)] * 8 + [("b", "c", 0.0)] * 2
    s = bradley_terry(games)
    assert s["a"] > s["b"] > s["c"]


def test_bradley_terry_finite_for_perfect_record():
    s = bradley_terry([("a", "b", 1.0)] * 10)
    assert all(abs(v) < 10 for v in s.values())
    assert s["a"] > s["b"]


def test_elo_anchor():
    elo = to_elo({"random": 0.3, "x": 1.0}, anchor="random")
    assert elo["random"] == 0
    assert elo["x"] > 0


def test_equal_record_gives_equal_rating():
    s = bradley_terry([("a", "b", 1.0), ("a", "b", 0.0), ("b", "a", 0.5)])
    assert abs(s["a"] - s["b"]) < 1e-9


def _row(black, white, result, sb, sw, termination="normal", infraction_by=None):
    return dict(black=black, white=white, result=result, score_black=sb, score_white=sw,
                termination=termination, infraction_by=infraction_by)


def test_standings_counts_and_infractions():
    games = [
        _row("a", "random", "B", 40, 24),
        _row("random", "a", "W", 20, 44),
        _row("a", "random", "W", 10, 54, "illegal_move", "a"),
    ]
    table = {s.player: s for s in standings(games, {"a": "model-x"})}
    a = table["a"]
    assert (a.wins, a.draws, a.losses, a.games) == (2, 0, 1, 3)
    assert a.infractions == {"illegal_move": 1}
    assert a.avg_disc_diff == pytest.approx((16 + 24 - 44) / 3)
    assert table["random"].rating == 0
    assert a.group == "model-x"


def test_group_summary_best_and_median():
    games = []
    for p, wins in (("m/gen-1", 9), ("m/gen-2", 5), ("m/gen-3", 1)):
        games += [_row(p, "random", "B", 40, 24)] * wins + [_row(p, "random", "W", 24, 40)] * (10 - wins)
    groups = {"m/gen-1": "m", "m/gen-2": "m", "m/gen-3": "m"}
    summary = group_summary(standings(games, groups))
    assert summary[0]["group"] == "m"
    assert summary[0]["best"] == "m/gen-1"
    assert summary[0]["players"] == 3
    assert summary[0]["best_rating"] > summary[0]["median_rating"]


def test_cross_table():
    games = [_row("a", "b", "B", 40, 24), _row("b", "a", "draw", 32, 32)]
    assert cross_table(games, ["a", "b"]) == [["·", "1-1-0"], ["0-1-1", "·"]]


# ---- config and schedule ---------------------------------------------------

def test_load_config_and_schedule(tmp_path):
    cfg = load_config(write_config(tmp_path, f"""
        name: sched
        tracks: [main, assisted]
        opening_ids: [standard, o1, o2]
        players:
          - baseline: random
          - baseline: greedy
          - baseline: minimax2
          - path: {REFERENCE}
            name: ref
            group: human
    """))
    assert [p.name for p in cfg.players] == ["random", "greedy", "minimax2", "ref"]
    assert cfg.players[3].kind == "docker" and cfg.players[3].sha256
    games = schedule(cfg, cfg.players)
    # 2 tracks x C(4,2)=6 pairs x 3 openings x 2 colours
    assert len(games) == 2 * 6 * 3 * 2
    assert len({g.game_id for g in games}) == len(games)
    # every pair plays both colours from every opening
    pairs = {(g.track, g.opening.id, g.black.name, g.white.name) for g in games}
    assert ("main", "o1", "random", "greedy") in pairs and ("main", "o1", "greedy", "random") in pairs


def test_glob_players_and_groups(tmp_path):
    for model in ("m1", "m2"):
        for n in (1, 2):
            d = tmp_path / "generated" / model / f"gen-{n}"
            d.mkdir(parents=True)
            shutil.copy(REFERENCE / "player.py", d / "player.py")
    cfg = load_config(write_config(tmp_path, f"""
        name: globbed
        players:
          - baseline: random
          - glob: {tmp_path}/generated/*/gen-*
            group_from: parent
    """))
    names = {p.name: p.group for p in cfg.players}
    assert names == {"random": None, "m1/gen-1": "m1", "m1/gen-2": "m1", "m2/gen-1": "m2", "m2/gen-2": "m2"}


@pytest.mark.parametrize("body,message", [
    ("name: x\nplayers: [{baseline: random}]", "at least two"),
    ("name: x\nplayers: [{baseline: random}, {baseline: nope}]", "unknown baseline"),
    ("name: x\nplayers: [{baseline: random}, {baseline: random}]", "duplicate"),
    ("name: 'bad name'\nplayers: [{baseline: random}, {baseline: greedy}]", "may only contain"),
    ("name: x\ntracks: [blitz]\nplayers: [{baseline: random}, {baseline: greedy}]", "tracks"),
    ("name: x\nopening_ids: [zz]\nplayers: [{baseline: random}, {baseline: greedy}]", "unknown opening"),
])
def test_config_errors(tmp_path, body, message):
    with pytest.raises(ConfigError, match=message):
        load_config(write_config(tmp_path, body))


# ---- full runs -------------------------------------------------------------

def _run(cfg, storage, **kw):
    return asyncio.run(run_tournament(cfg, storage, progress=quiet, **kw))


def test_tournament_run_resume_and_extend(tmp_path):
    body = """
        name: small
        opening_ids: [standard, o1]
        launcher: subprocess
        players:
          - baseline: random
          - baseline: greedy
    """
    storage = Storage(tmp_path / "data")
    result = _run(load_config(write_config(tmp_path, body)), storage)
    assert result["played"] == 4
    assert storage.get_tournament("small")["status"] == "finished"
    rows = storage.games("small")
    assert len(rows) == 4
    record = storage.load_game(rows[0]["game_id"])
    assert record["tournament_id"] == "small" and record["plies"]

    # Resume: nothing left to play.
    assert _run(load_config(write_config(tmp_path, body)), storage)["played"] == 0

    # Extend with a new player (subprocess launcher): only the new pairings are played.
    extended = body + f"""
          - path: {REFERENCE}
            name: ref
    """
    result = _run(load_config(write_config(tmp_path, extended)), storage)
    assert result["played"] == 8  # 2 new pairs x 2 openings x 2 colours
    players = {p["name"]: p for p in storage.players("small")}
    assert players["ref"]["eligible"] and players["ref"]["conformance"]["passed"]

    # Changing an immutable setting is refused unless --fresh.
    changed = body.replace("name: small", "name: small\n        time_per_move_ms: 1000")
    with pytest.raises(ConfigError, match="different settings"):
        _run(load_config(write_config(tmp_path, changed)), storage)
    assert _run(load_config(write_config(tmp_path, changed)), storage, fresh=True)["played"] == 4


def test_ineligible_player_is_excluded(tmp_path):
    bad = tmp_path / "bad"
    bad.mkdir()
    shutil.copy(ROOT / "templates" / "python-player" / "player.py", bad / "player.py")  # unimplemented
    cfg = load_config(write_config(tmp_path, f"""
        name: gate
        opening_ids: [standard]
        launcher: subprocess
        players:
          - baseline: random
          - baseline: greedy
          - path: {bad}
            name: template
    """))
    storage = Storage(tmp_path / "data")
    result = _run(cfg, storage)
    assert result["eligible"] == ["random", "greedy"]
    assert result["played"] == 2
    players = {p["name"]: p for p in storage.players("gate")}
    assert not players["template"]["eligible"]


def test_conformance_gate_runs_in_parallel_and_keeps_order(tmp_path, monkeypatch):
    import gamemaster.tournament as tournament

    ref = ROOT / "players" / "reference"
    cfg = load_config(write_config(tmp_path, f"""
        name: gate-parallel
        concurrency: 2
        launcher: subprocess
        players:
          - baseline: random
          - path: {ref}
            name: slow
          - path: {ref}
            name: bad
          - path: {ref}
            name: fast
    """))
    running = {"now": 0, "max": 0}
    delay = {"slow": 0.2, "bad": 0.05, "fast": 0.01}

    class Report:
        def __init__(self, ok):
            self.passed, self.checks, self.info = ok, [], {}

        def to_dict(self):
            return {"passed": self.passed}

    async def fake_conformance(player, time_per_move_ms):
        running["now"] += 1
        running["max"] = max(running["max"], running["now"])
        await asyncio.sleep(delay[player.name])
        running["now"] -= 1
        return Report(player.name != "bad")

    monkeypatch.setattr(tournament, "run_conformance", fake_conformance)
    lines = []
    eligible = asyncio.run(tournament.gate_players(cfg, Storage(tmp_path / "data"), lines.append))
    assert [e.name for e in eligible] == ["random", "slow", "fast"]
    assert running["max"] == 2
    # the fast player finished while the slow one was still being checked
    assert lines.index("conformance: fast PASS") < lines.index("conformance: slow PASS")


def test_resume_keeps_stored_conformance_verdict(tmp_path, monkeypatch):
    import gamemaster.tournament as tournament

    pdir = tmp_path / "p"
    shutil.copytree(ROOT / "players" / "reference", pdir)
    body = f"""
        name: gate-resume
        launcher: subprocess
        players:
          - baseline: random
          - path: {pdir}
            name: edge
    """
    verdict = {"ok": True, "calls": 0}

    class Report:
        checks, info = [], {}

        def __init__(self, ok):
            self.passed = ok

        def to_dict(self):
            return {"passed": self.passed}

    async def fake_conformance(player, time_per_move_ms):
        verdict["calls"] += 1
        return Report(verdict["ok"])

    monkeypatch.setattr(tournament, "run_conformance", fake_conformance)
    storage = Storage(tmp_path / "data")
    gate = lambda: [e.name for e in asyncio.run(tournament.gate_players(
        load_config(write_config(tmp_path, body)), storage, lambda m: None))]
    assert gate() == ["random", "edge"]
    # A flaky second check would now fail, but the stored verdict for the same code stands.
    verdict["ok"] = False
    assert gate() == ["random", "edge"]
    assert verdict["calls"] == 1
    # Changed code is checked again.
    (pdir / "player.py").write_text((pdir / "player.py").read_text() + "\n# changed\n")
    assert gate() == ["random"]
    assert verdict["calls"] == 2


@pytest.mark.skipif(not docker_available(), reason="docker not installed")
def test_docker_tournament(tmp_path):
    cfg = load_config(write_config(tmp_path, f"""
        name: dockerized
        opening_ids: [standard]
        concurrency: 2
        players:
          - baseline: greedy
          - path: {REFERENCE}
            name: ref
    """))
    storage = Storage(tmp_path / "data")
    result = _run(cfg, storage)
    assert result["played"] == 2
    env = storage.get_tournament("dockerized")["environment"]
    assert env["launcher"] == "docker" and env["player_image_id"].startswith("sha256:")
    assert all(g["termination"] == "normal" for g in storage.games("dockerized"))


def test_archive_finished_tournament_into_run(tmp_path):
    import gzip
    import json

    from gamemaster.generation.archive import Scrubber
    from gamemaster.tournament_archive import export_tournament

    body = """
        name: small
        opening_ids: [standard]
        launcher: subprocess
        players:
          - baseline: random
          - baseline: greedy
    """
    storage = Storage(tmp_path / "data")
    _run(load_config(write_config(tmp_path, body)), storage)
    results = tmp_path / "results"
    (results / "run-1").mkdir(parents=True)
    sc = Scrubber(root=tmp_path, home=tmp_path / "nohome", host="secrethost")
    dest = export_tournament(storage, "small", "run-1", results_root=results, scrubber=sc,
                             standings_text="Tournament small on secrethost\n")
    assert dest == results / "run-1" / "tournaments" / "small"
    assert (dest / "standings.txt").read_text() == "Tournament small on local\n"
    assert json.loads((dest / "tournament.json").read_text())["environment"]["host"] == "local"
    assert len((dest / "games.csv").read_text().splitlines()) == 3   # header + 2 games
    with gzip.open(dest / "games.jsonl.gz", "rt") as f:
        assert [json.loads(line)["tournament_id"] for line in f] == ["small", "small"]
    standings = json.loads((dest / "standings.json").read_text())
    assert {s["player"] for s in standings["tracks"][0]["standings"]} == {"random", "greedy"}
    with pytest.raises(ValueError, match="already exists"):
        export_tournament(storage, "small", "run-1", results_root=results, scrubber=sc, standings_text="")
