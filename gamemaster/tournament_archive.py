"""Add a finished tournament to a run archive: `arena tournament archive ID RUN`.

Writes results/RUN/tournaments/ID/:

  standings.txt     the `arena tournament standings` output
  standings.json    the same as data (ratings, groups, cross-table, per player)
  games.csv         one row per game (players, opening, score, termination, max move times)
  games.jsonl.gz    every full game record (moves, boards, times), one JSON object per line
  players.json      entries, /info answers and conformance reports
  tournament.json   config, environment and status

Scrubbed like the generation archive (host name, home directory, absolute paths) and refused
if anything private remains.
"""

from __future__ import annotations

import contextlib
import csv
import gzip
import io
import json
import os
import shutil
from pathlib import Path
from typing import Any

from . import cpus
from .generation.archive import RESULTS_ROOT, Scrubber
from .report import standings_report
from .storage import Storage


def _fix_core_freqs(env: dict[str, Any] | None) -> dict[str, Any] | None:
    """Tournaments run before the fix recorded the frequencies of the game master's own
    cores instead of the game cores. Correct that from this machine's sysfs, and say so."""
    if not env or not env.get("game_cores") or not env.get("core_max_khz"):
        return env
    want = {str(c) for c in env["game_cores"]}
    if set(map(str, env["core_max_khz"])) == want:
        return env
    fixed = cpus.max_freqs(cpus=env["game_cores"])
    env = dict(env)
    env["core_max_khz_as_recorded"] = env["core_max_khz"]
    env["core_max_khz"] = {str(k): v for k, v in fixed.items()} or None
    env["core_max_khz_note"] = ("as recorded, these were the game master's own cores, not the game "
                                "cores; core_max_khz was re-read for the game cores when archiving")
    return env


def export_tournament(storage: Storage, tournament_id: str, run: str, *,
                      results_root: Path = RESULTS_ROOT, scrubber: Scrubber | None = None,
                      standings_text: str | None = None) -> Path:
    run_dir = results_root / run
    if not run_dir.is_dir():
        raise ValueError(f"no archived run {run_dir}")
    t = storage.get_tournament(tournament_id)
    if t is None:
        raise ValueError(f"no tournament {tournament_id!r}")
    if t["status"] != "finished":
        raise ValueError(f"tournament {tournament_id!r} is {t['status']}, not finished")
    dest = run_dir / "tournaments" / tournament_id
    if dest.exists():
        raise ValueError(f"{dest} already exists")
    sc = scrubber or Scrubber()
    tmp = dest.with_name(f".{tournament_id}.partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)

    report = standings_report(storage, tournament_id)
    if standings_text is None:
        from .cli import _print_standings
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            _print_standings(storage, tournament_id)
        standings_text = buf.getvalue()
    (tmp / "standings.txt").write_text(sc.text(standings_text))
    (tmp / "standings.json").write_text(json.dumps(sc.obj(report), indent=2) + "\n")

    games = storage.games(tournament_id)
    cols = [c for c in games[0] if c not in ("record_path", "tournament_id")] if games else []
    with io.StringIO() as buf:
        w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(games)
        (tmp / "games.csv").write_text(sc.text(buf.getvalue()))
    with gzip.open(tmp / "games.jsonl.gz", "wt", compresslevel=9) as f:
        for g in games:
            f.write(json.dumps(sc.obj(json.loads(Path(g["record_path"]).read_text()))) + "\n")

    players = sc.obj(storage.players(tournament_id))
    for p in players:
        p.pop("tournament_id", None)
    (tmp / "players.json").write_text(json.dumps(players, indent=2) + "\n")

    env = sc.obj(_fix_core_freqs(t.get("environment")))
    if env:
        env["host"] = "local"
    meta = {k: v for k, v in t.items() if k != "environment"}
    meta["environment"] = env
    (tmp / "tournament.json").write_text(json.dumps(sc.obj(meta), indent=2) + "\n")

    leaks = sc.leaks(tmp)
    with gzip.open(tmp / "games.jsonl.gz", "rt") as f:
        text = f.read()
    leaks += [f"games.jsonl.gz: {bad!r}" for bad in sc.forbidden if bad and bad in text]
    if leaks:
        raise ValueError(f"export still contains private strings (left in {tmp}): " + "; ".join(leaks[:5]))
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp, dest)
    return dest
