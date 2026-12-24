"""Trial games: a quick strength check after the conformance check.

Conformance proves that a player's moves are legal, well-formed and on time; it says nothing
about whether its search works. A trial plays as many games as fit in a time budget
(default 60 s) against two baselines:

  random      a sanity check: any working search beats it nearly every game, so a
              coin-flip record means the search is broken
  positional  a quality bar (rated about 300 in the reference ladder); deterministic and
              instant, so the budget goes to the player under test

Games cycle through the openings, and within each opening through both colours and both
opponents, so a run cut short by the budget stays balanced. Deterministic players would
otherwise repeat the same game. Results are reported per opponent and per colour, because a
colour-specific bug only shows up that way. A game already started when the budget runs out
is finished, so a trial can run over the budget by up to one game. Fast players stop at
MAX_GAMES games.

The trial is a measurement: the generating model never sees it (DESIGN.md D23).
"""

from __future__ import annotations

import itertools
import json
import statistics
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .match import NORMAL, MatchConfig, play_game
from .players.base import Player
from .players.baselines import make_baseline

ROOT = Path(__file__).resolve().parents[1]
OPENINGS = ROOT / "openings" / "v1.json"
DEFAULT_OPPONENTS = ("random", "positional")
MAX_CONSECUTIVE_INFRACTIONS = 4   # a player that keeps crashing is not worth more games
MAX_GAMES = 144                   # 4 full cycles of 9 openings x 2 colours x 2 opponents; fast
                                  # players would otherwise play thousands of games a minute


@dataclass
class TrialSettings:
    budget_s: float = 60.0
    opponents: tuple[str, ...] = DEFAULT_OPPONENTS
    time_per_move_ms: int = 5000
    openings: Path = OPENINGS
    seed: int = 1
    max_games: int = MAX_GAMES


def schedule(openings: list[tuple[str, list[str]]], opponents: tuple[str, ...]) -> Iterator[tuple[str, list[str], str, str]]:
    """Endless (opening_id, moves, opponent, player_colour), balanced at every prefix of
    len(opponents) * 2 games."""
    for oid, moves in itertools.cycle(openings):
        for colour in ("B", "W"):
            for opp in opponents:
                yield oid, moves, opp, colour


def _empty() -> dict[str, Any]:
    return {"games": 0, "wins": 0, "draws": 0, "losses": 0, "margin_total": 0}


def _add(t: dict[str, Any], outcome: str, margin: int) -> None:
    t["games"] += 1
    t[{"W": "wins", "D": "draws", "L": "losses"}[outcome]] += 1
    t["margin_total"] += margin


def _finish(t: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in t.items() if k != "margin_total"}
    out["avg_margin"] = round(t["margin_total"] / t["games"], 1) if t["games"] else None
    out["score"] = round((t["wins"] + 0.5 * t["draws"]) / t["games"], 3) if t["games"] else None
    return out


def wdl(t: dict[str, Any]) -> str:
    return f"{t['wins']}-{t['draws']}-{t['losses']}"


async def run_trial(player: Player, settings: TrialSettings | None = None,
                    progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Play `player` (already started) against the opponents until the budget is used."""
    s = settings or TrialSettings()
    data = json.loads(Path(s.openings).read_text())
    openings = [(o["id"], o["moves"]) for o in data["openings"]]
    config = MatchConfig(time_per_move_ms=s.time_per_move_ms)
    me = player.name
    table = {opp: {"all": _empty(), "B": _empty(), "W": _empty()} for opp in s.opponents}
    games, infractions, move_ms, think_s = [], {}, [], []
    consecutive_bad = 0
    start = time.monotonic()
    for i, (oid, moves, opp_name, colour) in enumerate(schedule(openings, s.opponents)):
        if time.monotonic() - start >= s.budget_s or i >= s.max_games:
            break
        opp = make_baseline(opp_name, seed=s.seed + i)
        opp.name = opp_name if opp_name != me else f"{opp_name}-opponent"
        black, white = (player, opp) if colour == "B" else (opp, player)
        rec = await play_game(black, white, config=config, opening=moves, game_id=f"trial-{i}")
        other = "W" if colour == "B" else "B"
        margin = rec.score.get(colour, 0) - rec.score.get(other, 0)
        outcome = "D" if rec.result == "draw" else ("W" if rec.result == colour else "L")
        mine = [p.elapsed_ms for p in rec.plies if p.color == colour and p.elapsed_ms is not None]
        move_ms += mine
        think_s.append(sum(mine) / 1000)
        by_me = rec.infraction and rec.infraction.get("player") == me
        if by_me:
            reason = rec.infraction.get("reason", rec.termination)
            infractions[reason] = infractions.get(reason, 0) + 1
            consecutive_bad += 1
        else:
            consecutive_bad = 0
        for key in ("all", colour):
            _add(table[opp_name][key], outcome, margin)
        games.append({"opponent": opp_name, "colour": colour, "opening": oid, "outcome": outcome,
                      "margin": margin, "termination": rec.termination,
                      "infraction": rec.infraction.get("reason") if by_me else None,
                      "detail": (rec.infraction.get("detail") or "")[:200] if by_me else None})
        if progress:
            progress(f"  {me} ({colour}) vs {opp_name} [{oid}]: {outcome} {margin:+d}"
                     + (f" ({rec.termination})" if rec.termination != NORMAL else ""))
        if consecutive_bad >= MAX_CONSECUTIVE_INFRACTIONS:
            break
    elapsed = time.monotonic() - start
    result = {
        "budget_s": s.budget_s,
        "elapsed_s": round(elapsed, 1),
        "games": len(games),
        "time_per_move_ms": s.time_per_move_ms,
        "opponents": {opp: {k: _finish(v) for k, v in t.items()} for opp, t in table.items()},
        "infractions": infractions,
        "stopped_early": consecutive_bad >= MAX_CONSECUTIVE_INFRACTIONS,
        "hit_max_games": len(games) >= s.max_games,
        "max_move_ms": max(move_ms) if move_ms else None,
        "median_think_s_per_game": round(statistics.median(think_s), 2) if think_s else None,
        "game_list": games,
    }
    result["summary"] = summary(result)
    return result


def summary(t: dict[str, Any]) -> str:
    parts = []
    for opp, r in t["opponents"].items():
        a, b, w = r["all"], r["B"], r["W"]
        parts.append(f"{opp} {wdl(a)} (as B {wdl(b)}, as W {wdl(w)})")
    extra = f"; infractions {t['infractions']}" if t["infractions"] else ""
    slow = f"; slowest move {t['max_move_ms'] / 1000:.1f} s" if t["max_move_ms"] is not None else ""
    return f"{'; '.join(parts)}; {t['games']} games in {t['elapsed_s']:.0f} s{slow}{extra}"


# ---------------------------------------------------------------- many players

async def trial_players(entries: list[tuple[str, Path]], settings: TrialSettings | None = None, *,
                        docker: bool = True, concurrency: int = 4,
                        progress: Callable[[str], None] = print) -> dict[str, dict[str, Any]]:
    """Trial several players at once. With docker, each player runs in the tournament's
    locked-down container, pinned to its own full-speed core (DESIGN.md D22)."""
    import asyncio

    from . import cpus
    from .players.http import SubprocessPlayer

    s = settings or TrialSettings()
    results: dict[str, dict[str, Any]] = {}
    pool, previous = None, None
    if docker:
        from .players.docker import DockerPlayer, cleanup_containers, ensure_base_image, ensure_network
        await ensure_network()
        await ensure_base_image()
        await cleanup_containers()
        cores = cpus.choose_game_cores(concurrency)
        pool = cpus.CorePool(cores)
        previous = cpus.keep_off(cores)
        progress(f"player containers pinned to cores {cores}")
        concurrency = len(cores)
    sem = asyncio.Semaphore(concurrency)

    async def one(name: str, path: Path) -> None:
        async with sem:
            core = await pool.acquire() if pool else None
            try:
                player = (DockerPlayer(path, name=name, cpuset=core) if docker
                          else SubprocessPlayer(path, name=name))
                try:
                    await player.start()
                except Exception as e:
                    results[name] = {"error": f"did not start: {type(e).__name__}: {e}"[:300]}
                    progress(f"{name}: did not start")
                    return
                try:
                    r = await run_trial(player, s)
                    r["core"] = core
                    results[name] = r
                    progress(f"{name}: {r['summary']}")
                finally:
                    await player.stop()
            finally:
                if pool and core is not None:
                    pool.release(core)

    try:
        await asyncio.gather(*(one(n, p) for n, p in entries))
    finally:
        cpus.restore(previous)
        if docker:
            await cleanup_containers()
    return {n: results[n] for n, _ in entries if n in results}


def trial_archive(run_dir: Path, settings: TrialSettings | None = None, *, docker: bool = True,
                  concurrency: int = 4, progress: Callable[[str], None] = print) -> Path:
    """Trial every player of an archived run (results/RUN/players/<slug>/gen-<n>/player.py) and
    write trials.json, trials.csv and TRIALS.md next to it. The archived generation records are
    not changed."""
    import asyncio
    import csv
    import io
    import platform

    from . import cpus

    s = settings or TrialSettings()
    entries = [(f"{d.parent.name}/{d.name}", d) for d in sorted(run_dir.glob("players/*/gen-*"))
               if (d / "player.py").is_file()]
    if not entries:
        raise ValueError(f"no players under {run_dir / 'players'}")
    progress(f"trial: {len(entries)} players, {s.budget_s:g} s each vs {', '.join(s.opponents)}")
    started = time.time()
    results = asyncio.run(trial_players(entries, s, docker=docker, concurrency=concurrency,
                                        progress=progress))
    meta = {"started_at": started, "finished_at": time.time(), "budget_s": s.budget_s,
            "opponents": list(s.opponents), "time_per_move_ms": s.time_per_move_ms,
            "launcher": "docker" if docker else "subprocess", "python": platform.python_version(),
            "game_cores": sorted({r["core"] for r in results.values() if r.get("core") is not None}) or None}
    if meta["game_cores"]:
        meta["core_max_khz"] = {str(k): v for k, v in cpus.max_freqs(cpus=meta["game_cores"]).items()}
    (run_dir / "trials.json").write_text(json.dumps({"settings": meta, "players": results}, indent=2) + "\n")

    rows = []
    for name, _ in entries:
        r = results.get(name, {"error": "no result"})
        row = {"player": name, "games": r.get("games"), "error": r.get("error")}
        for opp in s.opponents:
            t = (r.get("opponents") or {}).get(opp, {})
            for key, label in (("all", ""), ("B", "_as_black"), ("W", "_as_white")):
                x = t.get(key) or {}
                row[f"{opp}{label}"] = wdl(x) if x else None
                row[f"{opp}{label}_score"] = x.get("score")
            row[f"{opp}_avg_margin"] = (t.get("all") or {}).get("avg_margin")
        row["infractions"] = json.dumps(r.get("infractions")) if r.get("infractions") else None
        row["max_move_ms"] = r.get("max_move_ms")
        rows.append(row)
    with io.StringIO() as buf:
        w = csv.DictWriter(buf, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        (run_dir / "trials.csv").write_text(buf.getvalue())
    (run_dir / "TRIALS.md").write_text(trials_markdown(run_dir.name, meta, entries, results, s) + "\n")
    return run_dir / "TRIALS.md"


def trials_markdown(name: str, meta: dict[str, Any], entries: list[tuple[str, Path]],
                    results: dict[str, dict[str, Any]], s: TrialSettings) -> str:
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(meta["started_at"]))
    head = ["player", "games"]
    for opp in s.opponents:
        head += [f"vs {opp}", f"{opp} as B", f"{opp} as W"]
    head += ["infractions", "slowest move"]
    lines = [f"# Trial games: {name}", "",
             f"Each archived player played as many games as fit in {s.budget_s:g} s against "
             f"{' and '.join(s.opponents)}, cycling through the openings with both colours "
             f"({meta['launcher']}, {s.time_per_move_ms} ms per move"
             + (f", one full-speed core each: {meta['game_cores']}" if meta.get("game_cores") else "")
             + f"; run {when}). W-D-L from the player's side. Generated by `arena trial-archive`; "
             "the data is in [trials.json](trials.json) and [trials.csv](trials.csv).", "",
             "A working search beats random nearly every game; a record near even against random "
             "means the search does not work. A large gap between the two colours points to a "
             "colour-specific bug.", "",
             "| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    for pname, _ in entries:
        r = results.get(pname)
        if not r or "error" in r:
            err = (r or {}).get("error", "no result").splitlines()[0].replace("|", "/")
            lines.append(f"| {pname} | – | {err} |")
            continue
        cells = [pname, str(r["games"])]
        for opp in s.opponents:
            t = r["opponents"][opp]
            cells += [wdl(t["all"]), wdl(t["B"]), wdl(t["W"])]
        cells.append(", ".join(f"{k} {v}" for k, v in r["infractions"].items()) or "–")
        cells.append(f"{r['max_move_ms'] / 1000:.1f} s" if r["max_move_ms"] is not None else "–")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
