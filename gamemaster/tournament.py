"""Tournament scheduler and runner (DESIGN.md §5).

A tournament is described by a YAML config (see configs/tournament.example.yaml):
round robin over all eligible players, from every opening, with both colours,
in each track. Non-baseline players must pass the conformance suite first.

Game IDs are deterministic, so re-running the same config resumes: finished
games are skipped. Players may be added to an existing tournament; only the
new pairings are played.
"""

from __future__ import annotations

import asyncio
import glob
import itertools
import json
import os
import platform
import re
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

import yaml

from . import cpus
from .conformance import run_conformance
from .match import CRASH, EventCallback, GameRecord, MatchConfig, apply_opening, play_game
from .players.base import Player, shutdown_process_pool, use_process_pool
from .players.baselines import BASELINES, make_baseline
from .players.docker import (DockerLimits, DockerPlayer, cleanup_containers, ensure_base_image,
                             ensure_network, file_sha256, player_file)
from .players.http import HttpPlayer, SubprocessPlayer
from .storage import Storage

ROOT = Path(__file__).resolve().parents[1]
TRACKS = ("main", "assisted")
# Changing any of these makes old results incomparable, so resuming is refused.
IMMUTABLE_KEYS = ("time_per_move_ms", "openings_version", "malformed_retries")


class ConfigError(ValueError):
    pass


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class PlayerEntry:
    name: str
    kind: str  # baseline | docker | subprocess | http
    spec: str
    group: str | None = None
    sha256: str | None = None
    docker_limits: DockerLimits | None = None

    def make(self, cpuset: int | None = None) -> Player:
        """A fresh player instance for one game; ``cpuset`` pins a Docker player to one core."""
        if self.kind == "baseline":
            p = make_baseline(self.spec, seed=0)
            p.name = self.name
            return p
        if self.kind == "docker":
            return DockerPlayer(self.spec, name=self.name, limits=self.docker_limits, cpuset=cpuset)
        if self.kind == "subprocess":
            return SubprocessPlayer(self.spec, name=self.name)
        if self.kind == "http":
            return HttpPlayer(self.spec, name=self.name)
        raise ConfigError(f"unknown player kind {self.kind!r}")


@dataclass
class Opening:
    id: str
    moves: list[str]


@dataclass
class TournamentConfig:
    name: str
    players: list[PlayerEntry]
    openings: list[Opening]
    openings_version: int
    tracks: list[str] = field(default_factory=lambda: ["main"])
    time_per_move_ms: int = 5000
    malformed_retries: int = 1
    concurrency: int = 4
    require_conformance: bool = True
    launcher: str = "docker"
    anchor: str = "random"
    pin_cores: bool = True
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return self.name

    def immutable(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in IMMUTABLE_KEYS}


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", text).strip("-")


def load_config(path: str | Path) -> TournamentConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    base = path.parent

    def resolve(p: str) -> Path:
        q = Path(p)
        if q.is_absolute():
            return q
        for root in (Path.cwd(), ROOT, base):
            if (root / q).exists():
                return (root / q).resolve()
        return (ROOT / q).resolve()

    name = raw.get("name") or path.stem
    if _slug(name) != name:
        raise ConfigError(f"tournament name {name!r} may only contain letters, digits, '.', '_' and '-'")

    launcher = raw.get("launcher", "docker")
    if launcher not in ("docker", "subprocess"):
        raise ConfigError("launcher must be 'docker' or 'subprocess'")
    dl = raw.get("docker") or {}
    limits = DockerLimits(cpus=float(dl.get("cpus", 1.0)), memory=str(dl.get("memory", "512m")),
                          pids=int(dl.get("pids", 64)))

    players: list[PlayerEntry] = []
    for item in raw.get("players") or []:
        if "baseline" in item:
            b = item["baseline"]
            if b not in BASELINES:
                raise ConfigError(f"unknown baseline {b!r}")
            players.append(PlayerEntry(item.get("name", b), "baseline", b, item.get("group")))
        elif "url" in item:
            players.append(PlayerEntry(item.get("name") or _slug(item["url"]), "http", item["url"], item.get("group")))
        elif "path" in item or "glob" in item:
            if "path" in item:
                paths = [resolve(item["path"])]
            else:
                pattern = item["glob"] if Path(item["glob"]).is_absolute() else str(ROOT / item["glob"])
                paths = [Path(p) for p in sorted(glob.glob(pattern))]
                if not paths:
                    print(f"warning: glob {item['glob']!r} matched no players")
            for p in paths:
                if "glob" in item and p.is_dir() and not (p / "player.py").is_file():
                    print(f"note: {p} has no player.py (generation produced no player); skipped")
                    continue
                f = player_file(p)
                d = f.parent
                if "path" in item and item.get("name"):
                    pname = item["name"]
                elif "glob" in item:
                    pname = f"{d.parent.name}/{d.name}"
                else:
                    pname = d.name
                group = item.get("group")
                if item.get("group_from") == "parent":
                    group = d.parent.name
                players.append(PlayerEntry(pname, launcher, str(d), group, sha256=file_sha256(f),
                                           docker_limits=limits))
        else:
            raise ConfigError(f"player entry needs baseline, path, glob or url: {item!r}")

    names = [p.name for p in players]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        raise ConfigError(f"duplicate player names: {', '.join(sorted(dupes))}")
    if len(players) < 2:
        raise ConfigError("a tournament needs at least two players")

    openings_path = resolve(raw.get("openings", "openings/v1.json"))
    odata = json.loads(openings_path.read_text())
    openings = [Opening(o["id"], o["moves"]) for o in odata["openings"]]
    if raw.get("opening_ids"):
        wanted = list(raw["opening_ids"])
        unknown = set(wanted) - {o.id for o in openings}
        if unknown:
            raise ConfigError(f"unknown opening ids: {', '.join(sorted(unknown))}")
        openings = [o for o in openings if o.id in wanted]
    for o in openings:
        apply_opening(o.moves)  # validates

    tracks = list(raw.get("tracks") or ["main"])
    if not tracks or any(t not in TRACKS for t in tracks):
        raise ConfigError(f"tracks must be a non-empty subset of {TRACKS}")

    return TournamentConfig(
        name=name, players=players, openings=openings, openings_version=int(odata.get("version", 1)),
        tracks=tracks, time_per_move_ms=int(raw.get("time_per_move_ms", 5000)),
        malformed_retries=int(raw.get("malformed_retries", 1)),
        concurrency=max(1, int(raw.get("concurrency", 4))),
        require_conformance=bool(raw.get("require_conformance", True)), launcher=launcher,
        anchor=raw.get("anchor", "random"), pin_cores=bool(dl.get("pin_cores", True)), raw=raw)


# ---------------------------------------------------------------------------
# Scheduling
# ---------------------------------------------------------------------------
@dataclass
class ScheduledGame:
    game_id: str
    track: str
    opening: Opening
    black: PlayerEntry
    white: PlayerEntry


def schedule(config: TournamentConfig, eligible: list[PlayerEntry]) -> list[ScheduledGame]:
    games = []
    for track in config.tracks:
        for a, b in itertools.combinations(eligible, 2):
            for opening in config.openings:
                for black, white in ((a, b), (b, a)):
                    gid = _slug(f"{config.id}.{track}.{opening.id}.{black.name}.vs.{white.name}")
                    games.append(ScheduledGame(gid, track, opening, black, white))
    return games


def environment(config: TournamentConfig, image_id: str | None,
                game_cores: list[int] | None = None) -> dict[str, Any]:
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                                text=True, timeout=5).stdout.strip() or None
    except Exception:
        commit = None
    return {"host": socket.gethostname(), "platform": platform.platform(), "cpus": os.cpu_count(),
            "python": platform.python_version(), "git_commit": commit, "launcher": config.launcher,
            "player_image_id": image_id, "game_cores": game_cores,
            # Frequencies of the cores games run on. Not the process's own affinity: by now
            # the game master has moved itself off the game cores (cpus.keep_off).
            "core_max_khz": (cpus.max_freqs(cpus=game_cores) or None) if game_cores else None}


def _forfeit_record(game: ScheduledGame, config: TournamentConfig, loser_color: str, detail: str) -> GameRecord:
    """Record for a game that could not start because a player failed to come up."""
    position, history = apply_opening(game.opening.moves)
    loser = game.black if loser_color == "B" else game.white
    winner_color = "W" if loser_color == "B" else "B"
    count = position.count()
    score = {loser_color: count[loser_color], winner_color: count[winner_color] + position.empties()}
    return GameRecord(
        game_id=game.game_id, black=game.black.name, white=game.white.name, opening=history,
        track=game.track, time_per_move_ms=config.time_per_move_ms, result=winner_color, score=score,
        termination=CRASH, final_board=position.to_rows(),
        infraction={"color": loser_color, "player": loser.name, "reason": CRASH,
                    "detail": f"failed to start: {detail}"[:1000], "response": None,
                    "move_number": len(history) + 1})


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------
Progress = Callable[[str], None]


def _tagged(game: ScheduledGame, config: TournamentConfig, on_event: EventCallback | None,
            watch_delay_ms: int) -> EventCallback | None:
    """Add tournament/track/opening to every event; optionally pace moves for viewers.

    The delay happens after a move has been timed, so it never counts against a player.
    """
    if on_event is None and not watch_delay_ms:
        return None
    tags = {"tournament_id": config.id, "track": game.track, "opening_id": game.opening.id}

    async def handler(event: dict[str, Any]) -> None:
        if on_event is not None:
            r = on_event({**event, **tags})
            if asyncio.iscoroutine(r):
                await r
        if watch_delay_ms and event.get("type") == "move":
            await asyncio.sleep(watch_delay_ms / 1000)

    return handler


async def _play_one(game: ScheduledGame, config: TournamentConfig,
                    on_event: EventCallback | None, watch_delay_ms: int = 0,
                    core: int | None = None) -> GameRecord:
    on_event = _tagged(game, config, on_event, watch_delay_ms)
    # Both players of a game share its core: only the side to move is thinking.
    black, white = game.black.make(cpuset=core), game.white.make(cpuset=core)
    started: list[Player] = []
    try:
        for color, p in (("B", black), ("W", white)):
            try:
                await p.start()
            except Exception as e:
                return _forfeit_record(game, config, color, str(e))
            started.append(p)
        # Keep configured names (DockerPlayer may otherwise adopt /info names).
        black.name, white.name = game.black.name, game.white.name
        mc = MatchConfig(time_per_move_ms=config.time_per_move_ms, assisted=(game.track == "assisted"),
                         malformed_retries=config.malformed_retries)
        return await play_game(black, white, config=mc, opening=game.opening.moves, game_id=game.game_id,
                               on_event=on_event)
    finally:
        for p in started:
            try:
                await p.stop()
            except Exception:
                pass


class _StoredReport:
    """A conformance verdict already stored for this tournament (see gate_players)."""

    def __init__(self, row: dict[str, Any]):
        self.passed = bool(row["eligible"])
        self.info = row.get("info")
        self._data = row["conformance"]

    def to_dict(self) -> dict[str, Any]:
        return self._data


async def gate_players(config: TournamentConfig, storage: Storage, progress: Progress,
                       pool: cpus.CorePool | None = None) -> list[PlayerEntry]:
    """Run the conformance suite for every non-baseline player.

    Players are checked in parallel, up to ``config.concurrency`` at once (each on its own
    pinned core when there is a pool), so slow searchers don't hold up the rest. Results are
    stored and returned in config order.

    On a resume, a player already gated in this tournament with the same code (sha256) keeps
    its stored verdict: a player near the time limit can pass one run and fail the next, and
    re-gating would quietly change the field part-way through. New or changed players are checked.
    """
    sem = asyncio.Semaphore(max(1, config.concurrency))
    stored = {p["name"]: p for p in storage.players(config.id)}

    async def check(entry: PlayerEntry):
        if entry.kind == "baseline" or not config.require_conformance:
            return None, True
        prev = stored.get(entry.name)
        if prev and prev.get("conformance") is not None and prev.get("sha256") == entry.sha256:
            progress(f"conformance: {entry.name} {'PASS' if prev['eligible'] else 'FAIL'} (stored)")
            return _StoredReport(prev), prev["eligible"]
        async with sem:
            progress(f"conformance: {entry.name} ...")
            core = await pool.acquire() if pool else None
            try:
                report = await run_conformance(entry.make(cpuset=core), time_per_move_ms=config.time_per_move_ms)
            finally:
                if pool:
                    pool.release(core)
        failed = [c.name for c in report.checks if not c.passed]
        progress(f"conformance: {entry.name} {'PASS' if report.passed else 'FAIL: ' + '; '.join(failed)}")
        return report, report.passed

    results = await asyncio.gather(*(check(e) for e in config.players))
    eligible = []
    for entry, (report, ok) in zip(config.players, results):
        storage.save_player(config.id, name=entry.name, kind=entry.kind, spec=entry.spec,
                            model_group=entry.group, sha256=entry.sha256,
                            info=report.info if report else None,
                            conformance=report.to_dict() if report else None, eligible=ok)
        if ok:
            eligible.append(entry)
    return eligible


async def run_tournament(config: TournamentConfig, storage: Storage, *, fresh: bool = False,
                         progress: Progress = print, on_event: EventCallback | None = None,
                         on_game: Callable[[GameRecord], Awaitable[None] | None] | None = None,
                         watch_delay_ms: int = 0) -> dict[str, Any]:
    existing = storage.get_tournament(config.id)
    if existing and fresh:
        storage.delete_tournament(config.id)
        existing = None
    if existing:
        old = {k: existing["config"].get(k) for k in IMMUTABLE_KEYS}
        if old != config.immutable():
            raise ConfigError(f"tournament {config.id!r} exists with different settings {old}; "
                              "use --fresh to start over or choose a new name")

    image_id = None
    uses_docker = any(p.kind == "docker" for p in config.players)
    if uses_docker:
        await ensure_network()
        image_id = await ensure_base_image()
        await cleanup_containers()

    # Pin player containers to the fastest cores, one per concurrent game, and keep
    # the game master and the baseline process pool off them (DESIGN.md D22).
    pool = None
    previous_affinity = None
    if uses_docker and config.pin_cores:
        game_cores = cpus.choose_game_cores(config.concurrency)
        pool = cpus.CorePool(game_cores)
        previous_affinity = cpus.keep_off(game_cores)
        progress(f"player containers pinned to cores {game_cores}"
                 + (f" (fewer than concurrency {config.concurrency})"
                    if len(game_cores) < config.concurrency else ""))

    stored_config = {**config.raw, **config.immutable(), "name": config.name}
    if existing:
        progress(f"resuming tournament {config.id}")
        storage.set_status(config.id, "running")
    else:
        storage.create_tournament(config.id, config.name, stored_config, environment(config, image_id, pool.cores if pool else None))

    workers = max(2, min(os.cpu_count() or 2, config.concurrency * 2))
    use_process_pool(workers)
    try:
        eligible = await gate_players(config, storage, progress, pool)
        if len(eligible) < 2:
            raise ConfigError("fewer than two eligible players")
        all_games = schedule(config, eligible)
        done = storage.finished_game_ids(config.id)
        todo = [g for g in all_games if g.game_id not in done]
        progress(f"{len(all_games)} games scheduled, {len(all_games) - len(todo)} already played, "
                 f"{len(todo)} to play (concurrency {config.concurrency})")

        sem = asyncio.Semaphore(config.concurrency)
        counter = {"n": 0}
        start = time.monotonic()

        async def worker(game: ScheduledGame) -> None:
            async with sem:
                # Only games with a Docker player need a core; baseline-only games run in the pool.
                pinned = pool is not None and "docker" in (game.black.kind, game.white.kind)
                core = await pool.acquire() if pinned else None
                try:
                    record = await _play_one(game, config, on_event, watch_delay_ms, core)
                finally:
                    if pinned:
                        pool.release(core)
                storage.save_game(config.id, game.opening.id, record)
                counter["n"] += 1
                inf = f"  [{record.termination} by {record.infraction['player']}]" if record.infraction else ""
                progress(f"[{counter['n']}/{len(todo)}] {game.track} {game.opening.id}: "
                         f"{record.black} {record.score['B']}-{record.score['W']} {record.white}{inf}")
                if on_game:
                    r = on_game(record)
                    if asyncio.iscoroutine(r):
                        await r

        try:
            await asyncio.gather(*(worker(g) for g in todo))
        except BaseException:
            storage.set_status(config.id, "interrupted")
            raise
        storage.set_status(config.id, "finished")
        progress(f"finished {len(todo)} games in {time.monotonic() - start:.0f}s")
        return {"tournament": config.id, "games": len(all_games), "played": len(todo),
                "eligible": [p.name for p in eligible]}
    finally:
        shutdown_process_pool()
        cpus.restore(previous_affinity)
        if uses_docker:
            await cleanup_containers()
