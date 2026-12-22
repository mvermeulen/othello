"""Storage: SQLite for players, tournaments and results; one JSON file per game.

Layout (default root ``data/``):
  data/arena.db
  data/games/<tournament_id>/<game_id>.json
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterable

from .match import GameRecord

SCHEMA = """
CREATE TABLE IF NOT EXISTS tournaments (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    config      TEXT NOT NULL,         -- JSON
    environment TEXT,                  -- JSON: host, image id, git commit, ...
    status      TEXT NOT NULL,         -- running | finished | interrupted
    created_at  REAL NOT NULL,
    finished_at REAL
);
CREATE TABLE IF NOT EXISTS players (
    tournament_id TEXT NOT NULL REFERENCES tournaments(id),
    name          TEXT NOT NULL,
    kind          TEXT NOT NULL,       -- baseline | docker | subprocess | http
    spec          TEXT NOT NULL,
    model_group   TEXT,                -- e.g. the author model slug (DESIGN.md D6)
    sha256        TEXT,
    info          TEXT,                -- JSON from /info
    conformance   TEXT,                -- JSON report
    eligible      INTEGER NOT NULL,
    PRIMARY KEY (tournament_id, name)
);
CREATE TABLE IF NOT EXISTS games (
    game_id       TEXT PRIMARY KEY,
    tournament_id TEXT NOT NULL REFERENCES tournaments(id),
    track         TEXT NOT NULL,
    opening_id    TEXT NOT NULL,
    black         TEXT NOT NULL,
    white         TEXT NOT NULL,
    result        TEXT NOT NULL,       -- B | W | draw
    score_black   INTEGER NOT NULL,
    score_white   INTEGER NOT NULL,
    termination   TEXT NOT NULL,
    infraction_by TEXT,                -- player name, if any
    plies         INTEGER NOT NULL,
    black_ms_max  INTEGER,
    white_ms_max  INTEGER,
    finished_at   REAL NOT NULL,
    record_path   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS games_by_tournament ON games(tournament_id, track);
"""


class Storage:
    def __init__(self, root: str | Path = "data"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        # Shared by the tournament runner and the viewer API (possibly in another
        # process): WAL lets readers proceed while games are being written.
        self.db = sqlite3.connect(self.root / "arena.db", check_same_thread=False, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    # ---- tournaments ------------------------------------------------------
    def get_tournament(self, tournament_id: str) -> dict[str, Any] | None:
        row = self.db.execute("SELECT * FROM tournaments WHERE id = ?", (tournament_id,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["config"] = json.loads(d["config"])
        d["environment"] = json.loads(d["environment"] or "null")
        return d

    def list_tournaments(self) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT t.id, t.name, t.status, t.created_at, t.finished_at, "
            "(SELECT COUNT(*) FROM games g WHERE g.tournament_id = t.id) AS games "
            "FROM tournaments t ORDER BY t.created_at").fetchall()
        return [dict(r) for r in rows]

    def create_tournament(self, tournament_id: str, name: str, config: dict, environment: dict) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO tournaments (id, name, config, environment, status, created_at) "
                "VALUES (?, ?, ?, ?, 'running', ?)",
                (tournament_id, name, json.dumps(config, sort_keys=True), json.dumps(environment), time.time()))

    def set_status(self, tournament_id: str, status: str) -> None:
        with self.db:
            self.db.execute("UPDATE tournaments SET status = ?, finished_at = ? WHERE id = ?",
                            (status, time.time() if status == "finished" else None, tournament_id))

    def delete_tournament(self, tournament_id: str) -> None:
        with self.db:
            for table in ("games", "players"):
                self.db.execute(f"DELETE FROM {table} WHERE tournament_id = ?", (tournament_id,))
            self.db.execute("DELETE FROM tournaments WHERE id = ?", (tournament_id,))
        games_dir = self.root / "games" / tournament_id
        if games_dir.is_dir():
            for f in games_dir.glob("*.json"):
                f.unlink()
            games_dir.rmdir()

    # ---- players ----------------------------------------------------------
    def save_player(self, tournament_id: str, **p: Any) -> None:
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO players (tournament_id, name, kind, spec, model_group, sha256, info, "
                "conformance, eligible) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (tournament_id, p["name"], p["kind"], p["spec"], p.get("model_group"), p.get("sha256"),
                 json.dumps(p.get("info")), json.dumps(p.get("conformance")), int(p["eligible"])))

    def players(self, tournament_id: str) -> list[dict[str, Any]]:
        rows = self.db.execute("SELECT * FROM players WHERE tournament_id = ? ORDER BY name",
                               (tournament_id,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["info"] = json.loads(d["info"] or "null")
            d["conformance"] = json.loads(d["conformance"] or "null")
            d["eligible"] = bool(d["eligible"])
            out.append(d)
        return out

    # ---- games ------------------------------------------------------------
    def finished_game_ids(self, tournament_id: str) -> set[str]:
        rows = self.db.execute("SELECT game_id FROM games WHERE tournament_id = ?", (tournament_id,))
        return {r[0] for r in rows}

    def save_game(self, tournament_id: str, opening_id: str, record: GameRecord) -> Path:
        games_dir = self.root / "games" / tournament_id
        games_dir.mkdir(parents=True, exist_ok=True)
        path = games_dir / f"{record.game_id}.json"
        data = record.to_dict()
        data["tournament_id"] = tournament_id
        data["opening_id"] = opening_id
        path.write_text(json.dumps(data))

        def max_ms(color: str) -> int | None:
            times = [p.elapsed_ms for p in record.plies if p.color == color and p.elapsed_ms is not None]
            return max(times) if times else None

        infraction_by = record.infraction["player"] if record.infraction else None
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO games (game_id, tournament_id, track, opening_id, black, white, result, "
                "score_black, score_white, termination, infraction_by, plies, black_ms_max, white_ms_max, "
                "finished_at, record_path) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (record.game_id, tournament_id, record.track, opening_id, record.black, record.white,
                 record.result, record.score["B"], record.score["W"], record.termination, infraction_by,
                 len(record.plies), max_ms("B"), max_ms("W"), time.time(), str(path)))
        return path

    def games(self, tournament_id: str, track: str | None = None) -> list[dict[str, Any]]:
        sql, args = "SELECT * FROM games WHERE tournament_id = ?", [tournament_id]
        if track:
            sql += " AND track = ?"
            args.append(track)
        return [dict(r) for r in self.db.execute(sql + " ORDER BY game_id", args)]

    def load_game(self, game_id: str) -> dict[str, Any] | None:
        row = self.db.execute("SELECT record_path FROM games WHERE game_id = ?", (game_id,)).fetchone()
        return json.loads(Path(row[0]).read_text()) if row else None

    def tracks(self, tournament_id: str) -> Iterable[str]:
        return [r[0] for r in self.db.execute(
            "SELECT DISTINCT track FROM games WHERE tournament_id = ? ORDER BY track", (tournament_id,))]
