"""Viewer API (DESIGN.md §7): REST for stored data, WebSockets for live games.

REST
  GET /api/tournaments                       list
  GET /api/tournaments/{id}                  standings report (all tracks)
  GET /api/tournaments/{id}/games            game rows (?track=&player=)
  GET /api/games/{game_id}                   full record (stored), or live snapshot
  GET /api/live                              live games (?tournament=)
WebSocket
  /ws                                        all live events (?tournament= to filter)
  /ws/games/{game_id}                        one game: snapshot first, then events
  /ws/tournaments/{id}                       events for one tournament

The static viewer is served at /.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ..engine import PASS, Position, parse_square, square_name
from ..report import standings_report
from ..storage import Storage
from .bus import EventBus, Subscription

STATIC_DIR = Path(__file__).resolve().parents[1] / "viewer"


def opening_plies(moves: list[str]) -> list[dict[str, Any]]:
    """Plies for the opening moves (forced passes included), so viewers can step through them."""
    pos = Position.initial()
    out: list[dict[str, Any]] = []
    for mv in moves:
        if mv == PASS:
            continue  # passes are re-derived below
        if pos.must_pass():
            color = pos.to_move
            pos = pos.pass_turn()
            out.append({"ply": len(out) + 1, "color": color, "move": PASS, "flips": [],
                        "board": pos.to_rows(), "opening": True})
        index = parse_square(mv)
        color = pos.to_move
        flips = [square_name(i) for i in pos.flips(index)]
        pos = pos.play(index)
        out.append({"ply": len(out) + 1, "color": color, "move": mv, "flips": flips,
                    "board": pos.to_rows(), "opening": True})
    return out


def create_app(storage: Storage, bus: EventBus | None = None) -> FastAPI:
    bus = bus or EventBus()
    app = FastAPI(title="Othello LLM Arena", version="1.0")
    app.state.storage = storage
    app.state.bus = bus

    # ---- REST ---------------------------------------------------------------
    @app.get("/api/tournaments")
    async def list_tournaments() -> list[dict[str, Any]]:
        return storage.list_tournaments()

    @app.get("/api/tournaments/{tournament_id}")
    async def tournament(tournament_id: str) -> dict[str, Any]:
        try:
            report = standings_report(storage, tournament_id)
        except KeyError:
            raise HTTPException(404, f"no tournament {tournament_id!r}") from None
        report["live"] = bus.live_games(tournament_id)
        return report

    @app.get("/api/tournaments/{tournament_id}/games")
    async def tournament_games(tournament_id: str, track: str | None = None,
                         player: str | None = None) -> list[dict[str, Any]]:
        if storage.get_tournament(tournament_id) is None:
            raise HTTPException(404, f"no tournament {tournament_id!r}")
        rows = storage.games(tournament_id, track)
        if player:
            rows = [r for r in rows if player in (r["black"], r["white"])]
        for r in rows:
            r.pop("record_path", None)
        return rows

    @app.get("/api/games/{game_id}")
    async def game(game_id: str) -> dict[str, Any]:
        record = storage.load_game(game_id)
        if record is not None:
            record["status"] = "finished"
        else:
            record = bus.snapshot(game_id)
            if record is None:
                raise HTTPException(404, f"no game {game_id!r}")
            record = dict(record, plies=list(record["plies"]))
        record["initial_board"] = Position.initial().to_rows()
        record["opening_plies"] = opening_plies(record.get("opening") or [])
        return record

    @app.get("/api/live")
    async def live(tournament: str | None = None) -> list[dict[str, Any]]:
        return bus.live_games(tournament)

    # ---- WebSockets ---------------------------------------------------------
    async def stream(ws: WebSocket, sub: Subscription, first: list[dict[str, Any]]) -> None:
        await ws.accept()

        async def send() -> None:
            for message in first:
                await ws.send_json(message)
            while True:
                await ws.send_json(await sub.get())

        async def watch_disconnect() -> None:
            # Clients don't send anything; this returns when the client goes away,
            # so a handler never sits waiting for events on a dead connection.
            while True:
                if (await ws.receive())["type"] == "websocket.disconnect":
                    return

        tasks = [asyncio.create_task(send()), asyncio.create_task(watch_disconnect())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            sub.close()

    @app.websocket("/ws")
    async def ws_all(ws: WebSocket, tournament: str | None = None) -> None:
        sub = bus.subscribe(tournament_id=tournament)
        await stream(ws, sub, [{"type": "live", "games": bus.live_games(tournament)}])

    @app.websocket("/ws/tournaments/{tournament_id}")
    async def ws_tournament(ws: WebSocket, tournament_id: str) -> None:
        sub = bus.subscribe(tournament_id=tournament_id)
        await stream(ws, sub, [{"type": "live", "games": bus.live_games(tournament_id)}])

    @app.websocket("/ws/games/{game_id}")
    async def ws_game(ws: WebSocket, game_id: str) -> None:
        sub = bus.subscribe(game_id=game_id)  # subscribe before the snapshot so nothing is missed
        snap = bus.snapshot(game_id)
        first = [{"type": "snapshot", "game": snap}] if snap else []
        await stream(ws, sub, first)

    # ---- static viewer --------------------------------------------------------
    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app
