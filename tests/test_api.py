"""Phase 4: event bus, REST API, WebSockets and the static viewer."""

import asyncio
import textwrap

import pytest
from fastapi.testclient import TestClient

from gamemaster.api.bus import EventBus
from gamemaster.api.server import create_app, opening_plies
from gamemaster.engine import Position
from gamemaster.match import play_game
from gamemaster.players.baselines import GreedyPlayer, RandomPlayer
from gamemaster.storage import Storage
from gamemaster.tournament import load_config, run_tournament


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    """A small finished tournament in a temporary data directory."""
    tmp = tmp_path_factory.mktemp("api")
    cfg_path = tmp / "t.yaml"
    cfg_path.write_text(textwrap.dedent("""
        name: apitest
        tracks: [main, assisted]
        opening_ids: [standard, o1]
        launcher: subprocess
        players:
          - baseline: random
          - baseline: greedy
          - baseline: minimax2
    """))
    storage = Storage(tmp / "data")
    asyncio.run(run_tournament(load_config(cfg_path), storage, progress=lambda m: None))
    return storage


@pytest.fixture
def client(stored):
    bus = EventBus()
    with TestClient(create_app(stored, bus)) as c:
        c.bus = bus
        yield c


# ---- REST ------------------------------------------------------------------

def test_list_tournaments(client):
    rows = client.get("/api/tournaments").json()
    assert [r["id"] for r in rows] == ["apitest"]
    assert rows[0]["games"] == 2 * 3 * 2 * 2  # tracks x pairs x openings x colours


def test_tournament_report(client):
    rep = client.get("/api/tournaments/apitest").json()
    assert rep["tournament"]["status"] == "finished"
    assert [t["track"] for t in rep["tracks"]] == ["assisted", "main"]
    main = rep["tracks"][1]
    assert main["games"] == 12
    names = [s["player"] for s in main["standings"]]
    assert sorted(names) == ["greedy", "minimax2", "random"]
    assert next(s for s in main["standings"] if s["player"] == "random")["rating"] == 0
    assert main["cross_table"]["players"] == names
    assert rep["live"] == []


def test_tournament_not_found(client):
    assert client.get("/api/tournaments/nope").status_code == 404
    assert client.get("/api/tournaments/nope/games").status_code == 404


def test_games_filter(client):
    all_main = client.get("/api/tournaments/apitest/games", params={"track": "main"}).json()
    assert len(all_main) == 12
    assert "record_path" not in all_main[0]
    mine = client.get("/api/tournaments/apitest/games", params={"track": "main", "player": "greedy"}).json()
    assert len(mine) == 8 and all("greedy" in (g["black"], g["white"]) for g in mine)


def test_game_record_with_opening_plies(client):
    rows = client.get("/api/tournaments/apitest/games", params={"track": "main"}).json()
    o1 = next(g for g in rows if g["opening_id"] == "o1")
    rec = client.get(f"/api/games/{o1['game_id']}").json()
    assert rec["status"] == "finished"
    assert rec["initial_board"] == Position.initial().to_rows()
    assert [p["move"] for p in rec["opening_plies"]] == rec["opening"]
    assert all(p["opening"] for p in rec["opening_plies"])
    # Ply numbers continue from the opening.
    assert rec["plies"][0]["ply"] == len(rec["opening_plies"]) + 1
    # The last opening ply's board is the position the game started from.
    first = rec["plies"][0]
    assert first["color"] == ("B" if len(rec["opening_plies"]) % 2 == 0 else "W")


def test_game_not_found(client):
    assert client.get("/api/games/nope").status_code == 404


def test_opening_plies_matches_engine():
    plies = opening_plies(["c4", "e3", "f5", "b4"])
    assert [p["color"] for p in plies] == ["B", "W", "B", "W"]
    assert plies[0]["flips"] == ["d4"]
    pos = Position.initial()
    for p in plies:
        from gamemaster.engine import parse_square
        pos = pos.play(parse_square(p["move"]))
        assert p["board"] == pos.to_rows()


# ---- static viewer -----------------------------------------------------------

def test_static_viewer(client):
    r = client.get("/")
    assert r.status_code == 200 and "Othello LLM Arena" in r.text
    for f in ("app.js", "style.css"):
        assert client.get(f"/static/{f}").status_code == 200


# ---- bus and live -------------------------------------------------------------

def _publish_game(bus: EventBus, game_id: str = "live-1", tournament_id: str = "apitest") -> None:
    events = []

    async def collect():
        await play_game(GreedyPlayer(), RandomPlayer(seed=1), game_id=game_id,
                        on_event=lambda e: events.append({**e, "tournament_id": tournament_id,
                                                          "track": "main", "opening_id": "standard"}))

    asyncio.run(collect())
    for e in events:
        bus.publish(e)
    return events


def test_bus_snapshot_tracks_game():
    bus = EventBus()
    events = _publish_game(bus)
    snap = bus.snapshot("live-1")
    assert snap["status"] == "finished"
    assert len(snap["plies"]) == sum(e["type"] == "move" for e in events)
    assert snap["board"] == events[-2]["board"]  # last move event
    assert bus.live_games()[0]["plies"] == len(snap["plies"])
    assert bus.live_games("other") == []


def test_bus_filters_and_overflow():
    bus = EventBus()
    sub_game = bus.subscribe(game_id="g1")
    sub_t = bus.subscribe(tournament_id="t2")
    bus.publish({"type": "move", "game_id": "g1", "tournament_id": "t1"})
    bus.publish({"type": "move", "game_id": "g2", "tournament_id": "t2"})
    assert sub_game.queue.qsize() == 1 and sub_t.queue.qsize() == 1
    for i in range(2000):
        bus.publish({"type": "move", "game_id": "g1", "tournament_id": "t1", "ply": i})
    assert sub_game.queue.qsize() <= 1000  # bounded; never blocks the publisher
    sub_game.close()
    sub_t.close()
    assert not bus._subscribers


def test_live_game_rest_and_websocket(client):
    bus = client.bus
    # Start a game: only game_start and two moves so far.
    bus.publish({"type": "game_start", "game_id": "lg", "tournament_id": "apitest", "track": "main",
                 "opening_id": "standard", "black": "x", "white": "y", "board": Position.initial().to_rows(),
                 "to_move": "B", "opening": []})
    pos = Position.initial()
    for ply, mv in enumerate(["d3", "c5"], 1):
        from gamemaster.engine import parse_square
        color = pos.to_move
        pos = pos.play(parse_square(mv))
        bus.publish({"type": "move", "game_id": "lg", "tournament_id": "apitest", "ply": ply, "color": color,
                     "move": mv, "flips": [], "board": pos.to_rows(), "elapsed_ms": 1, "debug": None})

    live = client.get("/api/live").json()
    assert [g["game_id"] for g in live] == ["lg"] and live[0]["plies"] == 2
    assert client.get("/api/tournaments/apitest").json()["live"][0]["game_id"] == "lg"
    rec = client.get("/api/games/lg").json()
    assert rec["status"] == "live" and len(rec["plies"]) == 2 and rec["opening_plies"] == []

    with client.websocket_connect("/ws/games/lg") as ws:
        first = ws.receive_json()
        assert first["type"] == "snapshot" and len(first["game"]["plies"]) == 2
        bus.publish({"type": "game_over", "game_id": "lg", "tournament_id": "apitest", "result": "B",
                     "score": {"B": 4, "W": 1}, "termination": "normal", "infraction": None})
        over = ws.receive_json()
        assert over["type"] == "game_over" and over["result"] == "B"

    with client.websocket_connect("/ws") as ws:
        first = ws.receive_json()
        assert first["type"] == "live" and first["games"][0]["status"] == "finished"


def test_unknown_live_game_websocket_gets_no_snapshot(client):
    with client.websocket_connect("/ws/games/not-started") as ws:
        client.bus.publish({"type": "game_start", "game_id": "not-started", "board": Position.initial().to_rows(),
                            "to_move": "B", "black": "a", "white": "b"})
        assert ws.receive_json()["type"] == "game_start"
