import asyncio
from typing import Any

import pytest

from gamemaster.engine import BLACK, WHITE, IllegalMove, Position, parse_square
from gamemaster.match import (
    CRASH,
    ILLEGAL_MOVE,
    MALFORMED,
    NORMAL,
    TIMEOUT,
    MatchConfig,
    apply_opening,
    play_game,
)
from gamemaster.players.base import Player
from gamemaster.players.baselines import GreedyPlayer, RandomPlayer


def run(coro):
    return asyncio.run(coro)


class Scripted(Player):
    """Plays the first legal move, unless told to misbehave on a given call."""

    def __init__(self, name="scripted", bad_on_call=None, bad=None):
        self.name = name
        self.calls = 0
        self.requests: list[dict] = []
        self.bad_on_call = bad_on_call
        self.bad = bad  # a callable(request) -> response or raises

    async def move(self, request: dict[str, Any]) -> Any:
        self.calls += 1
        self.requests.append(request)
        if self.bad_on_call is not None and self.calls >= self.bad_on_call:
            result = self.bad(request)
            if asyncio.iscoroutine(result):
                result = await result
            return result
        pos = Position.from_rows(request["board"], request["to_move"])
        return {"move": pos.legal_move_names()[0]}


def check_record_consistency(rec):
    """Replaying the record from the opening must reproduce every board."""
    pos, _ = apply_opening(rec.opening)
    for ply in rec.plies:
        assert ply.color == pos.to_move
        pos = pos.pass_turn() if ply.move == "pass" else pos.play(parse_square(ply.move))
        assert ply.board == pos.to_rows()
    assert rec.final_board == pos.to_rows()
    return pos


def test_random_vs_random_completes():
    for seed in range(10):
        rec = run(play_game(RandomPlayer(seed=seed, name="r1"), RandomPlayer(seed=seed + 100, name="r2")))
        assert rec.termination == NORMAL
        assert rec.infraction is None
        final = check_record_consistency(rec)
        assert final.is_game_over()
        assert rec.score == final.count()
        expected = final.winner() or "draw"
        assert rec.result == expected


def test_main_track_does_not_send_legal_moves():
    a, b = Scripted("a"), Scripted("b")
    rec = run(play_game(a, b))
    assert rec.track == "main"
    assert all("legal_moves" not in r for r in a.requests + b.requests)
    req = a.requests[0]
    assert req["protocol"] == 1
    assert req["to_move"] == BLACK
    assert req["move_number"] == 1
    assert req["history"] == []
    assert req["time_per_move_ms"] == 5000
    assert len(req["board"]) == 8


def test_assisted_track_sends_legal_moves():
    a, b = Scripted("a"), Scripted("b")
    rec = run(play_game(a, b, config=MatchConfig(assisted=True)))
    assert rec.track == "assisted"
    assert a.requests[0]["legal_moves"] == ["d3", "c4", "f5", "e6"]
    for r in a.requests + b.requests:
        pos = Position.from_rows(r["board"], r["to_move"])
        assert r["legal_moves"] == pos.legal_move_names()


def test_opening_is_applied():
    a, b = Scripted("a"), Scripted("b")
    rec = run(play_game(a, b, opening=["f5", "d6"]))
    assert rec.opening == ["f5", "d6"]
    assert a.requests[0]["history"] == ["f5", "d6"]
    assert a.requests[0]["move_number"] == 3
    check_record_consistency(rec)


def test_bad_opening_rejected():
    with pytest.raises(IllegalMove):
        apply_opening(["a1"])


def _assert_forfeit(rec, loser, reason):
    winner = WHITE if loser == BLACK else BLACK
    assert rec.termination == reason
    assert rec.result == winner
    assert rec.infraction["color"] == loser
    assert rec.infraction["reason"] == reason
    # Winner is credited with all empty squares.
    final = Position.from_rows(rec.final_board, BLACK)
    assert rec.score[loser] == final.count()[loser]
    assert rec.score[winner] == final.count()[winner] + final.empties()
    assert rec.score[BLACK] + rec.score[WHITE] == 64


def test_illegal_move_forfeits():
    bad = Scripted("bad", bad_on_call=3, bad=lambda r: {"move": "a1"})
    rec = run(play_game(Scripted("good"), bad))
    _assert_forfeit(rec, WHITE, ILLEGAL_MOVE)
    assert "a1" in rec.infraction["detail"]


def test_non_square_is_illegal():
    bad = Scripted("bad", bad_on_call=1, bad=lambda r: {"move": "pass"})
    rec = run(play_game(bad, Scripted("good")))
    _assert_forfeit(rec, BLACK, ILLEGAL_MOVE)


def test_malformed_response_retried_once_then_forfeits():
    bad = Scripted("bad", bad_on_call=1, bad=lambda r: {"mv": "d3"})
    rec = run(play_game(bad, Scripted("good")))
    _assert_forfeit(rec, BLACK, MALFORMED)
    assert bad.calls == 2  # original request + one retry


def test_malformed_then_recovers():
    state = {"n": 0}

    def flaky(request):
        state["n"] += 1
        if state["n"] == 1:
            return "not json object"
        pos = Position.from_rows(request["board"], request["to_move"])
        return {"move": pos.legal_move_names()[0]}

    rec = run(play_game(Scripted("flaky", bad_on_call=1, bad=flaky), Scripted("good")))
    assert rec.termination == NORMAL


def test_timeout_forfeits():
    async def slow(request):
        await asyncio.sleep(1)
        return {"move": "d3"}

    bad = Scripted("slow", bad_on_call=1, bad=slow)
    rec = run(play_game(bad, Scripted("good"), config=MatchConfig(time_per_move_ms=50)))
    _assert_forfeit(rec, BLACK, TIMEOUT)


def test_crash_forfeits():
    def boom(request):
        raise RuntimeError("segfault-ish")

    bad = Scripted("crashy", bad_on_call=2, bad=boom)
    rec = run(play_game(Scripted("good"), bad))
    _assert_forfeit(rec, WHITE, CRASH)
    assert "segfault-ish" in rec.infraction["detail"]


def test_auto_pass_does_not_call_player():
    # An opening after which White must pass at some point would be fiddly;
    # instead check over many random games that the player is never asked
    # to move in a position with no legal moves.
    class Checking(RandomPlayer):
        def choose(self, position, request):
            assert position.has_move()
            return super().choose(position, request)

    saw_pass = False
    for seed in range(60):
        rec = run(play_game(Checking(seed=seed, name="c1"), Checking(seed=seed + 7, name="c2")))
        assert rec.termination == NORMAL
        saw_pass |= any(p.move == "pass" for p in rec.plies)
        for p in rec.plies:
            if p.move == "pass":
                assert p.elapsed_ms is None
    assert saw_pass, "expected at least one forced pass across 60 random games"


def test_events_emitted():
    events = []
    rec = run(play_game(GreedyPlayer(), RandomPlayer(seed=3), on_event=events.append))
    assert events[0]["type"] == "game_start"
    assert events[-1]["type"] == "game_over"
    moves = [e for e in events if e["type"] == "move"]
    assert len(moves) == len(rec.plies)
    assert events[-1]["result"] == rec.result


def test_async_event_callback():
    seen = []

    async def cb(event):
        seen.append(event["type"])

    run(play_game(Scripted("a"), Scripted("b"), on_event=cb))
    assert seen[0] == "game_start" and seen[-1] == "game_over"
