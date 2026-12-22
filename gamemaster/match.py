"""Match runner: plays one game between two players and referees it.

Responsibilities (DESIGN.md §4–§5):
* auto-pass when the side to move has no legal move (the player is not called)
* build Player Protocol v1 requests; ``legal_moves`` only in the assisted track (D1)
* enforce the per-move time limit (D5: 5 s by default)
* forfeit immediately on an illegal move, timeout, malformed response or crash (D7)
* emit an event after every ply, and return a self-contained game record
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable

from .engine import BLACK, PASS, WHITE, IllegalMove, Position, opponent, parse_square, square_name
from .players.base import MalformedResponse, Player

PROTOCOL_VERSION = 1

# Termination reasons
NORMAL = "normal"
ILLEGAL_MOVE = "illegal_move"
TIMEOUT = "timeout"
MALFORMED = "malformed_response"
CRASH = "crash"
INFRACTIONS = (ILLEGAL_MOVE, TIMEOUT, MALFORMED, CRASH)

EventCallback = Callable[[dict[str, Any]], Awaitable[None] | None]


@dataclass
class MatchConfig:
    time_per_move_ms: int = 5000
    assisted: bool = False  # include legal_moves in requests (assisted track, D1)
    malformed_retries: int = 1  # DESIGN.md §4: malformed responses are retried once


@dataclass
class Ply:
    ply: int
    color: str
    move: str  # algebraic square, or "pass"
    flips: list[str]
    board: list[str]  # board after the ply
    elapsed_ms: int | None = None  # None for automatic passes
    debug: Any = None


@dataclass
class GameRecord:
    game_id: str
    black: str
    white: str
    opening: list[str]
    track: str
    time_per_move_ms: int
    plies: list[Ply] = field(default_factory=list)
    result: str | None = None  # "B", "W" or "draw"
    score: dict[str, int] = field(default_factory=dict)
    termination: str = NORMAL
    infraction: dict[str, Any] | None = None  # who committed it, and details
    final_board: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _Forfeit(Exception):
    def __init__(self, reason: str, detail: str, raw: Any = None):
        super().__init__(detail)
        self.reason, self.detail, self.raw = reason, detail, raw


def apply_opening(moves: list[str], start: Position | None = None) -> tuple[Position, list[str]]:
    """Apply an opening line to the start position, inserting forced passes if needed."""
    pos = start or Position.initial()
    history: list[str] = []
    for mv in moves:
        if pos.must_pass():
            pos = pos.pass_turn()
            history.append(PASS)
        pos = pos.play(parse_square(mv))  # raises IllegalMove if the opening is bad
        history.append(mv.lower())
    return pos, history


def _parse_response(raw: Any, position: Position) -> tuple[int, Any]:
    if not isinstance(raw, dict) or not isinstance(raw.get("move"), str):
        raise _Forfeit(MALFORMED, 'response must be a JSON object with a string "move"', raw)
    text = raw["move"].strip()
    try:
        index = parse_square(text)
    except ValueError:
        raise _Forfeit(ILLEGAL_MOVE, f"not a square: {text!r}", raw) from None
    if not position.is_legal(index):
        raise _Forfeit(ILLEGAL_MOVE, f"{text} is not a legal move", raw)
    return index, raw.get("debug")


async def _emit(callback: EventCallback | None, event: dict[str, Any]) -> None:
    if callback is not None:
        result = callback(event)
        if asyncio.iscoroutine(result):
            await result


async def play_game(
    black: Player,
    white: Player,
    config: MatchConfig | None = None,
    opening: list[str] | None = None,
    game_id: str | None = None,
    on_event: EventCallback | None = None,
) -> GameRecord:
    config = config or MatchConfig()
    players = {BLACK: black, WHITE: white}
    position, history = apply_opening(opening or [])
    record = GameRecord(
        game_id=game_id or uuid.uuid4().hex[:12],
        black=black.name,
        white=white.name,
        opening=list(history),
        track="assisted" if config.assisted else "main",
        time_per_move_ms=config.time_per_move_ms,
    )
    await _emit(on_event, {"type": "game_start", "game_id": record.game_id, "black": black.name,
                           "white": white.name, "board": position.to_rows(), "to_move": position.to_move,
                           "opening": list(history), "track": record.track,
                           "time_per_move_ms": config.time_per_move_ms})

    loser: str | None = None
    while not position.is_game_over():
        color = position.to_move
        if position.must_pass():
            position = position.pass_turn()
            history.append(PASS)
            ply = Ply(len(history), color, PASS, [], position.to_rows())
            record.plies.append(ply)
            await _emit(on_event, {"type": "move", "game_id": record.game_id, **asdict(ply)})
            continue

        request: dict[str, Any] = {
            "protocol": PROTOCOL_VERSION,
            "game_id": record.game_id,
            "board": position.to_rows(),
            "to_move": color,
            "move_number": len(history) + 1,
            "history": list(history),
            "time_per_move_ms": config.time_per_move_ms,
        }
        if config.assisted:
            request["legal_moves"] = position.legal_move_names()

        try:
            index, debug, elapsed_ms = await _request_move(players[color], request, position, config)
        except _Forfeit as f:
            loser = color
            record.termination = f.reason
            record.infraction = {"color": color, "player": players[color].name, "reason": f.reason,
                                 "detail": f.detail, "response": _safe_repr(f.raw),
                                 "move_number": len(history) + 1}
            break

        flipped = [square_name(i) for i in position.flips(index)]
        position = position.play(index)
        history.append(square_name(index))
        ply = Ply(len(history), color, square_name(index), flipped, position.to_rows(), elapsed_ms, debug)
        record.plies.append(ply)
        await _emit(on_event, {"type": "move", "game_id": record.game_id, **asdict(ply)})

    record.final_board = position.to_rows()
    count = position.count()
    if loser is None:
        winner = position.winner()
        record.result = winner or "draw"
        record.score = count
    else:
        # Forfeit: the winner is credited with every empty square (DESIGN.md §4).
        winner = opponent(loser)
        record.result = winner
        record.score = {loser: count[loser], winner: count[winner] + position.empties()}

    message = {"game_id": record.game_id, "result": record.result, "score": record.score,
               "termination": record.termination}
    for p in (black, white):
        try:
            await p.game_over(message)
        except Exception:  # informational only; never affects the result
            pass
    await _emit(on_event, {"type": "game_over", **message, "infraction": record.infraction})
    return record


async def _request_move(player: Player, request: dict[str, Any], position: Position,
                        config: MatchConfig) -> tuple[int, Any, int]:
    """Ask ``player`` for a move, enforcing the time limit, retrying malformed responses."""
    attempts = 1 + config.malformed_retries
    for attempt in range(attempts):
        start = time.perf_counter()
        try:
            try:
                raw = await asyncio.wait_for(player.move(request), timeout=config.time_per_move_ms / 1000)
            except asyncio.TimeoutError:
                raise _Forfeit(TIMEOUT, f"no move within {config.time_per_move_ms} ms") from None
            except MalformedResponse as e:
                raise _Forfeit(MALFORMED, str(e), e.raw) from None
            except IllegalMove as e:
                raise _Forfeit(ILLEGAL_MOVE, str(e)) from None
            except Exception as e:  # player crashed, connection refused, ...
                raise _Forfeit(CRASH, f"{type(e).__name__}: {e}") from None
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            index, debug = _parse_response(raw, position)
            return index, debug, elapsed_ms
        except _Forfeit as f:
            if f.reason == MALFORMED and attempt + 1 < attempts:
                continue
            raise
    raise AssertionError("unreachable")


def _safe_repr(raw: Any, limit: int = 500) -> str | None:
    if raw is None:
        return None
    text = repr(raw)
    return text if len(text) <= limit else text[:limit] + "..."
