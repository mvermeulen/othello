"""Player interface used by the match runner.

A player receives the same JSON-shaped request that Player Protocol v1
sends over HTTP (DESIGN.md §4) and returns the same JSON-shaped response.
In-process baselines and HTTP adapters (phase 2) therefore behave the same
from the match runner's point of view.
"""

from __future__ import annotations

import abc
import asyncio
from typing import Any

from ..engine import Position


class MalformedResponse(Exception):
    """The player answered, but not with a usable response (HTTP error status,
    non-JSON body, ...). The match runner retries once, then forfeits (D7)."""

    def __init__(self, detail: str, raw: Any = None):
        super().__init__(detail)
        self.raw = raw


class Player(abc.ABC):
    """Anything that can answer ``POST /move``."""

    name: str = "player"

    async def info(self) -> dict[str, Any]:
        return {"name": self.name, "version": "1.0", "author_model": None, "protocol": 1}

    async def start(self) -> None:
        """Get ready to play (start a process, wait for /health, ...)."""

    async def stop(self) -> None:
        """Release resources."""

    async def game_over(self, message: dict[str, Any]) -> None:
        """Informational notification at the end of a game."""

    @abc.abstractmethod
    async def move(self, request: dict[str, Any]) -> Any:
        """Return the response body for a ``/move`` request (normally ``{"move": "d3"}``)."""


class LocalPlayer(Player):
    """A trusted in-process player implemented as a synchronous function.

    The work runs in a worker thread so that the match runner's timeout can
    still fire while a slow search is in progress.
    """

    @abc.abstractmethod
    def choose(self, position: Position, request: dict[str, Any]) -> str:
        """Return the chosen move in algebraic notation."""

    async def move(self, request: dict[str, Any]) -> dict[str, Any]:
        position = Position.from_rows(request["board"], request["to_move"])
        move = await asyncio.to_thread(self.choose, position, request)
        return {"move": move}
