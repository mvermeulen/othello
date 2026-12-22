"""Player interface used by the match runner.

A player receives the same JSON-shaped request that Player Protocol v1
sends over HTTP (DESIGN.md §4) and returns the same JSON-shaped response.
In-process baselines and HTTP adapters (phase 2) therefore behave the same
from the match runner's point of view.
"""

from __future__ import annotations

import abc
import asyncio
import concurrent.futures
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


_EXECUTOR: concurrent.futures.Executor | None = None


def use_process_pool(workers: int | None = None) -> concurrent.futures.Executor:
    """Run every LocalPlayer's search in a shared process pool from now on.

    Tournaments do this so that baseline searches don't compete with the
    game master (and with each other) for the GIL when games run in parallel.
    """
    global _EXECUTOR
    if _EXECUTOR is None:
        _EXECUTOR = concurrent.futures.ProcessPoolExecutor(max_workers=workers)
    return _EXECUTOR


def shutdown_process_pool() -> None:
    global _EXECUTOR
    if _EXECUTOR is not None:
        _EXECUTOR.shutdown(cancel_futures=True)
        _EXECUTOR = None


def _choose_in_worker(player: "LocalPlayer", request: dict[str, Any]) -> str:
    return player.choose(Position.from_rows(request["board"], request["to_move"]), request)


class LocalPlayer(Player):
    """A trusted in-process player implemented as a synchronous function.

    ``choose`` must be a pure function of the request (no state carried
    between calls), because it may run in a separate worker process. The work
    runs in a worker thread, or in the process pool once
    ``use_process_pool()`` has been called, so the match runner's timeout can
    still fire while a slow search is in progress.
    """

    @abc.abstractmethod
    def choose(self, position: Position, request: dict[str, Any]) -> str:
        """Return the chosen move in algebraic notation."""

    async def move(self, request: dict[str, Any]) -> dict[str, Any]:
        if _EXECUTOR is not None:
            loop = asyncio.get_running_loop()
            move = await loop.run_in_executor(_EXECUTOR, _choose_in_worker, self, request)
        else:
            move = await asyncio.to_thread(_choose_in_worker, self, request)
        return {"move": move}
