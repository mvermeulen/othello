"""In-process event bus for live games (DESIGN.md §7).

The match runner's events (game_start, move, game_over) are published here,
tagged with tournament/track/opening. The bus keeps a snapshot of every live
game, so a viewer that connects mid-game gets the full game so far before
the live events.

Subscribers are asyncio queues. A slow subscriber never blocks a game: when
its queue is full, the oldest event is dropped and the subscriber is told to
resynchronise.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

QUEUE_SIZE = 1000


class Subscription:
    def __init__(self, bus: "EventBus", game_id: str | None, tournament_id: str | None):
        self.bus = bus
        self.game_id = game_id
        self.tournament_id = tournament_id
        self.queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=QUEUE_SIZE)

    def wants(self, event: dict[str, Any]) -> bool:
        if self.game_id is not None and event.get("game_id") != self.game_id:
            return False
        if self.tournament_id is not None and event.get("tournament_id") != self.tournament_id:
            return False
        return True

    def offer(self, event: dict[str, Any]) -> None:
        if not self.wants(event):
            return
        try:
            self.queue.put_nowait(event)
        except asyncio.QueueFull:
            try:
                self.queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
            self.queue.put_nowait({"type": "resync"})

    async def get(self) -> dict[str, Any]:
        return await self.queue.get()

    def close(self) -> None:
        self.bus._subscribers.discard(self)


class EventBus:
    def __init__(self, keep_finished_s: float = 30.0):
        self._subscribers: set[Subscription] = set()
        self.live: dict[str, dict[str, Any]] = {}  # game_id -> snapshot
        self.keep_finished_s = keep_finished_s

    def subscribe(self, game_id: str | None = None, tournament_id: str | None = None) -> Subscription:
        sub = Subscription(self, game_id, tournament_id)
        self._subscribers.add(sub)
        return sub

    def live_games(self, tournament_id: str | None = None) -> list[dict[str, Any]]:
        self._expire()
        out = []
        for snap in self.live.values():
            if tournament_id is None or snap.get("tournament_id") == tournament_id:
                out.append({k: v for k, v in snap.items() if k != "plies"} | {"plies": len(snap["plies"])})
        return out

    def snapshot(self, game_id: str) -> dict[str, Any] | None:
        self._expire()
        return self.live.get(game_id)

    def publish(self, event: dict[str, Any]) -> None:
        self._update_snapshot(event)
        for sub in list(self._subscribers):
            sub.offer(event)

    # ------------------------------------------------------------------
    def _update_snapshot(self, event: dict[str, Any]) -> None:
        gid = event.get("game_id")
        if gid is None:
            return
        kind = event.get("type")
        if kind == "game_start":
            self.live[gid] = {
                "game_id": gid, "status": "live",
                **{k: event.get(k) for k in ("tournament_id", "track", "opening_id", "black", "white")},
                "start_board": event["board"], "start_to_move": event["to_move"],
                "opening": event.get("opening", []), "plies": [], "board": event["board"],
                "started_at": time.time(),
            }
        elif gid in self.live:
            snap = self.live[gid]
            if kind == "move":
                ply = {k: event.get(k) for k in ("ply", "color", "move", "flips", "board", "elapsed_ms", "debug")}
                snap["plies"].append(ply)
                snap["board"] = event["board"]
            elif kind == "game_over":
                snap.update(status="finished", result=event.get("result"), score=event.get("score"),
                            termination=event.get("termination"), infraction=event.get("infraction"),
                            finished_at=time.time())

    def _expire(self) -> None:
        now = time.time()
        for gid in [g for g, s in self.live.items()
                    if s["status"] == "finished" and now - s.get("finished_at", now) > self.keep_finished_s]:
            del self.live[gid]
