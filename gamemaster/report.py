"""Tournament report shared by the CLI and the web API."""

from __future__ import annotations

from typing import Any

from .ratings import cross_table, group_summary, standings
from .storage import Storage


def standings_report(storage: Storage, tournament_id: str) -> dict[str, Any]:
    t = storage.get_tournament(tournament_id)
    if t is None:
        raise KeyError(tournament_id)
    players = storage.players(tournament_id)
    groups = {p["name"]: p["model_group"] for p in players}
    anchor = t["config"].get("anchor", "random")
    tracks = []
    for track in storage.tracks(tournament_id):
        games = storage.games(tournament_id, track)
        table = standings(games, groups, anchor=anchor)
        order = [s.player for s in table]
        tracks.append({
            "track": track,
            "games": len(games),
            "standings": [s.to_dict() for s in table],
            "groups": group_summary(table),
            "cross_table": {"players": order, "cells": cross_table(games, order)},
        })
    return {
        "tournament": {k: t[k] for k in ("id", "name", "status", "created_at", "finished_at")},
        "anchor": anchor,
        "players": [{k: p[k] for k in ("name", "kind", "model_group", "eligible", "sha256", "info")}
                    | {"conformance_passed": (p["conformance"] or {}).get("passed")} for p in players],
        "tracks": tracks,
    }
