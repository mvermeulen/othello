"""Resolve a player spec string to a Player.

A spec is one of:
  * a baseline name: ``random``, ``greedy``, ``minimax4``, ...
  * a URL of a running player: ``http://127.0.0.1:8080``
  * a path to a player directory (containing player.py) or to a .py file,
    which is started as a local subprocess
"""

from __future__ import annotations

from pathlib import Path

from .base import Player
from .baselines import BASELINES, make_baseline
from .http import HttpPlayer, SubprocessPlayer


def make_player(spec: str, seed: int | None = None, name: str | None = None) -> Player:
    if spec in BASELINES:
        player = make_baseline(spec, seed=seed)
        if name:
            player.name = name
        return player
    if spec.startswith(("http://", "https://")):
        return HttpPlayer(spec, name=name)
    path = Path(spec)
    if path.is_dir() and (path / "player.py").is_file() or path.is_file() and path.suffix == ".py":
        return SubprocessPlayer(path, name=name)
    raise ValueError(f"unknown player {spec!r}: expected one of {', '.join(BASELINES)}, "
                     "an http:// URL, or a directory containing player.py")
