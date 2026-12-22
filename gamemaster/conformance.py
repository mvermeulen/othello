"""Conformance suite: does a player follow Player Protocol v1 and the rules?

Used as the gate before a player may enter a tournament (DESIGN.md §2, §8),
and as the self-test LLM authors run while developing.

Usage: arena conformance <player dir | player.py | http://host:port> [--json]
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .engine import Position, parse_square
from .match import NORMAL, MatchConfig, play_game
from .players.base import MalformedResponse, Player
from .players.baselines import RandomPlayer

POSITIONS_FILE = Path(__file__).resolve().parents[1] / "conformance" / "positions-v1.json"


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class Report:
    player: str
    info: dict[str, Any] | None = None
    checks: list[Check] = field(default_factory=list)
    latency_ms: dict[str, float] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(c.passed for c in self.checks)

    def add(self, name: str, passed: bool, detail: str = "") -> Check:
        check = Check(name, passed, detail)
        self.checks.append(check)
        return check

    def to_dict(self) -> dict[str, Any]:
        return {"player": self.player, "passed": self.passed, "info": self.info,
                "latency_ms": self.latency_ms, "checks": [asdict(c) for c in self.checks]}

    def text(self) -> str:
        lines = [f"Conformance report for {self.player}"]
        for c in self.checks:
            mark = "PASS" if c.passed else "FAIL"
            lines.append(f"  [{mark}] {c.name}" + (f": {c.detail}" if c.detail else ""))
        if self.latency_ms:
            lat = ", ".join(f"{k}={v:.0f}" for k, v in self.latency_ms.items())
            lines.append(f"  latency (ms): {lat}")
        failed = sum(not c.passed for c in self.checks)
        lines.append("RESULT: " + ("PASS" if self.passed else f"FAIL ({failed} of {len(self.checks)} checks failed)"))
        return "\n".join(lines)


def load_positions(path: Path = POSITIONS_FILE) -> list[dict[str, Any]]:
    return json.loads(path.read_text())["positions"]


def make_request(entry: dict[str, Any], time_per_move_ms: int, assisted: bool = False,
                 game_id: str | None = None) -> dict[str, Any]:
    pos = Position.from_rows(entry["board"], entry["to_move"])
    request = {
        "protocol": 1,
        "game_id": game_id or f"conformance-{entry['id']}",
        "board": entry["board"],
        "to_move": entry["to_move"],
        "move_number": len(entry.get("history") or []) + 1,
        "history": entry.get("history") or [],
        "time_per_move_ms": time_per_move_ms,
    }
    if assisted:
        request["legal_moves"] = pos.legal_move_names()
    return request


async def _ask(player: Player, request: dict[str, Any], limit_ms: int) -> tuple[str | None, str, float]:
    """Return (move or None, problem description, elapsed ms)."""
    start = time.perf_counter()
    try:
        raw = await asyncio.wait_for(player.move(request), timeout=limit_ms / 1000)
    except asyncio.TimeoutError:
        return None, f"timeout (> {limit_ms} ms)", (time.perf_counter() - start) * 1000
    except MalformedResponse as e:
        return None, f"{e} {str(e.raw)[:200]!r}", (time.perf_counter() - start) * 1000
    except Exception as e:
        return None, f"{type(e).__name__}: {e}", (time.perf_counter() - start) * 1000
    elapsed = (time.perf_counter() - start) * 1000
    if not isinstance(raw, dict) or not isinstance(raw.get("move"), str):
        return None, f'response is not {{"move": "<square>"}}: {str(raw)[:200]!r}', elapsed
    pos = Position.from_rows(request["board"], request["to_move"])
    try:
        index = parse_square(raw["move"].strip())
    except ValueError:
        return None, f"not a square: {raw['move']!r}", elapsed
    if not pos.is_legal(index):
        return None, f"illegal move {raw['move']!r} (legal: {', '.join(pos.legal_move_names())})", elapsed
    return raw["move"], "", elapsed


async def run_conformance(player: Player, time_per_move_ms: int = 5000, games: bool = True) -> Report:
    """Run the full suite against an unstarted player; always stops the player."""
    report = Report(player=player.name)
    latencies: list[float] = []

    # 1. Startup and /health ------------------------------------------------
    try:
        await player.start()
    except Exception as e:
        report.add("startup and /health", False, str(e))
        return report
    report.add("startup and /health", True)
    report.player = player.name

    try:
        # 2. /info ----------------------------------------------------------
        try:
            info = await player.info()
            report.info = info
            ok = isinstance(info, dict) and isinstance(info.get("name"), str) and info.get("protocol") == 1
            report.add("/info", ok, "" if ok else f'expected {{"name": str, "protocol": 1, ...}}, got {info!r}'[:300])
        except Exception as e:
            report.add("/info", False, f"{type(e).__name__}: {e}")

        positions = load_positions()

        # 3. Every conformance position, main track (no legal_moves) ---------
        by_category: dict[str, list[str]] = {}
        for entry in positions:
            move, problem, ms = await _ask(player, make_request(entry, time_per_move_ms), time_per_move_ms)
            latencies.append(ms)
            if move is None:
                by_category.setdefault(entry["category"], []).append(f"{entry['id']}: {problem}")
        categories = sorted({e["category"] for e in positions})
        for cat in categories:
            failures = by_category.get(cat, [])
            total = sum(e["category"] == cat for e in positions)
            report.add(f"positions [{cat}] ({total - len(failures)}/{total} legal)", not failures,
                       "; ".join(failures[:3]) + (" ..." if len(failures) > 3 else ""))

        # 4. Assisted-track request (legal_moves present) --------------------
        start_entry = positions[0]
        move, problem, ms = await _ask(player, make_request(start_entry, time_per_move_ms, assisted=True),
                                       time_per_move_ms)
        report.add("accepts legal_moves field (assisted track)", move is not None, problem)

        # 5. Unknown extra fields are ignored (forward compatibility) ----------
        req = make_request(start_entry, time_per_move_ms)
        req["future_field"] = {"anything": [1, 2, 3]}
        move, problem, ms = await _ask(player, req, time_per_move_ms)
        report.add("ignores unknown request fields", move is not None, problem)

        # 6. Concurrent requests for different games --------------------------
        sample = [e for e in positions if e["category"] == "midgame"][:6]
        results = await asyncio.gather(*[
            _ask(player, make_request(e, time_per_move_ms, game_id=f"concurrent-{i}"), time_per_move_ms)
            for i, e in enumerate(sample)
        ])
        problems = [f"{e['id']}: {p}" for e, (m, p, _) in zip(sample, results) if m is None]
        report.add("handles concurrent requests", not problems, "; ".join(problems[:3]))

        # 7. Full games against the random baseline, both colours --------------
        if games:
            for assisted in (False, True):
                for color in ("B", "W"):
                    opp = RandomPlayer(seed=1 + 2 * assisted + (color == "W"), name="random")
                    black, white = (player, opp) if color == "B" else (opp, player)
                    config = MatchConfig(time_per_move_ms=time_per_move_ms, assisted=assisted)
                    rec = await play_game(black, white, config=config, game_id=f"conformance-game-{color}")
                    latencies.extend(p.elapsed_ms for p in rec.plies
                                     if p.color == color and p.elapsed_ms is not None)
                    track = "assisted" if assisted else "main"
                    name = f"full game vs random as {'black' if color == 'B' else 'white'} ({track} track)"
                    if rec.termination == NORMAL:
                        report.add(name, True, f"result {rec.result}, {rec.score['B']}-{rec.score['W']}")
                    else:
                        report.add(name, False, f"{rec.termination}: {rec.infraction['detail']}")
    finally:
        await player.stop()

    if latencies:
        s = sorted(latencies)
        report.latency_ms = {"median": statistics.median(s), "p95": s[int(0.95 * (len(s) - 1))], "max": s[-1]}
    return report
