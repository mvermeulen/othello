"""Command-line interface: ``arena <command>``.

Commands:
  arena players                         list the built-in baseline players
  arena play BLACK WHITE [options]      play one game and print the result
  arena conformance PLAYER [--json]     run the conformance suite against a player

PLAYER / BLACK / WHITE may be a baseline name, an http:// URL of a running
player, or a directory containing player.py (started as a subprocess).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from .engine import Position, parse_square
from .match import MatchConfig, play_game
from .conformance import run_conformance
from .players.baselines import BASELINES
from .players.http import PlayerUnavailable
from .players.registry import make_player


def _cmd_players(args: argparse.Namespace) -> int:
    for name in BASELINES:
        print(name)
    return 0


def _cmd_play(args: argparse.Namespace) -> int:
    black = make_player(args.black, seed=args.seed)
    white = make_player(args.white, seed=None if args.seed is None else args.seed + 1)
    opening = args.opening.split(",") if args.opening else []
    config = MatchConfig(time_per_move_ms=args.time_ms, assisted=args.assisted)

    def show(event: dict) -> None:
        if event["type"] == "game_start":
            print(f"{event['black']} (B) vs {event['white']} (W)\n")
            print(Position.from_rows(event["board"], event["to_move"]).ascii(), "\n")
        elif event["type"] == "move":
            nxt = "W" if event["color"] == "B" else "B"
            pos = Position.from_rows(event["board"], nxt)
            hl = None if event["move"] == "pass" else parse_square(event["move"])
            t = "" if event["elapsed_ms"] is None else f"  ({event['elapsed_ms']} ms)"
            print(f"{event['ply']:>2}. {event['color']} {event['move']}{t}")
            print(pos.ascii(highlight=hl), "\n")

    async def run():
        await black.start()
        try:
            await white.start()
            try:
                if black.name == white.name:
                    black.name, white.name = f"{black.name}(B)", f"{white.name}(W)"
                return await play_game(black, white, config=config, opening=opening,
                                       on_event=show if args.show else None)
            finally:
                await white.stop()
        finally:
            await black.stop()

    record = asyncio.run(run())

    if args.json:
        print(json.dumps(record.to_dict(), indent=2))
        return 0
    if not args.show:
        print(f"{record.black} (B) vs {record.white} (W)   track={record.track}")
        print(Position.from_rows(record.final_board, "B").ascii())
    result = "draw" if record.result == "draw" else f"{record.result} wins"
    print(f"\nResult: {result}   B {record.score['B']} - W {record.score['W']}   "
          f"({len(record.plies)} plies, termination={record.termination})")
    if record.infraction:
        print(f"Infraction: {record.infraction}")
    return 0


def _cmd_conformance(args: argparse.Namespace) -> int:
    player = make_player(args.player)
    report = asyncio.run(run_conformance(player, time_per_move_ms=args.time_ms, games=not args.quick))
    print(json.dumps(report.to_dict(), indent=2) if args.json else report.text())
    return 0 if report.passed else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="arena", description="Othello LLM Arena game master")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("players", help="list built-in baseline players")
    p.set_defaults(func=_cmd_players)

    p = sub.add_parser("play", help="play one game between two players")
    p.add_argument("black", help="baseline name, http:// URL, or player directory")
    p.add_argument("white", help="baseline name, http:// URL, or player directory")
    p.add_argument("--seed", type=int, default=None, help="seed for random players")
    p.add_argument("--opening", default="", help="comma-separated opening moves, e.g. d3,c5")
    p.add_argument("--assisted", action="store_true", help="include legal_moves in requests")
    p.add_argument("--time-ms", type=int, default=5000, help="per-move time limit (default 5000)")
    p.add_argument("--show", action="store_true", help="print the board after every ply")
    p.add_argument("--json", action="store_true", help="print the full game record as JSON")
    p.set_defaults(func=_cmd_play)

    p = sub.add_parser("conformance", help="run the conformance suite against a player")
    p.add_argument("player", help="player directory, player.py, or http:// URL")
    p.add_argument("--time-ms", type=int, default=5000, help="per-move time limit (default 5000)")
    p.add_argument("--quick", action="store_true", help="skip the full games")
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    p.set_defaults(func=_cmd_conformance)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, PlayerUnavailable) as e:
        print(f"arena: error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
