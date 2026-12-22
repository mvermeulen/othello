"""Command-line interface: ``arena <command>``.

Commands:
  arena players                         list the built-in baseline players
  arena play BLACK WHITE [options]      play one game and print the result
  arena conformance PLAYER [--json]     run the conformance suite against a player
  arena tournament run CONFIG [--fresh] run (or resume) a tournament from a YAML config
  arena tournament list                 list stored tournaments
  arena tournament standings ID         standings, ratings and cross-table
  arena docker cleanup                  remove leftover player containers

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


def _cmd_tournament_run(args: argparse.Namespace) -> int:
    from .storage import Storage
    from .tournament import load_config, run_tournament

    config = load_config(args.config)
    storage = Storage(args.data)
    try:
        asyncio.run(run_tournament(config, storage, fresh=args.fresh))
    except KeyboardInterrupt:
        print("interrupted; run the same command again to resume", file=sys.stderr)
        return 130
    print()
    _print_standings(storage, config.id)
    return 0


def _cmd_tournament_list(args: argparse.Namespace) -> int:
    from .storage import Storage

    rows = Storage(args.data).list_tournaments()
    if not rows:
        print("no tournaments")
    for r in rows:
        print(f"{r['id']:<30} {r['status']:<12} {r['games']:>6} games")
    return 0


def _print_standings(storage, tournament_id: str) -> None:
    from .ratings import cross_table, group_summary, standings

    t = storage.get_tournament(tournament_id)
    if t is None:
        raise ValueError(f"no tournament {tournament_id!r}")
    players = storage.players(tournament_id)
    groups = {p["name"]: p["model_group"] for p in players}
    anchor = t["config"].get("anchor", "random")
    ineligible = [p["name"] for p in players if not p["eligible"]]
    print(f"Tournament {tournament_id} ({t['status']})")
    if ineligible:
        print(f"Failed conformance (not playing): {', '.join(ineligible)}")
    for track in storage.tracks(tournament_id):
        games = storage.games(tournament_id, track)
        table = standings(games, groups, anchor=anchor)
        print(f"\nTrack: {track}   ({len(games)} games; rating = Bradley-Terry on the Elo scale, {anchor} = 0)")
        width = max(len(s.player) for s in table)
        print(f"  {'#':>2}  {'player':<{width}}  {'rating':>7}  {'games':>5}  {'W-D-L':>11}  {'pts':>6}  "
              f"{'discs':>6}  infractions")
        for i, s in enumerate(table, 1):
            inf = ", ".join(f"{k}={v}" for k, v in sorted(s.infractions.items())) or "-"
            rating = f"{s.rating:7.0f}" if s.rating is not None else "      -"
            print(f"  {i:>2}  {s.player:<{width}}  {rating}  {s.games:>5}  "
                  f"{f'{s.wins}-{s.draws}-{s.losses}':>11}  {s.points:>6.1f}  {s.avg_disc_diff:>+6.1f}  {inf}")
        summary = group_summary(table)
        if summary:
            print("\n  by model group (best / median rating):")
            for g in summary:
                print(f"    {g['group']:<24} players={g['players']}  best={g['best_rating']} ({g['best']})  "
                      f"median={g['median_rating']}")
        order = [s.player for s in table]
        if len(order) <= 16:
            print("\n  cross-table (row vs column, W-D-L):")
            cells = cross_table(games, order)
            cw = max([7] + [len(c) for row in cells for c in row])
            print("  " + " " * (width + 2) + "".join(f"{i + 1:>{cw + 1}}" for i in range(len(order))))
            for i, (name, row) in enumerate(zip(order, cells), 1):
                print(f"  {name:<{width}}  " + "".join(f"{c:>{cw + 1}}" for c in row))


def _cmd_tournament_standings(args: argparse.Namespace) -> int:
    from .storage import Storage

    _print_standings(Storage(args.data), args.id)
    return 0


def _cmd_docker_cleanup(args: argparse.Namespace) -> int:
    from .players.docker import cleanup_containers

    n = asyncio.run(cleanup_containers())
    print(f"removed {n} container(s)")
    return 0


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

    t = sub.add_parser("tournament", help="run tournaments and show results")
    tsub = t.add_subparsers(dest="tournament_command", required=True)
    p = tsub.add_parser("run", help="run or resume a tournament from a YAML config")
    p.add_argument("config")
    p.add_argument("--fresh", action="store_true", help="discard stored results for this tournament first")
    p.add_argument("--data", default="data", help="data directory (default: data)")
    p.set_defaults(func=_cmd_tournament_run)
    p = tsub.add_parser("list", help="list stored tournaments")
    p.add_argument("--data", default="data")
    p.set_defaults(func=_cmd_tournament_list)
    p = tsub.add_parser("standings", help="show standings for a tournament")
    p.add_argument("id")
    p.add_argument("--data", default="data")
    p.set_defaults(func=_cmd_tournament_standings)

    d = sub.add_parser("docker", help="Docker helpers")
    dsub = d.add_subparsers(dest="docker_command", required=True)
    p = dsub.add_parser("cleanup", help="remove leftover player containers")
    p.set_defaults(func=_cmd_docker_cleanup)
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
