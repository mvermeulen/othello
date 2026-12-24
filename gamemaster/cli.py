"""Command-line interface: ``arena <command>``.

Commands:
  arena players                         list the built-in baseline players
  arena play BLACK WHITE [options]      play one game and print the result
  arena conformance PLAYER [--json]     run the conformance suite against a player
  arena tournament run CONFIG [--fresh] [--serve]
                                        run (or resume) a tournament from a YAML config,
                                        optionally with the live web viewer
  arena tournament list                 list stored tournaments
  arena tournament standings ID         standings, ratings and cross-table
  arena serve [--port 8000]             web viewer for stored results
  arena models discover | check         compare installed Ollama models with configs/models.yaml
  arena generate [--model SLUG] ...     local models write players with opencode (phase 5)
  arena generate --report               summary of all generations so far
  arena docker cleanup                  remove leftover player containers

PLAYER / BLACK / WHITE may be a baseline name, an http:// URL of a running
player, or a directory containing player.py (started as a subprocess).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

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


def _generation_running() -> bool:
    """True if an `arena generate` process is running on this machine."""
    return _arena_running(b"generate")


def _tournament_running() -> bool:
    """True if an `arena tournament run` process is running on this machine."""
    return _arena_running(b"tournament", b"run")


def _arena_running(*words: bytes) -> bool:
    me = os.getpid()
    for d in Path("/proc").glob("[0-9]*"):
        if int(d.name) == me:
            continue
        try:
            argv = (d / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if any(a.endswith(b"arena") for a in argv) and all(w in argv for w in words):
            return True
    return False


def _quiet_ollama() -> None:
    """Unload Ollama models before a tournament (DESIGN.md D22).

    A loaded model keeps the integrated GPU and some CPU busy and shares the power
    budget with the CPU, which slows the players' 5 s moves. A model is never
    unloaded while `arena generate` may be using it.
    """
    if _generation_running():
        print("warning: `arena generate` is running; Ollama models are left loaded, and players will run "
              "slower than in a quiet tournament (timeouts and search depth are affected)", file=sys.stderr)
        return
    try:
        from .generation.models import Ollama, load_registry
        ollama = Ollama(load_registry().ollama_url)
        loaded = ollama.running()
    except Exception:
        return  # Ollama not installed or not running: nothing to unload
    for model in loaded:
        print(f"unloading Ollama model {model} before the tournament")
        try:
            ollama.unload(model)
        except Exception as e:
            print(f"warning: could not unload {model}: {e}", file=sys.stderr)


def _cmd_tournament_run(args: argparse.Namespace) -> int:
    from .storage import Storage
    from .tournament import load_config, run_tournament

    config = load_config(args.config)
    storage = Storage(args.data)
    if not args.keep_ollama:
        _quiet_ollama()
    try:
        if args.serve:
            asyncio.run(_run_with_viewer(config, storage, args))
        else:
            asyncio.run(run_tournament(config, storage, fresh=args.fresh,
                                       watch_delay_ms=args.watch_delay_ms))
    except KeyboardInterrupt:
        print("interrupted; run the same command again to resume", file=sys.stderr)
        return 130
    print()
    _print_standings(storage, config.id)
    return 0


async def _run_with_viewer(config, storage, args) -> None:
    """Run a tournament and the viewer in one event loop, so games can be watched live."""
    import uvicorn

    from .api.bus import EventBus
    from .api.server import create_app
    from .tournament import run_tournament

    bus = EventBus()
    server = uvicorn.Server(uvicorn.Config(create_app(storage, bus), host=args.host, port=args.port,
                                           log_level="warning", timeout_graceful_shutdown=3))
    server_task = asyncio.create_task(server.serve())
    await asyncio.sleep(0.5)
    if server_task.done():
        server_task.result()  # surface startup errors (e.g. port in use)
    print(f"viewer: http://{args.host}:{args.port}/#/t/{config.id}")
    tournament_task = asyncio.create_task(
        run_tournament(config, storage, fresh=args.fresh, on_event=bus.publish,
                       watch_delay_ms=args.watch_delay_ms))
    done, _ = await asyncio.wait({server_task, tournament_task}, return_when=asyncio.FIRST_COMPLETED)
    if tournament_task in done:
        tournament_task.result()
        print(f"tournament finished; viewer still running at http://{args.host}:{args.port}/ (Ctrl-C to quit)")
        await server_task
    else:  # the server stopped (Ctrl-C): stop the tournament too
        tournament_task.cancel()
        try:
            await tournament_task
        except asyncio.CancelledError:
            pass
        raise KeyboardInterrupt


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .api.server import create_app
    from .storage import Storage

    print(f"viewer: http://{args.host}:{args.port}/")
    uvicorn.run(create_app(Storage(args.data)), host=args.host, port=args.port, log_level="warning",
                timeout_graceful_shutdown=3)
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
    from .report import standings_report

    try:
        rep = standings_report(storage, tournament_id)
    except KeyError:
        raise ValueError(f"no tournament {tournament_id!r}") from None
    anchor = rep["anchor"]
    print(f"Tournament {tournament_id} ({rep['tournament']['status']})")
    ineligible = [p["name"] for p in rep["players"] if not p["eligible"]]
    if ineligible:
        print(f"Failed conformance (not playing): {', '.join(ineligible)}")
    for tr in rep["tracks"]:
        table = tr["standings"]
        print(f"\nTrack: {tr['track']}   ({tr['games']} games; rating = Bradley-Terry on the Elo scale, {anchor} = 0)")
        width = max(len(s["player"]) for s in table)
        print(f"  {'#':>2}  {'player':<{width}}  {'rating':>7}  {'games':>5}  {'W-D-L':>11}  {'pts':>6}  "
              f"{'discs':>6}  infractions")
        for i, s in enumerate(table, 1):
            inf = ", ".join(f"{k}={v}" for k, v in sorted(s["infractions"].items())) or "-"
            rating = f"{s['rating']:7.0f}" if s["rating"] is not None else "      -"
            wdl = f"{s['wins']}-{s['draws']}-{s['losses']}"
            print(f"  {i:>2}  {s['player']:<{width}}  {rating}  {s['games']:>5}  "
                  f"{wdl:>11}  {s['points']:>6.1f}  {s['avg_disc_diff']:>+6.1f}  {inf}")
        if tr["groups"]:
            print("\n  by model group (best / median rating):")
            for g in tr["groups"]:
                print(f"    {g['group']:<24} players={g['players']}  best={g['best_rating']} ({g['best']})  "
                      f"median={g['median_rating']}")
        order, cells = tr["cross_table"]["players"], tr["cross_table"]["cells"]
        if len(order) <= 16:
            print("\n  cross-table (row vs column, W-D-L):")
            cw = max([7] + [len(c) for row in cells for c in row])
            print("  " + " " * (width + 2) + "".join(f"{i + 1:>{cw + 1}}" for i in range(len(order))))
            for name, row in zip(order, cells):
                print(f"  {name:<{width}}  " + "".join(f"{c:>{cw + 1}}" for c in row))


def _cmd_tournament_standings(args: argparse.Namespace) -> int:
    from .storage import Storage

    _print_standings(Storage(args.data), args.id)
    return 0


def _cmd_tournament_archive(args: argparse.Namespace) -> int:
    from .storage import Storage
    from .tournament_archive import export_tournament

    dest = export_tournament(Storage(args.data), args.id, args.run)
    print(f"archived to {dest}")
    return 0


def _cmd_docker_cleanup(args: argparse.Namespace) -> int:
    from .players.docker import cleanup_containers

    n = asyncio.run(cleanup_containers("all" if args.all else "mine"))
    print(f"removed {n} container(s)")
    return 0


def _cmd_models(args: argparse.Namespace) -> int:
    from .generation.models import Ollama, load_registry

    reg = load_registry(args.registry)
    try:
        installed = Ollama(reg.ollama_url).installed()
    except Exception as e:
        raise ValueError(f"cannot reach Ollama at {reg.ollama_url}: {e}") from None
    listed = {m.id: m for m in reg.models}
    if args.models_command == "discover":
        print(f"Installed in Ollama ({reg.ollama_url}); * = in the registry ({', '.join(reg.sources)})")
        for name, info in sorted(installed.items()):
            mark = "*" if name in listed else " "
            size = info.get("size", 0) / 1e9
            slug = f"  slug={listed[name].slug}" if name in listed else ""
            print(f"  {mark} {name:<36} {size:5.1f} GB{slug}")
        return 0
    missing = [m for m in reg.models if m.id not in installed]
    for m in reg.models:
        print(f"  {'ok     ' if m.id in installed else 'MISSING'} {m.slug:<20} {m.id}")
    if missing:
        print(f"{len(missing)} registry model(s) not installed; `arena generate` will skip them "
              f"(install with: ollama pull <model>)")
    return 1 if missing else 0


def _cmd_generate(args: argparse.Namespace) -> int:
    from .generation.harness import GenerationSettings, generate, load_reports
    from .generation.models import load_registry
    from .generation.sandbox import bwrap_available

    reg = load_registry(args.registry)
    if args.report:
        _print_generation_report(load_reports(reg.output_dir))
        return 0
    if not bwrap_available():
        raise ValueError("bubblewrap (bwrap) is required for the generation sandbox: sudo apt install bubblewrap")
    models = [reg.find(k) for k in args.model] if args.model else reg.models
    count = args.generations or reg.generations_per_model
    gens = [args.gen] if args.gen else list(range(1, count + 1))
    settings = GenerationSettings(
        timeout_min=args.timeout_min if args.timeout_min is not None else reg.generation_timeout_min,
        feedback_turns=args.feedback_turns if args.feedback_turns is not None else reg.feedback_turns,
        force=args.force, trial_s=args.trial_s,
        output_root=reg.output_dir)
    print(f"generating {len(models)} model(s) x {len(gens)} generation(s), "
          f"{settings.timeout_min:g} min each, up to {settings.feedback_turns} feedback turn(s)")
    try:
        asyncio.run(generate(reg, settings, models, gens))
    except KeyboardInterrupt:
        print("interrupted; finished generations are kept, run again to continue", file=sys.stderr)
        return 130
    print()
    _print_generation_report(load_reports(reg.output_dir))
    return 0


def _cmd_archive(args: argparse.Namespace) -> int:
    from .generation.archive import archive
    from .generation.models import ROOT, load_registry

    if not args.keep and _generation_running():
        raise ValueError("a generation run is still going; archive it when it has finished (or use --keep)")
    reg_path = Path(args.registry) if args.registry else None
    out_root = load_registry(reg_path).output_dir if reg_path else None
    dest = archive(args.name, clear=not args.keep,
                   **({"output_root": out_root, "registries": [reg_path]} if reg_path else {}))
    print(f"archived to {dest}")
    if not args.keep:
        shown = out_root.relative_to(ROOT) if out_root else "players/generated"
        print(f"raw logs moved to data/runs/{args.name}/; {shown}/ is empty for the next run")
    return 0


def _trial_settings(args: argparse.Namespace):
    from .trial import TrialSettings

    return TrialSettings(budget_s=args.budget, time_per_move_ms=args.time_ms,
                         opponents=tuple(o.strip() for o in args.opponents.split(",") if o.strip()))


def _cmd_trial(args: argparse.Namespace) -> int:
    from .trial import trial_players

    if _generation_running() or _tournament_running():
        print("warning: a generation or tournament is running; trial timings will be slower",
              file=sys.stderr)
    def name(p: Path) -> str:
        d = p.resolve() if p.is_dir() else p.resolve().parent
        return f"{d.parent.name}/{d.name}"

    entries = [(name(Path(p)), Path(p)) for p in args.player]
    results = asyncio.run(trial_players(entries, _trial_settings(args), docker=args.docker,
                                        concurrency=args.concurrency))
    if args.json:
        print(json.dumps(results, indent=2))
    return 0


def _cmd_trial_archive(args: argparse.Namespace) -> int:
    from .generation.archive import RESULTS_ROOT
    from .trial import trial_archive

    if _generation_running() or _tournament_running():
        raise ValueError("a generation or tournament is running; trial it when that has finished")
    run_dir = RESULTS_ROOT / args.run
    if not run_dir.is_dir():
        raise ValueError(f"no archived run {run_dir}")
    out = trial_archive(run_dir, _trial_settings(args), docker=not args.subprocess,
                        concurrency=args.concurrency)
    print(f"wrote {out}, trials.json and trials.csv")
    return 0


def _print_generation_report(reports: list[dict]) -> None:
    if not reports:
        print("no generations yet")
        return
    print(f"{'model':<20} {'gen':>3}  {'status':<22} {'min':>5}  {'runs':>4}  {'selftests':>9}  "
          f"{'out tokens':>10}  {'lines':>5}  failed checks")
    for r in sorted(reports, key=lambda r: (r.get("slug", ""), r.get("generation", 0))):
        failed = "; ".join((r.get("final_check") or {}).get("failed_checks", [])[:3])
        tokens = (r.get("totals") or {}).get("tokens", {}).get("output", "")
        wall = r.get("wall_s")
        print(f"{r.get('slug', ''):<20} {r.get('generation', ''):>3}  {r.get('status', ''):<22} "
              f"{(wall or 0) / 60:5.1f}  {r.get('opencode_runs', ''):>4}  {r.get('selftest_calls', ''):>9}  "
              f"{tokens:>10}  {r.get('player_lines') or '':>5}  {failed}")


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
    p.add_argument("--serve", action="store_true", help="serve the live web viewer while the tournament runs")
    p.add_argument("--host", default="127.0.0.1", help="viewer host (default 127.0.0.1)")
    p.add_argument("--port", type=int, default=8000, help="viewer port (default 8000)")
    p.add_argument("--watch-delay-ms", type=int, default=0,
                   help="pause after each move so games can be followed (not counted against players)")
    p.add_argument("--keep-ollama", action="store_true",
                   help="do not unload Ollama models first (they slow the players down)")
    p.set_defaults(func=_cmd_tournament_run)
    p = tsub.add_parser("list", help="list stored tournaments")
    p.add_argument("--data", default="data")
    p.set_defaults(func=_cmd_tournament_list)
    p = tsub.add_parser("standings", help="show standings for a tournament")
    p.add_argument("id")
    p.add_argument("--data", default="data")
    p.set_defaults(func=_cmd_tournament_standings)
    p = tsub.add_parser("archive", help="add a finished tournament to an archived run (results/RUN)")
    p.add_argument("id")
    p.add_argument("run", help="archived run under results/, e.g. 2026-12-22-ollama-9models")
    p.add_argument("--data", default="data")
    p.set_defaults(func=_cmd_tournament_archive)

    p = sub.add_parser("serve", help="serve the web viewer for stored results")
    p.add_argument("--data", default="data")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=_cmd_serve)

    m = sub.add_parser("models", help="compare installed Ollama models with the registry")
    msub = m.add_subparsers(dest="models_command", required=True)
    for name, text in (("discover", "list installed models; mark those in the registry"),
                       ("check", "list registry models that are not installed")):
        p = msub.add_parser(name, help=text)
        p.add_argument("--registry", default=None, help="registry file (default configs/models.yaml)")
        p.set_defaults(func=_cmd_models)

    p = sub.add_parser("generate", help="have local models write players with opencode")
    p.add_argument("--model", action="append", help="model slug or id (repeatable; default: all in registry)")
    p.add_argument("--generations", type=int, default=None, help="generations per model (default from registry)")
    p.add_argument("--gen", type=int, default=None, help="run only this generation number")
    p.add_argument("--timeout-min", type=float, default=None, help="time budget per generation (default 60)")
    p.add_argument("--feedback-turns", type=int, default=None, help="self-test feedback turns (default 3)")
    p.add_argument("--force", action="store_true", help="redo generations that already exist")
    p.add_argument("--trial-s", type=float, default=60,
                   help="trial games per passing player after each model, in seconds (0 = off)")
    p.add_argument("--report", action="store_true", help="only print the summary of existing generations")
    p.add_argument("--registry", default=None, help="registry file (default configs/models.yaml)")
    p.set_defaults(func=_cmd_generate)

    def trial_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--budget", type=float, default=60, help="seconds of games per player (default 60)")
        p.add_argument("--opponents", default="random,positional",
                       help="comma-separated baselines (default random,positional)")
        p.add_argument("--time-ms", type=int, default=5000, help="per-move time limit (default 5000)")
        p.add_argument("--concurrency", type=int, default=4, help="players trialled at once (default 4)")

    p = sub.add_parser("trial", help="trial games: play baselines for a fixed time and report the record")
    p.add_argument("player", nargs="+", help="player directory or player.py")
    trial_options(p)
    p.add_argument("--docker", action="store_true", help="run in the tournament container, pinned to a fast core")
    p.add_argument("--json", action="store_true", help="print the full results as JSON")
    p.set_defaults(func=_cmd_trial)

    p = sub.add_parser("trial-archive", help="trial every player of an archived run (results/RUN)")
    p.add_argument("run", help="archived run under results/, e.g. 2026-12-22-ollama-9models")
    trial_options(p)
    p.add_argument("--subprocess", action="store_true", help="run players as local processes instead of Docker")
    p.set_defaults(func=_cmd_trial_archive)

    p = sub.add_parser("archive", help="archive a finished generation run to results/NAME and clear it")
    p.add_argument("name", help="folder name under results/, e.g. 2026-12-22-ollama")
    p.add_argument("--keep", action="store_true",
                   help="only write results/NAME; leave players/generated and data/generation in place")
    p.add_argument("--registry", default=None,
                   help="archive the run of this registry (its output_dir, e.g. configs/models-niwot.yaml); "
                        "default: players/generated with every configs/models*.yaml as inputs")
    p.set_defaults(func=_cmd_archive)

    d = sub.add_parser("docker", help="Docker helpers")
    dsub = d.add_subparsers(dest="docker_command", required=True)
    p = dsub.add_parser("cleanup", help="remove leftover player containers")
    p.add_argument("--all", action="store_true",
                   help="also remove containers of tournaments that are still running")
    p.set_defaults(func=_cmd_docker_cleanup)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, KeyError, PlayerUnavailable) as e:
        print(f"arena: error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
