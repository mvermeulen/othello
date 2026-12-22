# Othello LLM Arena

A central game master for comparing local LLMs on how well they can **write a program that plays Othello**.
The design is in [docs/DESIGN.md](docs/DESIGN.md).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

Tournaments run each player in Docker (`docker` group membership required). The player base image
is built automatically on first use from `docker/player-base/`.

## Usage

```bash
.venv/bin/arena players                                  # list baseline players
.venv/bin/arena play random minimax4                     # play one game, print the final board
.venv/bin/arena play greedy positional --show            # print the board after every ply
.venv/bin/arena play random greedy --seed 7 --opening f5,d6 --assisted --json
.venv/bin/arena play players/reference minimax2          # an HTTP player (started as a subprocess)
.venv/bin/arena conformance players/reference            # conformance self-test (gate for tournaments)
.venv/bin/arena tournament run configs/smoke.yaml         # small tournament (Docker), resumable
.venv/bin/arena tournament standings smoke               # standings, ratings, cross-table
.venv/bin/arena tournament list
.venv/bin/arena serve                                    # web viewer for stored results: http://127.0.0.1:8000/
.venv/bin/arena tournament run configs/smoke.yaml --fresh --serve --watch-delay-ms 200   # watch games live
.venv/bin/pytest                                         # run the tests
```

Players are written against [docs/PLAYER_SPEC.md](docs/PLAYER_SPEC.md), starting from
`templates/python-player/player.py`. `players/reference/` is a complete example.

## Layout

| Path | What it is |
|---|---|
| `gamemaster/engine/` | Bitboard rules engine: the single source of truth |
| `gamemaster/players/` | Player interface and baseline players (random, greedy, positional, minimax2/4/6) |
| `gamemaster/match.py` | Match runner and referee: auto-pass, time limit, forfeits, events, game record |
| `gamemaster/players/http.py` | HTTP adapter (`HttpPlayer`) and local launcher (`SubprocessPlayer`) |
| `gamemaster/conformance.py` | Conformance suite runner |
| `conformance/` | Versioned conformance positions and their generator |
| `templates/python-player/` | Starter template given to the LLMs |
| `players/reference/` | Complete standard-library reference player |
| `gamemaster/players/docker.py` | Docker launcher: one locked-down container per player per game |
| `gamemaster/tournament.py` | Config loading, conformance gate, round-robin schedule, parallel resumable runs |
| `gamemaster/storage.py` | SQLite (`data/arena.db`) plus one JSON record per game (`data/games/`) |
| `gamemaster/ratings.py` | Standings, Bradley–Terry ratings (Elo scale, random = 0), best/median per model, cross-table |
| `openings/` | Versioned opening set and its generator |
| `configs/` | Tournament configs (`smoke.yaml`, `tournament.example.yaml`) |
| `docker/player-base/` | Shared player runtime image (Python 3.12, pinned digest) |
| `gamemaster/api/` | FastAPI server (REST and WebSockets) and the live event bus |
| `gamemaster/viewer/` | Web viewer (static HTML/CSS/JS) |
| `gamemaster/cli.py` | The `arena` command |
| `tests/` | Engine (perft and a cross-check against a naive reference), match runner, baselines, HTTP players, conformance |
