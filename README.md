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

Generation (phase 5) needs Ollama, opencode (`~/.opencode/bin/opencode` or on PATH) and bubblewrap
(`bwrap`). Each model works in a sandbox with no network except Ollama, and sees only its workspace.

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
.venv/bin/arena models discover                          # installed Ollama models vs configs/models.yaml
.venv/bin/arena generate --model gemma4-12b --gen 1      # one model writes one player (up to 60 min)
.venv/bin/arena generate                                 # every registry model x 3 generations
.venv/bin/arena generate --report                        # status, time, tokens per generation
.venv/bin/arena trial players/reference --docker         # 60 s of games vs random and positional
.venv/bin/pytest                                         # run the tests
```

Players are written against [docs/PLAYER_SPEC.md](docs/PLAYER_SPEC.md), starting from
`templates/python-player/player.py`. `players/reference/` is a complete example.

## Running the LLM comparison

```bash
.venv/bin/arena models check                                   # all registry models installed?
.venv/bin/arena generate                                       # 9 models x 3 players, up to 60 min each (overnight);
                                                               # passing players also get 60 s of trial games
.venv/bin/arena generate --report                              # which generations produced working players
.venv/bin/arena archive NAME                                   # move the run to results/NAME (scrubbed, with a report)
.venv/bin/arena trial-archive NAME                             # trial games for every archived player
.venv/bin/arena tournament run configs/llm-preview.yaml --serve     # quick look (standard start only)
.venv/bin/arena tournament run configs/llm-tournament.yaml --serve  # final result: 9 openings x 2 colours (resumable)
.venv/bin/arena tournament archive llm-v1 NAME                 # add the tournament to results/NAME
```

Point the tournament configs' `glob:` at `results/NAME/players/*/gen-*` first. The first run is
archived in [results/2026-12-22-ollama-9models](results/2026-12-22-ollama-9models/) (see its
NOTES.md).

## Reference players

The tournaments include a fixed ladder of known strengths, so every LLM-written player
gets a rating on the same scale (Bradley–Terry on the Elo scale, with `random` fixed at 0).
They're built in (`gamemaster/players/baselines.py`) and run in-process, except `reference`.

| Player | How it plays | Typical rating |
|---|---|---|
| `random` | A uniformly random legal move. Seeded from the game and move number, so games replay exactly. | 0 (anchor) |
| `greedy` | The move that flips the most discs. Ties go to the lowest square. | about 0–70 |
| `positional` | One ply deep: the best static square-weight score after the move. The weights favour corners (+100) and punish the squares diagonally next to them (−50) and beside them (−20). | about 250–300 |
| `minimax2`, `minimax4` | Fixed-depth (2 or 4 ply) alpha-beta negamax. It scores square weights plus 5 × the difference in mobility, handles passes, and scores finished games exactly by disc count. | about 450–530, 625–745 |
| `minimax6` | The same at depth 6. It's available for `arena play` but left out of the tournament configs, because it's slow. | – |
| `reference` | `players/reference/player.py`: a complete standard-library HTTP player, one ply deep, using square weights plus the number of discs flipped. It plays through the same HTTP and Docker path as the generated players (group `human`), so it also checks that pipeline end to end. | about 285 |

The ratings come from test runs on the main track over all 9 openings; they shift a little with the rest of the field.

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
| `docker/player-base/` | Shared player runtime image (Python 3.14, pinned digest) |
| `gamemaster/api/` | FastAPI server (REST and WebSockets) and the live event bus |
| `gamemaster/viewer/` | Web viewer (static HTML/CSS/JS) |
| `gamemaster/generation/` | Generation harness: model registry, bubblewrap sandboxes, opencode runner, prompt |
| `configs/models.yaml` | Model registry (override per machine in `configs/models.local.yaml`) |
| `players/generated/` | Players written by the models, each with `generation.json` metrics |
| `gamemaster/cli.py` | The `arena` command |
| `tests/` | Engine (perft and a cross-check against a naive reference), match runner, baselines, HTTP players, conformance |
