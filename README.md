# Othello LLM Arena

A central game master for comparing local LLMs on how well they can **write a program that plays Othello**.
The design is in [docs/DESIGN.md](docs/DESIGN.md).

## How it works

1. **Generation.** Each model gets the same prompt, the player spec
   ([docs/PLAYER_SPEC.md](docs/PLAYER_SPEC.md)) and a starter template, and writes `player.py`
   with [opencode](https://opencode.ai) on a local Ollama model. It works in an offline
   bubblewrap sandbox, has 60 minutes, and can run a conformance self-test; if the final file
   fails, it gets the report back up to 3 times. Every generation starts from scratch, and each
   model gets 3 independent generations, reported as best and median.
2. **Checks.** The finished player must pass the conformance suite (77 positions, protocol,
   timing and full games). Passing players then play 60 s of trial games against `random` and
   `positional`, as a quick strength measurement that the model never sees.
3. **Tournament.** Players play a round robin against each other and a ladder of reference
   players, from 9 openings with both colours. Each player runs in a fresh, locked-down Docker
   container per game with no network, gets 5 s per move, and forfeits the game on any
   infraction (illegal move, crash, timeout). Ratings are Bradley–Terry on the Elo scale with
   `random` fixed at 0.

Results depend a little on the machine, because of the 5 s move limit. The game master unloads
Ollama models before a tournament (a loaded model slows the CPU) and pins each game's
containers to its own full-speed core (DESIGN.md D22).

## Results so far

Each run is archived under `results/` with the generated report, every player, the inputs the
models saw, trial games, the tournaments, and a NOTES.md with the findings. Ratings are on the
same scale in both runs: `positional`, `minimax2`, `minimax4` and `reference` landed within
16 points of their run-1 ratings.

### Run 2: 22 models, 3B to 40B

The second run (2026-12-22 to 2026-12-25) used 22 local models, 3 generations each (muse-glimmer:30b
was stopped after one). It ran on the same AMD Ryzen AI 7 350 processor, but in a machine with
about 31 GB of memory for the GPU, so models up to 40B fit (`configs/models-niwot.yaml`). It is
archived in [results/2026-12-22-ollama-22models](results/2026-12-22-ollama-22models/); see its
[NOTES.md](results/2026-12-22-ollama-22models/NOTES.md). 31 of 64 generations passed, and
those 31 played the full tournament
([llm-niwot-v1](results/2026-12-22-ollama-22models/tournaments/llm-niwot-v1/standings.txt):
37 players, 11,988 games).

- **inkling-2-mini (26B MoE) gen-2 won with 904**, 270 points above `minimax4` (634). It lost
  25 of 648 games and beat every reference player in every game. Behind it came
  gemma4:26b gen-3 (773), inkling gen-3 (731) and flint-1.1:40b gen-2 (648). These four are
  above `minimax4`, and 13 LLM players are above `minimax2` (474).
- **The fast MoE models did best.** 22 of the 31 passes came from mixture-of-experts models with
  about 3B active parameters (14–31 tok/s here). gemma4:31b was the most consistent model
  (3 of 3, rated 468–615).
- **Nothing below 9B passed.** The small models again couldn't drive the agent's tools, and slow
  dense models (qwen3.8:27b, mimo-v2.6, ornith-1.5:9b, muse-glimmer) lost their hour to
  single responses that hit opencode's 30-minute limit.
- **Generations vary more than models:** gpt-oss:20b went from 594 to 21, and gemma4:26b from 773
  to 20. Five passing players barely search (three just return the first legal move), three
  have colour bugs, and one maximizes its opponent's score. The conformance check measures legality and timing, not play.
- All 144 infractions were timeouts. Replayed once, 136 timed out again. Most come from two
  deterministic bugs: a search with no depth limit after a pass, and a clock read only about
  every 20 s.

### Run 1: 9 models, 3B to 12B

The first run (2026-12-22, 9 local models from 3B to 12B, 3 generations each, on an AMD Ryzen AI 7
350 machine with 14 GB of shared memory) is archived in [results/2026-12-22-ollama-9models](results/2026-12-22-ollama-9models/):
the generated report, every player, the tournaments, trial games and
[NOTES.md](results/2026-12-22-ollama-9models/NOTES.md) with the findings.

- Only **gemma4:12b** produced working players reliably (3 of 3). The best of them rated **394**,
  between the `positional` (300) and `minimax2` (473) baselines; one had a colour bug that made it
  the strongest player in the field as Black and weak as White.
- **qwen3.5** (4B and 9B) used the tools well but never got the move rules right in 60 minutes.
- **mimo-v2.6** and **ornith-1.5** stalled in endless responses with their packaged settings; with
  `presence_penalty` 1.5 and an output cap, ornith produced one passing player, which plays at the
  level of `random` because its search always crashes.
- phi4-mini, llama3.2:3b and qwen2.5-coder (3B and 7B) couldn't drive the agent's
  tools at all.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

Tournaments run each player in Docker (`docker` group membership required). The player base image
is built automatically on first use from `docker/player-base/`.

Generation needs Ollama, opencode (`~/.opencode/bin/opencode` or on PATH) and bubblewrap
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
.venv/bin/arena tournament archive ID NAME              # add a finished tournament to results/NAME
.venv/bin/arena docker cleanup                           # remove leftover player containers (--all: every one)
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

Point the tournament configs' `glob:` at `results/NAME/players/*/gen-*` first. The two runs so
far are archived in [results/2026-12-22-ollama-9models](results/2026-12-22-ollama-9models/) and
[results/2026-12-22-ollama-22models](results/2026-12-22-ollama-22models/) (see their NOTES.md).

**A machine-specific registry.** A registry can set `output_dir`, so its players never mix with
`players/generated/`. Pass the registry to each step. Run 2 did it this way:

```bash
.venv/bin/arena generate --registry configs/models-niwot.yaml          # players go to players/generated-niwot/
.venv/bin/arena generate --registry configs/models-niwot.yaml --report
.venv/bin/arena archive NAME --registry configs/models-niwot.yaml      # archives that output_dir, with that registry as input
.venv/bin/arena tournament run configs/llm-niwot-tournament.yaml --serve
```

The tournament checks players with the conformance suite before it starts, up to `concurrency` at a
time. A resumed tournament keeps each player's stored verdict as long as its code is unchanged,
so the field can't change part-way through.

## Reference players

The tournaments include a fixed ladder of known strengths, so every LLM-written player
gets a rating on the same scale (Bradley–Terry on the Elo scale, with `random` fixed at 0).
They're built in (`gamemaster/players/baselines.py`) and run in-process, except `reference`.

| Player | How it plays | Typical rating |
|---|---|---|
| `random` | A uniformly random legal move. Seeded from the game and move number, so games replay exactly. | 0 (anchor) |
| `greedy` | The move that flips the most discs. Ties go to the lowest square. | −52 / 23 |
| `positional` | One ply deep: the best static square-weight score after the move. The weights favour corners (+100) and punish the squares diagonally next to them (−50) and beside them (−20). | 300 / 284 |
| `minimax2`, `minimax4` | Fixed-depth (2 or 4 ply) alpha-beta negamax. It scores square weights plus 5 × the difference in mobility, handles passes, and scores finished games exactly by disc count. | 473, 644 / 474, 634 |
| `minimax6` | The same at depth 6. It's available for `arena play` but left out of the tournament configs, because it's slow. | – |
| `antigravity` | Iterative-deepening PVS bitboard engine (`gamemaster/players/antigravity.py`) with precomputed edge and diagonal pattern tables, provable disc stability, concave/safe mobility, frontier and potential mobility, conservative Multi-ProbCut, an exact endgame solver, and strict wall-clock time management. | – |
| `reference` | `players/reference/player.py`: a complete standard-library HTTP player, one ply deep, using square weights plus the number of discs flipped. It plays through the same HTTP and Docker path as the generated players (group `human`), so it also checks that pipeline end to end. | 251 / 259 |

The ratings are from the two runs' full tournaments, run 1 / run 2 ([llm-v1-passed](results/2026-12-22-ollama-9models/tournaments/llm-v1-passed/standings.txt) with 10 players, [llm-niwot-v1](results/2026-12-22-ollama-22models/tournaments/llm-niwot-v1/standings.txt) with 37; main track, all 9 openings). They shift with the rest of the field: in earlier test runs `greedy` rated 0–70, `positional` 250–300 and `minimax4` up to 745.

## Layout

| Path | What it is |
|---|---|
| `gamemaster/engine/` | Bitboard rules engine: the single source of truth |
| `gamemaster/players/` | Player interface and baseline players (random, greedy, positional, minimax2/4/6) |
| `gamemaster/players/http.py` | HTTP adapter (`HttpPlayer`) and local launcher (`SubprocessPlayer`) |
| `gamemaster/players/docker.py` | Docker launcher: one locked-down container per player per game; cleanup only touches its own run's containers |
| `gamemaster/match.py` | Match runner and referee: auto-pass, time limit, forfeits, events, game record |
| `gamemaster/conformance.py` | Conformance suite runner |
| `gamemaster/trial.py` | Trial games: a timed strength check against `random` and `positional` (D23) |
| `gamemaster/tournament.py` | Config loading, parallel conformance gate (verdicts kept on resume), round-robin schedule, parallel resumable runs |
| `gamemaster/cpus.py` | Picks the full-speed cores and pins player containers to them (D22) |
| `gamemaster/storage.py` | SQLite (`data/arena.db`) plus one JSON record per game (`data/games/`) |
| `gamemaster/ratings.py`, `report.py` | Standings, Bradley–Terry ratings (Elo scale, random = 0), best/median per model, cross-table |
| `gamemaster/tournament_archive.py` | `arena tournament archive`: a finished tournament into a run archive |
| `gamemaster/api/`, `gamemaster/viewer/` | FastAPI server (REST and WebSockets) and the web viewer |
| `gamemaster/generation/` | Generation harness: model registry (with optional `output_dir`), bubblewrap sandbox, opencode runner, prompt, and `archive.py` (`arena archive [--registry]`) |
| `gamemaster/cli.py` | The `arena` command |
| `conformance/`, `openings/` | Versioned conformance positions and opening set, with their generators |
| `templates/python-player/` | Starter template given to the models |
| `players/reference/` | Complete standard-library reference player |
| `players/generated/` | Working folder of the current generation run; `arena archive` moves it out, leaving it empty |
| `results/<run>/` | Archived runs: report, players, tournaments, trial games and notes (committed, scrubbed of host details) |
| `data/` | Local and git-ignored: database, game records, and raw generation logs under `data/runs/<run>/` |
| `configs/models.yaml`, `models-rerun.yaml` | Model registry (override per machine in `configs/models.local.yaml`), and the mimo/ornith rerun with recommended settings |
| `configs/models-niwot.yaml`, `llm-niwot-*.yaml` | Run 2: a registry for a machine with more GPU memory (own `output_dir`) and its tournaments |
| `configs/llm-*.yaml` | LLM tournaments: preview and full, over all archived players or only those that passed |
| `configs/smoke.yaml`, `tournament.example.yaml` | Small test tournament and an annotated example config |
| `docker/player-base/` | Shared player runtime image (Python 3.14, pinned digest) |
| `tests/` | Engine (perft and a naive cross-check), match runner, baselines, HTTP and Docker players, conformance, tournaments, API, generation harness, archives, trial games, CPU pinning |
