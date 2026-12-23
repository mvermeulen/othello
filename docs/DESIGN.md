# Othello LLM Arena — High-Level Design

**Status:** Draft v0.4. All open questions are resolved. (2026-12-21). Decisions from the first review are recorded in §0.
**Purpose:** Compare local LLMs on how well they can *write a program* that plays Othello.

---

## 0. Decisions made

| # | Decision |
|---|---|
| D1 | **Two tracks.** In the main track, requests carry no `legal_moves`, so the player must implement the rules itself. In the "assisted" track, `legal_moves` is included. |
| D2 | **Transport:** HTTP/JSON (Player Protocol v1, §4). |
| D3 | **Isolation:** Docker. Each player runs in its own container with CPU, memory and network limits. |
| D4 | **Player language:** Python only. One shared base image, with the same Python version and allowed dependencies for every player. |
| D5 | **Time control:** a per-move limit of **5 s**, with no total game clock. `time_remaining_ms` is dropped from the protocol, so each request carries only `time_per_move_ms`. |
| D6 | **Variance:** each model generates **3 independent players**, and results report both the best and the median player for each model. The count is configurable (`generations_per_model`). |
| D7 | **Infractions:** an illegal move, a timeout, a malformed response or a crash **forfeits the game immediately**. Infraction rates are reported separately. The "strike" mode is dropped. |
| D8 | **Models are config-driven:** the initial set is `qwen2.5-coder` (7B), `qwen3.5:9b` and `gemma4:12b`. Models are listed in `configs/models.yaml`, not in code (see §8.1), so other machines can run different models. |
| D9 | **Generation budget:** **60 minutes of wall-clock time** per opencode run (`generation_timeout_min` in the config). With 3 models × 3 players, a full generation pass is about 9 hours, so it runs overnight. |
| D10 | **Openings:** the standard start plus **8 balanced openings**, each played with both colours, so every pair plays 18 games. That is about 1,400 games per track with 13 players. The set is versioned in `openings/v1.json`. |
| D11 | **Player packaging (made during phase 2):** a player is **one file, `player.py`, using the Python 3.14 standard library only (3.12 until 2026-12-22; the player image and the generation checker both run 3.14)**. There is no `requirements.txt` and no allow-list. Players start from `templates/python-player/player.py`, which already handles the HTTP side. This keeps the Docker image identical for every player and the comparison about code alone. |
| D12 | **Local launcher (made during phase 2):** before Docker is in place, `SubprocessPlayer` runs `player.py` as a local process on a free port. Docker becomes the tournament launcher in phase 3; the subprocess launcher stays for conformance self-tests and development. |
| D13 | **Conformance set:** `conformance/positions-v1.json` holds 77 positions, generated deterministically by `conformance/generate.py`. It includes handcrafted trap positions for the usual rules bugs: row wrap-around in a flat array, Python negative indexes, lines with no anchor, and lines broken by a gap. |
| D14 | **Fresh containers for every game (made during phase 3):** each game starts new containers for both players and removes them afterwards, which takes about 0.5 s per container. Games are therefore fully isolated: a crash or leak can't carry into another game, and parallel games never share one container's CPU quota. Each container is labelled with the process that started it, and cleanup removes only that process's containers and those of processes that have exited, never another live run's (`arena docker cleanup --all` removes every one). Containers run on the internal Docker network `othello-players`, which has no route out; the game master reaches each container by its IP. Limits: 1 CPU, 512 MB of memory, 64 processes, read-only root filesystem, all capabilities dropped, uid 65534. The base image `othello-player-python:2` (Python 3.14, the generation checker's version; it was 3.12 in image `:1`) is pinned by digest, and its ID is recorded with each tournament. |
| D15 | **Openings v1 (made during phase 3):** `openings/generate.py` enumerates every 4-ply line, removes positions that are the same up to the 8 board symmetries (60 remain), scores each with a depth-6 alpha-beta search, and keeps the 8 closest to even (scores from −2 to +2). |
| D16 | **Resumable tournaments (made during phase 3):** game IDs are deterministic (`<tournament>.<track>.<opening>.<black>.vs.<white>`). Re-running a config skips finished games, and adding players later plays only the new pairings. Changing `time_per_move_ms`, the openings version or the retry policy is refused unless `--fresh` is given. Baselines run in a shared process pool, so they don't compete with the game master for the GIL. |
| D17 | **Viewer (made during phase 4):** a static single-page app (plain HTML, CSS and JS, no build step) served by FastAPI. It has three pages: an overview (live games and tournaments), a tournament page (leaderboard per track, model best/median, cross-table, filterable games list) and a game page (SVG board with highlighted flips and last move, replay controls, keyboard shortcuts, move list with timings, forfeit details, player `debug` output). Live viewing needs the tournament and the viewer in one process (`arena tournament run --serve`), because the event bus is in-memory. `arena serve` shows stored results, including those of a tournament running in another process (SQLite WAL). `--watch-delay-ms` paces games for watching; the delay comes after a move has been timed, so it never counts against a player. Untrusted text, such as player responses in forfeit details, is always HTML-escaped. |
| D18 | **Feedback turns (chosen by the user during phase 5):** when opencode stops and the full conformance suite still fails, the harness sends the report back to the model in the same session, **at most 3 times**, while time remains in the 60-minute budget. The number of feedback turns used is recorded as a metric. |
| D19 | **Generation sandbox (made during phase 5):** opencode and everything the model runs execute in a **bubblewrap** sandbox:<br>• no network at all, apart from a relay that exposes only Ollama's port;<br>• a read-only system;<br>• `/home`, `/run`, `/tmp` and `/opt` replaced with empty tmpfs mounts, which hides the user's files, this repository and the Docker socket;<br>• the workspace (read-write) at `/home/player`;<br>• a fresh opencode home at `/home/agent`, so the user's opencode config and sessions are never touched.<br>Inside the sandbox, `arena conformance .` is a stub that asks the harness to run the self-test. The harness runs it in a separate checker sandbox, so the model sees only the report, never the game master's source or the baselines. Testing showed this is necessary: with plain `--auto`, a model (qwen3.5) wrote outside its workspace. |
| D20 | **Untimed model loading (made during phase 5):** the harness loads each model in Ollama, and unloads the others, before the clock starts. Load time is recorded but doesn't count against the 60-minute budget. |
| D21 | **Self-test modes (made during phase 5):** `arena conformance .` inside the sandbox is fast: API, rules and positions only. `--full` adds the 4 complete games. The harness always judges a player with the full suite. |
| D22 | **Consistent player speed (made after the first generation runs):** the 5 s limit makes results depend on CPU speed, and on this machine that varies a lot. A Ryzen AI 7 350 has 4 full-speed Zen 5 cores (5.1 GHz) and 4 compact Zen 5c cores (3.5 GHz), each with 2 threads, and a model loaded on the integrated GPU shares the chip's power budget. One gemma4 player's slowest move took 3.0 s at its generation check and 5.0 to 7.3 s in a tournament while Ollama was busy. So tournaments: (1) pin both containers of a game to one full-speed physical core (one thread used, its sibling kept idle), at most one game per such core, with the game master and baselines kept off those cores (`gamemaster/cpus.py`; `docker: pin_cores: false` turns it off); (2) use the same Python minor version as the generation checker (image `:2`, Python 3.14); and (3) unload Ollama models before starting (`arena tournament run`; skipped, with a warning, while `arena generate` is running, or with `--keep-ollama`). The chosen cores and each core's maximum frequency are recorded in the tournament's environment. |
| D23 | **Trial games (made after the first tournament):** the conformance check proves moves are legal and on time, not that the search works; in the first run three of the four passing players had broken searches that kept every move legal. So each passing player also plays as many games as fit in 60 s (at most 144) against `random` (a sanity check: a working search beats it nearly every game) and `positional` (a quality bar, rated about 300), cycling through the openings with both colours, and the record is reported per opponent and per colour, so a colour-specific bug shows. The harness runs it after the model is unloaded, in the tournament container pinned to a fast core, and stores it as `trial` in `generation.json`. It is a measurement only: the model never sees it, so results stay comparable with runs before D23. Showing it to the model as part of the self-test would be a separate, labelled condition. `arena trial` and `arena trial-archive` run it by hand. |

---

## 1. Goals and non-goals

### Goals
1. Give every LLM the **same specification and the same budget**, and have it build an Othello player (via opencode).
2. Run those players against each other, and against fixed baselines, in a **central game master** that:
   - (a) tracks the state of every game and tournament
   - (b) calls each player's API for its next move
   - (c) enforces the rules (legal moves, passes, time limits, bad responses)
   - (d) scores games and ranks players
   - (e) streams games to a **web viewer** (live and replay)
3. Make results **reproducible and comparable**: fixed seeds, fixed opening positions, fixed resource limits, every game stored.

### Non-goals (for now)
- Training or fine-tuning models.
- Building a world-class Othello engine ourselves. The baselines only need to be good enough to measure against.
- Internet or multi-host deployment. Everything runs on one Linux machine.

### What is being measured
The LLM is the **author** of a player; it is not the player. During a tournament, players are ordinary programs, so the GPU is free and games are fast and deterministic. That keeps the comparison about code quality and doesn't depend on inference speed. (A "direct play" mode, where the LLM picks each move, is listed as an optional extension in §10.)

---

## 2. System overview

```
                ┌──────────────────────────────────────────────────────┐
                │                    GAME MASTER                       │
                │                                                      │
   CLI / REST ──►  Tournament     Match        Rules Engine            │
                │  Scheduler ───► Runner ────► (board, legality,       │
                │      │            │           flips, pass, end)      │
                │      │            │                                  │
                │      ▼            ▼                                  │
                │   Scoring &    Event Bus ──► Viewer API (WebSocket)  │──► Browser viewer
                │   Ratings         │                                  │
                │      │            ▼                                  │
                │      └──────► Storage (SQLite + JSON game records)   │
                └───────────────────┬──────────────────────────────────┘
                                    │ HTTP/JSON  (Player Protocol v1)
            ┌───────────────┬───────┴───────┬────────────────┐
            ▼               ▼               ▼                ▼
       ┌─────────┐    ┌─────────┐     ┌──────────┐     ┌──────────┐
       │ player: │    │ player: │     │ baseline │     │ baseline │
       │ qwen... │    │ llama...│     │ random   │     │ greedy / │
       │(docker) │    │(docker) │     │          │     │ minimax  │
       └─────────┘    └─────────┘     └──────────┘     └──────────┘
            ▲               ▲
            │ built by      │ built by
       ┌────┴───────────────┴────────────────────────┐
       │  GENERATION HARNESS (phase 2)               │
       │  opencode + Ollama model + PLAYER_SPEC.md   │
       │  → workspace → conformance tests → image    │
       └─────────────────────────────────────────────┘
```

### Components

| Component | Responsibility |
|---|---|
| **Rules engine** | A pure, deterministic Othello implementation: board representation, legal move generation, applying moves and flips, pass detection, end of game, final score. It has no I/O and is heavily unit-tested. It is the single source of truth. |
| **Player adapter** | Talks to a player over the Player Protocol. Handles timeouts, retries, malformed JSON, and process or container lifecycle. |
| **Match runner** | Plays one game: asks the side to move for a move, checks it against the rules engine, applies it, emits events, and enforces the clock and the penalty policy. |
| **Tournament scheduler** | Builds the pairings (round robin, both colors, a set of opening positions) and runs matches, optionally in parallel. |
| **Scoring & ratings** | Per-game results, tournament tables, Elo or Bradley–Terry ratings, and diagnostic metrics (§6). |
| **Storage** | SQLite holds the players, tournaments, matches and results. Each game is also stored as a self-contained JSON record for replay. |
| **Event bus + viewer API** | Publishes move events. The viewer subscribes over WebSocket for live games and fetches the JSON records for replay. |
| **Viewer** | A static web app served by the game master. It shows the live board, move list, clocks, the leaderboard and replays. |
| **Conformance suite** | A test runner that checks a player before it may enter a tournament. LLM authors can also run it themselves while they develop. |
| **Generation harness** | Phase 2. Runs opencode with a given local model against the spec, captures logs and metrics, and packages the result as a player. |

---

## 3. Othello rules and conventions (canonical)

- The board is 8×8. Columns are `a`–`h` and rows are `1`–`8`, so `a1` is the top-left square.
- The standard start position is white on `d4` and `e5`, black on `e4` and `d5`. **Black moves first.**
- A move is legal if it brackets one or more opposing discs in a straight line (horizontal, vertical or diagonal). Every bracketed line flips.
- If the side to move has no legal move, it **passes**. The game master applies the pass automatically and does not call the player.
- The game ends when neither side has a legal move. The player with more discs wins. Empty squares are not awarded to either side; the score is the raw disc count.

**Board encoding used in the API:** an array of 8 strings, each 8 characters long, using `B`, `W` and `.`. Row 0 is rank 1.

```json
["........",
 "........",
 "........",
 "...WB...",
 "...BW...",
 "........",
 "........",
 "........"]
```

---

## 4. Player Protocol v1 (the API every LLM implements)

Each player is an HTTP server listening on a port the game master assigns (passed in as the `PORT` environment variable). The protocol is stateless: every request carries the full position, so a player cannot get out of sync with the game master.

### `GET /info`
```json
{ "name": "qwen3-coder-player", "version": "1.0", "author_model": "qwen3-coder:30b", "protocol": 1 }
```

### `GET /health`
Returns `200 {"ok": true}` once the player is ready. The game master polls it at startup.

### `POST /move`
Request:
```json
{
  "protocol": 1,
  "game_id": "t12-m034",
  "board": ["........", "...", "..."],
  "to_move": "B",
  "move_number": 17,
  "history": ["d3", "c5", "pass", "..."],
  "time_per_move_ms": 5000,
  "legal_moves": ["c4", "f5"]   // OPTIONAL — present only if tournament config enables it
}
```
Response:
```json
{ "move": "c4" }
```
A player may add an optional `"debug": {...}` object, for example its evaluation or search depth. The viewer shows it but it is never used for scoring.

### `POST /game_over` (optional, informational)
```json
{ "game_id": "t12-m034", "result": "B", "score": {"B": 40, "W": 24} }
```

### Error policy (D7)

| Failure | Default handling |
|---|---|
| Illegal move | The player **forfeits the game** (D7). |
| Timeout (over 5 s per move) | Forfeit. |
| Malformed or non-JSON response, HTTP error | Retried once, then counted as an illegal move. |
| Player crashes or is unreachable | Forfeit, and the player is marked unhealthy. |

A forfeit records the result as a loss. The final disc count is computed as if the opponent took every empty square, so standings still use a meaningful margin. Every infraction is logged; infraction rates are themselves a measured quality signal (§6).

> **`legal_moves` (D1):** the main track leaves it out, so the player must implement the rules. The assisted track includes it.

---

## 5. Match and tournament flow

```
for each pairing (A, B) in round-robin:
  for each opening in opening_set:          # e.g. 1 standard start + N balanced 4–8 ply openings
    for colors in [(A=B, B=W), (A=W, B=B)]:
      play_game()
```

`play_game()`:
1. Start both players (or reuse warm containers) and wait for `/health`.
2. Loop: if the side to move has no legal move, auto-pass. Otherwise call `/move` with the deadline, validate the answer, and apply it.
3. Emit a `move` event after every ply (board, move, flips, clocks, debug).
4. At the end, compute the result, store the JSON record and emit `game_over`.

The **opening set** is a fixed, published list of balanced positions. Without it, two deterministic programs would play the identical game every time. It is versioned so that results stay comparable.

**Resource limits (fairness):** each player runs in Docker with `--cpus=1`, a memory cap (e.g. 1 GB), `--network=none` apart from the port the game master uses, and a read-only filesystem. The per-move time limit and the total clock come from the tournament config.

---

## 6. Scoring and metrics

### Playing strength (primary)
- W/D/L and points (1 for a win, ½ for a draw, 0 for a loss).
- Average disc differential.
- **Rating:** Bradley–Terry or Elo computed over all games, anchored to the baselines (e.g. *Random = 0*), so ratings from different runs stay comparable.

### Reliability (secondary)
- Pass rate on the conformance suite.
- Illegal-move rate, timeout rate and crash rate.
- Median and p95 move latency.

### Authoring cost (phase 2, from the generation harness)
- opencode wall-clock time, number of agent turns, tokens in and out.
- How many conformance-test attempts the model needed before it passed.
- Lines of code and language chosen. These are informational only.

### Baseline players (shipped with the game master)
1. **Random:** a uniformly random legal move.
2. **Greedy:** the move that flips the most discs.
3. **Positional:** a static weight table (corners good, X-squares bad), one ply deep.
4. **Minimax-N:** alpha-beta search with mobility and positional evaluation at a fixed depth (e.g. 4 and 6). This gives a known strength ladder.

---

## 7. Viewer

A web UI served by the game master (e.g. `http://localhost:8000/`):
- **Live view:** the board with animated flips, the move list, both clocks, each player's name and author model, and the debug panel.
- **Tournament view:** the cross-table, the leaderboard (rating, W/D/L, infractions), and games in progress.
- **Replay:** load any stored game and step forward or back through the moves.
- **Transport:** a WebSocket `/ws/games/{id}` and `/ws/tournament/{id}` for live events, and REST for everything else (`GET /api/games/{id}`, `GET /api/tournaments/{id}/standings`, ...).

A terminal viewer (ASCII board) is a cheap extra for headless runs.

---

## 8. Generation harness (phase 5: opencode + local LLMs)

Command: `arena generate [--model SLUG] [--gen N] [--timeout-min M] [--force]`; `arena generate --report` prints the summary.
Code: `gamemaster/generation/`.

For each model in the registry (§8.1) and each generation number `n`:

1. **Prepare:**
   - the workspace `data/generation/<slug>/gen-<n>/work/` with `PLAYER_SPEC.md` and the template `player.py`;
   - a fresh opencode home whose config has one provider (local Ollama), one model, no auto-update or sharing, and `external_directory`, `webfetch` and `websearch` denied.
2. **Load** the model in Ollama, untimed (D20).
3. **Run:** `opencode run --standalone --auto --format json` with the generation prompt (`gamemaster/generation/prompt.md`), inside the sandbox (D19). Progress (tool calls and self-test results) is printed live, and the JSON event stream is saved as `run-<k>.jsonl`.
4. **Check:** when opencode stops, the harness runs the full conformance suite in the checker sandbox. If the player fails and time remains, the report goes back to the model (`--continue`), at most 3 times (D18). The budget is 60 minutes of wall-clock time per generation (D9). If it runs out, opencode is stopped and a final check is run untimed.
5. **Record:** `players/generated/<slug>/gen-<n>/player.py` (if the model changed the template) and `generation.json`. The JSON holds:
   - the status: `passed`, `failed_conformance`, `timeout`, `passed_after_timeout`, `passed_snapshot`, `no_player` or `not_installed`;
   - `passed_snapshot` means the model's last file failed, but an earlier version that passed one of its own self-tests also passes a fresh full check, so that version is submitted. Every passing self-test version is saved under `data/generation/<slug>/gen-<n>/snapshots/`, and at most 3 distinct versions are re-checked, newest first. `final_check` and `final_player_sha256` still describe the last file, which is kept as `final-player.py.txt`, and `fallback` records which version was used. Strict scoring can count only `passed` and `passed_after_timeout`;
   - wall time, model load time, and the number of opencode runs and feedback turns;
   - how often the model ran the self-test itself;
   - tokens, steps and tool calls, per run and in total;
   - the final check;
   - the model digest, the opencode and Ollama versions, and the host;
   - the hashes of the prompt, spec and template.

   Transcripts and workspaces stay in `data/generation/` (git-ignored).

The tournament config picks the players up with `glob: players/generated/*/gen-*` and `group_from: parent`. Generations with no `player.py` are skipped, and players that fail conformance are recorded as ineligible.

Fairness rules: every model gets the same spec, template, prompt, budget, feedback policy and hardware, with no internet access during generation, and the model digest and any sampling options are recorded.

### 8.1 Model registry (D8)

Models are data, not code. `configs/models.yaml` lists them:

```yaml
provider: ollama
ollama_url: http://localhost:11434
generations_per_model: 3
generation_timeout_min: 60
models:
  - id: qwen2.5-coder:latest-ctx32k
    slug: qwen25-coder-7b
  - id: qwen3.5:9b-ctx256k
    slug: qwen35-9b
  - id: gemma4:12b-ctx256k
    slug: gemma4-12b
    options: { temperature: 0.2 }   # optional per-model overrides
```

- `arena models discover` lists the models that Ollama has installed on the current machine (`GET /api/tags`) and shows which of them are not yet in the registry.
- `arena models check` reports registry entries that aren't installed on this machine. The harness skips them, and does not fail.
- A machine can use a local override (`configs/models.local.yaml`, git-ignored), so each machine runs its own set while sharing the base config.
- Every result records the model ID, the Ollama model digest and the host name. Results from different machines are never silently merged as if they came from the same model.

---

## 9. Technology choices (proposed)

| Concern | Choice | Rationale |
|---|---|---|
| Game master language | **Python 3.14** | Fast to build, good HTTP and async libraries, and easy for others to read. |
| Web framework | **FastAPI + uvicorn** | Async, so it can run many matches at once, and it has native WebSocket support and auto-generated OpenAPI docs for the player protocol. |
| HTTP client | `httpx` (async) | Per-request timeouts. |
| Storage | SQLite + JSON game files | Zero ops, and records are easy to inspect by hand. |
| Viewer | Static HTML/JS (no build step), SVG board | Simple, and served directly by FastAPI. |
| Player isolation | Docker (D3), using one shared `othello-player-python` base image | Resource limits and network isolation. Every player gets the same runtime. |
| Tests | pytest, plus a perft-style move-count test suite for the rules engine | Correctness of the referee is critical. |

### Proposed repository layout
```
othello/
  docs/DESIGN.md, docs/PLAYER_SPEC.md
  gamemaster/
    engine/        # rules engine (pure)
    players/       # adapters: http, subprocess; baselines
    match.py, tournament.py, ratings.py, storage.py
    api/           # REST + WebSocket
    viewer/        # static web UI
    cli.py         # `arena run-tournament config.yaml`, `arena conformance <url>`
  conformance/     # test positions + runner
  openings/        # versioned opening sets
  players/         # one dir per generated/baseline player
  harness/         # phase 2: opencode runner
  configs/         # tournament configs
  tests/
```

### Environment check (2026-12-21)

| Item | Status | Needed for |
|---|---|---|
| Python 3.14 | ✅ installed | Game master |
| Ollama + coding-capable models (qwen2.5-coder, qwen3.5, gpt-oss:20b, gemma4:12b, ...) | ✅ installed | Phase 5 |
| `fastapi`, `uvicorn`, `httpx`, `pytest` | ❌ missing. Install them into a project venv (`python3 -m venv .venv`). | Phases 1–4 |
| Docker | ✅ installed (29.1.3) | Player isolation (D3) |
| opencode | ✅ installed: v2.6.6 at `~/.opencode/bin/opencode` (on PATH through `~/.bashrc`) | Phase 5 |
| Hardware | 16 cores, 14 GB RAM, AMD Radeon 840M/860M integrated GPU (Ollama runs models 100% on it, sharing system RAM) | gpt-oss:20b (13 GB) will be tight. Prefer the models of 12B parameters or fewer. The 256k-context model variants load slowly. |
| bubblewrap (`bwrap`) | ✅ installed | Generation sandbox (D19) |

---

## 10. Phased plan

| Phase | Deliverable |
|---|---|
| ✅ **1. Core** | Rules engine with tests, baseline players, a match runner using in-process players, and a CLI that prints the result of one game. |
| ✅ **2. Protocol** | HTTP player adapter, the Player Protocol v1 spec document, a Python reference player template, and the conformance suite. |
| ✅ **3. Tournament** | Scheduler, opening sets, storage, ratings, and the Docker-based player launcher. |
| ✅ **4. Viewer** | REST and WebSocket API, a live web viewer, replay and the leaderboard. |
| ✅ **5. Generation harness** | opencode + Ollama runner, workspace templates, metrics capture, and the first multi-model run. |
| **Optional** | "Direct play" track (the LLM picks each move through an adapter that prompts it); an "assisted" track (`legal_moves` provided); repeated generations per model to measure variance. |

---

## 11. Open questions

1. ~~`legal_moves`~~: decided (D1).
2. ~~Transport~~: decided (D2).
3. ~~Language~~: decided (D4).
4. ~~Time control~~: decided (D5).
5. ~~Variance~~: decided (D6).
6. ~~Models~~: decided (D8).
7. ~~Infractions~~: decided (D7).
8. ~~Generation budget~~: decided (D9).
9. ~~Opening set size~~: decided (D10).

No questions are open.
