# Othello LLM Arena

A central game master for comparing local LLMs on how well they can **write a program that plays Othello**.
The design is in [docs/DESIGN.md](docs/DESIGN.md).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

## Usage (phase 1)

```bash
.venv/bin/arena players                                  # list baseline players
.venv/bin/arena play random minimax4                     # play one game, print the final board
.venv/bin/arena play greedy positional --show            # print the board after every ply
.venv/bin/arena play random greedy --seed 7 --opening f5,d6 --assisted --json
.venv/bin/pytest                                         # run the tests
```

## Layout

| Path | What it is |
|---|---|
| `gamemaster/engine/` | Bitboard rules engine: the single source of truth |
| `gamemaster/players/` | Player interface and baseline players (random, greedy, positional, minimax2/4/6) |
| `gamemaster/match.py` | Match runner and referee: auto-pass, time limit, forfeits, events, game record |
| `gamemaster/cli.py` | The `arena` command |
| `tests/` | Engine (perft and a cross-check against a naive reference), match runner, baselines |
