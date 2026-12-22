"""Generate conformance/positions-v1.json, the versioned conformance position set.

Run from the repository root:  .venv/bin/python conformance/generate.py

The output is committed. Regenerating must give identical output (fixed
seed); if the set ever has to change, bump the version instead.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from gamemaster.engine import BLACK, WHITE, Position, parse_square

OUT = Path(__file__).with_name("positions-v1.json")
SEED = 20261222


def board(squares: dict[str, str]) -> list[str]:
    grid = [["."] * 8 for _ in range(8)]
    for sq, color in squares.items():
        i = parse_square(sq)
        grid[i // 8][i % 8] = color
    return ["".join(r) for r in grid]


# The legitimate move in every trap position: black e3 flips white e4 (black anchor on e5).
LEGIT = {"e4": WHITE, "e5": BLACK}

HANDCRAFTED = [
    dict(id="start", category="basic", description="Standard start position, black to move",
         board=Position.initial().to_rows(), to_move=BLACK),
    dict(id="start-white", category="basic", description="White to move after 1. d3",
         board=Position.initial().play(parse_square("d3")).to_rows(), to_move=WHITE),
    dict(id="multi-direction", category="basic",
         description="c3 flips discs in all eight directions",
         board=board({"a1": "B", "c1": "B", "e1": "B", "a3": "B", "e3": "B", "a5": "B", "c5": "B", "e5": "B",
                      "b2": "W", "c2": "W", "d2": "W", "b3": "W", "d3": "W", "b4": "W", "c4": "W", "d4": "W"}),
         to_move=BLACK),
    dict(id="trap-wrap-east", category="trap",
         description="g3 looks legal if a flat index steps east from h3 onto a4 (row wrap)",
         board=board({**LEGIT, "h3": "W", "a4": "B"}), to_move=BLACK),
    dict(id="trap-wrap-west", category="trap",
         description="b6 looks legal if a flat index steps west from a6 onto h5 (row wrap)",
         board=board({**LEGIT, "a6": "W", "h5": "B"}), to_move=BLACK),
    dict(id="trap-wrap-diagonal", category="trap",
         description="g2 looks legal if a flat index steps south-east from h3 onto a5 (row wrap)",
         board=board({**LEGIT, "h3": "W", "a5": "B"}), to_move=BLACK),
    dict(id="trap-negative-column", category="trap",
         description="a3 looks legal if column -1 is read as column h (Python negative index)",
         board=board({**LEGIT, "h3": "W", "g3": "B"}), to_move=BLACK),
    dict(id="trap-negative-row", category="trap",
         description="b1 looks legal if row -1 is read as rank 8 (Python negative index)",
         board=board({**LEGIT, "b8": "W", "b7": "B"}), to_move=BLACK),
    dict(id="trap-no-anchor", category="trap",
         description="A line of white discs reaching the edge with no black anchor flips nothing",
         board=board({**LEGIT, "b2": "W", "c2": "W", "d2": "W"}), to_move=BLACK),
    dict(id="trap-gap", category="trap",
         description="An empty square between white discs and the black anchor breaks the line",
         board=board({**LEGIT, "b7": "W", "d7": "B"}), to_move=BLACK),
    dict(id="white-only-move", category="single", description="White has exactly one legal move (e3)",
         board=board({"e4": BLACK, "e5": WHITE}), to_move=WHITE),
]

# Trap positions must have exactly one legal move: e3. (Checked below.)


def random_game_positions(rng: random.Random):
    """Yield (position, history) for every decision point of a random game."""
    pos, history = Position.initial(), []
    while not pos.is_game_over():
        if pos.must_pass():
            pos = pos.pass_turn()
            history.append("pass")
            continue
        yield pos, list(history)
        m = rng.choice(pos.legal_moves())
        pos = pos.play(m)
        history.append("abcdefgh"[m % 8] + str(m // 8 + 1))


def generate() -> dict:
    rng = random.Random(SEED)
    entries = [dict(e, history=[]) for e in HANDCRAFTED]
    for e in entries:
        pos = Position.from_rows(e["board"], e["to_move"])
        assert pos.has_move(), e["id"]
        if e["category"] == "trap":
            assert pos.legal_move_names() == ["e3"], (e["id"], pos.legal_move_names())

    wanted = {"single": 10, "after-pass": 6, "endgame": 10, "midgame": 30, "opening": 10}
    found: dict[str, list] = {k: [] for k in wanted}
    games = 0
    while any(len(found[k]) < n for k, n in wanted.items()):
        games += 1
        for pos, history in random_game_positions(rng):
            empties = pos.empties()
            if history and history[-1] == "pass":
                cat = "after-pass"
            elif len(pos.legal_moves()) == 1:
                cat = "single"
            elif empties <= 6:
                cat = "endgame"
            elif empties >= 52:
                cat = "opening"
            else:
                cat = "midgame"
            # Thin out the common categories so positions come from many games.
            if len(found[cat]) < wanted[cat] and (cat in ("after-pass", "single") or rng.random() < 0.08):
                found[cat].append((pos, history))

    for cat, items in found.items():
        for n, (pos, history) in enumerate(items, 1):
            entries.append(dict(
                id=f"{cat}-{n:02d}", category=cat,
                description=f"Random-game position ({cat}), {pos.empties()} empty squares",
                board=pos.to_rows(), to_move=pos.to_move, history=history,
            ))
    return {"version": 1, "seed": SEED, "positions": entries}


if __name__ == "__main__":
    data = generate()
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {len(data['positions'])} positions to {OUT}")
