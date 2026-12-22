"""Generate openings/v1.json: the standard start plus 8 balanced openings (DESIGN.md D10).

Run from the repository root:  .venv/bin/python openings/generate.py

Method: enumerate every 4-ply line from the start position, keep one line per
position up to the 8 board symmetries, score each position with a depth-6
alpha-beta search (the minimax baseline), and keep the 8 positions whose score
is closest to 0. The output is committed. If the set ever has to change, bump
the version instead of overwriting it, so results stay comparable.
"""

from __future__ import annotations

import json
from pathlib import Path

from gamemaster.engine import BLACK, Position, square_name
from gamemaster.players.baselines import MinimaxPlayer

OUT = Path(__file__).with_name("v1.json")
PLIES = 4
SEARCH_DEPTH = 6
COUNT = 8

SYMMETRIES = [
    lambda r, c: (r, c), lambda r, c: (c, 7 - r), lambda r, c: (7 - r, 7 - c), lambda r, c: (7 - c, r),
    lambda r, c: (r, 7 - c), lambda r, c: (7 - r, c), lambda r, c: (c, r), lambda r, c: (7 - c, 7 - r),
]


def transform(bb: int, f) -> int:
    out = 0
    for i in range(64):
        if bb >> i & 1:
            r, c = f(i // 8, i % 8)
            out |= 1 << (r * 8 + c)
    return out


def canonical(pos: Position) -> tuple[int, int, str]:
    return min((transform(pos.black, f), transform(pos.white, f), pos.to_move) for f in SYMMETRIES)


def lines(pos: Position, depth: int, prefix: list[str]):
    if depth == 0:
        yield pos, prefix
        return
    for m in pos.legal_moves():
        yield from lines(pos.play(m), depth - 1, prefix + [square_name(m)])


def main() -> None:
    seen: dict[tuple, tuple[Position, list[str]]] = {}
    for pos, moves in lines(Position.initial(), PLIES, []):
        key = canonical(pos)
        if key not in seen or moves < seen[key][1]:
            seen[key] = (pos, moves)
    print(f"{len(seen)} distinct positions after {PLIES} plies")

    searcher = MinimaxPlayer(depth=SEARCH_DEPTH)
    scored = []
    for pos, moves in seen.values():
        score = searcher.negamax(pos.own, pos.opp, SEARCH_DEPTH, -10**6, 10**6)
        black_score = score if pos.to_move == BLACK else -score
        scored.append((abs(black_score), moves, black_score))
    scored.sort()

    openings = [{"id": "standard", "moves": [], "eval_black": None}]
    for n, (_, moves, black_score) in enumerate(scored[:COUNT], 1):
        openings.append({"id": f"o{n}", "moves": moves, "eval_black": black_score})
    data = {"version": 1, "plies": PLIES, "search_depth": SEARCH_DEPTH, "openings": openings}
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    for o in openings:
        print(o["id"], " ".join(o["moves"]) or "(start)", o["eval_black"])


if __name__ == "__main__":
    main()
