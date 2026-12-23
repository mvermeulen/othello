"""Othello player: starter template.

Implements the HTTP side of Player Protocol v1 (see PLAYER_SPEC.md) using
only the Python standard library. Your job is to implement ``choose_move``.

Run locally:   PORT=8080 python player.py
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "mimo-othello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "mimo-v2.6:9b-ctx256k"  # the model that wrote this player


# ---------------------------------------------------------------------------
# board helpers
# ---------------------------------------------------------------------------
COLS = "abcdefgh"

_DIRS = ((-1, -1), (-1, 0), (-1, 1),
         (0, -1),           (0, 1),
         (1, -1),  (1, 0),  (1, 1))


def sq_name(r, c):
    return COLS[c] + str(r + 1)


def sq_index(name):
    """Return (row, col) for a square name, else None."""
    if not isinstance(name, str) or len(name) != 2:
        return None
    try:
        c = COLS.index(name[0])
        r = int(name[1]) - 1
    except (ValueError, IndexError):
        return None
    if not (0 <= r < 8 and 0 <= c < 8):
        return None
    return r, c


def board_grid(board):
    """Convert the JSON board into a list of lists of characters."""
    rows = []
    for line in board:
        if not isinstance(line, str) or len(line) != 8:
            raise ValueError("board must be 8 strings of 8 chars")
        rows.append([ch for ch in line])
    return rows


# ---------------------------------------------------------------------------
# move generation and application
# ---------------------------------------------------------------------------
EMPTY = "."

VALUE = {
    "a1": 100., "h1": 100., "a8": 100., "h8": 100.,
    "b2": -5., "g2": -5., "b7": -5., "g7": -5.,
    "c2": 10., "f2": 10., "c7": 10., "f7": 10.,
    "a2": 20., "h2": 20., "a7": 20., "h7": 20.,
}


def apply_move(grid, r, c):
    """Flip the opponent discs bracketed by a disc at (r,c)."""
    for dr, dc in _DIRS:
        rr, cc = r + dr, c + dc
        while 0 <= rr < 8 and 0 <= cc < 8:
            ch = grid[rr][cc]
            if ch == EMPTY or ch == "B":
                break
            grid[rr][cc] = "B"
            if grid[rr][cc] == "B":
                break
            rr += dr
            cc += dc


def flip_count(grid, r, c, me):
    """Number of opponent discs flipped by playing a disc at (r,c)."""
    n = 0
    for dr, dc in _DIRS:
        rr, cc = r + dr, c + dc
        while 0 <= rr < 8 and 0 <= cc < 8:
            ch = grid[rr][cc]
            if ch == EMPTY:
                break
            n += (ch != me)
            if ch == me:
                break
            rr += dr
            cc += dc
    return n


def legal_moves(grid, me):
    """Return the list of legal square names for colour ``me``."""
    moves = []
    for r in range(8):
        for c in range(8):
            if grid[r][c] == EMPTY and flip_count(grid, r, c, me):
                moves.append(sq_name(r, c))
    return moves


# ---------------------------------------------------------------------------
# evaluation function
# ---------------------------------------------------------------------------
def evaluate_grid(grid, me, opp):
    """Score the position from the perspective of colour ``me``."""
    score = 0.0
    for r in range(8):
        row = grid[r]
        for c in range(8):
            ch = row[c]
            if ch == me:
                score += VALUE.get(sq_name(r, c), 12.0)
            elif ch != EMPTY:
                score -= abs(VALUE.get(sq_name(r, c), -4.0)) * (me == "W")
    # mobility: value of each empty square to the current player
    for r in range(8):
        for c in range(8):
            if grid[r][c] != EMPTY:
                continue
            score += flip_count(grid, r, c, me) * 2.0 - flip_count(grid, r, c, opp) * 1.0
    # stability: discs that are hard for the opponent to flip
    for r in range(8):
        row = grid[r]
        for c in range(8):
            ch = row[c]
            if ch == me:
                score += (1 + flip_count(grid, r, c, opp)) * 0.25
    return score


def evaluate(grid, me):
    """Score the position from the perspective of colour ``me``."""
    return evaluate_grid(grid, me, "W")


# ---------------------------------------------------------------------------
# search (alpha-beta)
# ---------------------------------------------------------------------------
def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3"."""
    grid = board_grid(board)
    me = to_move.upper()
    if me not in ("B", "W"):
        raise ValueError("to_move must be B or W")
    opp = "W" if me == "B" else "B"
    moves = legal_moves(grid, me)
    if not moves:
        raise ValueError("no legal move for %s" % me)

    best, best_moves = None, []
    alpha = -1e9
    for name in sorted(moves, key=lambda m: -flip_count(grid, *sq_index(m), me)):
        r, c = sq_index(name)
        new_grid = [row[:] for row in grid]
        apply_move(new_grid, r, c)
        score = -alphabeta(new_grid, opp, 2, alpha, beta)
        if score > best:
            best = score
            best_moves = [name]
        elif score == best:
            best_moves.append(name)
        alpha = max(alpha, best)
    return best_moves[0]


def alphabeta(grid, me, depth, alpha, beta):
    """Search from colour ``me``; returns the score for that colour."""
    if depth == 0:
        return evaluate(grid, me) - evaluate(grid, opp)
    moves = legal_moves(grid, me)
    if not moves:
        # opponent to move next; a pass is possible
        return alphabeta(grid, opp, depth + 1, alpha, beta)
    best = -1e9
    for name in sorted(moves, key=lambda m: -flip_count(grid, *sq_index(m), me)):
        r, c = sq_index(name)
        new_grid = [row[:] for row in grid]
        apply_move(new_grid, r, c)
        score = alphabeta(new_grid, opp, depth - 1, alpha, beta)
        best = max(best, score)
        alpha = max(alpha, best)
        if beta <= alpha:
            break
    return best


if __name__ == "__main__":
    board = ["........"] * 8
    board[3] = "...WB..."
    board[4] = "...BW..."
    print(choose_move(board, "B", {"time_per_move_ms": 5000}))