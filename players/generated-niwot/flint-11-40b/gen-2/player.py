"""Othello player.

Implements the HTTP side of Player Protocol v1 (see PLAYER_SPEC.md) using
only the Python standard library, plus a self-contained Othello engine:
legal move generation with flipping, alpha-beta search with iterative
deepening and a heuristic evaluation (discs with corner weights, mobility).

Run locally:   PORT=8080 python player.py
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "FlintOthello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "flint-1.1:40b-a2b-ctx256k"

# ---------------------------------------------------------------------------
# Constants and board encoding helpers
# ---------------------------------------------------------------------------

DIRS = ((-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1))

CORNERS = frozenset((0, 7, 56, 63))

NEG_INF = float("-inf")
POS_INF = float("inf")

# Weight of a disc by square: corners are worth more.
def disc_value(idx):
    return 10 if idx in CORNERS else 1


def other(color):
    return "W" if color == "B" else "B"


def square_name(idx):
    """Flat index (row*8+col) -> square name, e.g. "d4"."""
    return "abcdefgh"[idx % 8] + str(idx // 8 + 1)


def normalize_board(board):
    """Accept a list of 8 row-strings (or a flat iterable) -> flat list of 64 chars."""
    if isinstance(board, str):
        rows = [board[i * 8:(i + 1) * 8] for i in range(8)]
    else:
        rows = list(board)
    flat = []
    for row in rows:
        if isinstance(row, str):
            flat.extend(row)
        else:
            flat.extend(row)
    return flat


# ---------------------------------------------------------------------------
# Othello engine
# ---------------------------------------------------------------------------

def gen_moves(board, player):
    """All legal moves for `player`.

    Returns a list of (idx, flips): idx is the move square (row*8+col) and
    flips is the list of opponent disc indices that the move would flip.
    """
    opp = other(player)
    moves = []
    for r in range(8):
        base = r * 8
        for c in range(8):
            i = base + c
            if board[i] != '.':
                continue
            flips = []
            for dr, dc in DIRS:
                rr = r + dr
                cc = c + dc
                line = []
                while 0 <= rr < 8 and 0 <= cc < 8 and board[rr * 8 + cc] == opp:
                    line.append(rr * 8 + cc)
                    rr += dr
                    cc += dc
                if line and 0 <= rr < 8 and 0 <= cc < 8 and board[rr * 8 + cc] == player:
                    flips.extend(line)
            if flips:
                moves.append((i, flips))
    return moves


def apply_move(board, idx, flips, player):
    """Return a new board with the move played and the flips applied."""
    nb = list(board)
    nb[idx] = player
    for f in flips:
        nb[f] = player
    return nb


# Evaluation ----------------------------------------------------------------

def static_score(board, player):
    """Material difference (player's discs minus opponent's), corners weighted."""
    s = 0
    for i in range(64):
        v = board[i]
        if v == '.':
            continue
        if v == player:
            s += disc_value(i)
        else:
            s -= disc_value(i)
    return s


def evaluate(board, player):
    """Heuristic value of `board` from `player`'s perspective.

    Material (with corner weights) plus a mobility term: having more legal
    moves for the side to move is good.
    """
    s = static_score(board, player)
    s += MOBILITY_WEIGHT * (len(gen_moves(board, player)) - len(gen_moves(board, other(player))))
    return s


MOBILITY_WEIGHT = 1.0


# Search ----------------------------------------------------------------------

class SearchTimeout(Exception):
    pass


def negamax(board, player, depth, alpha, beta, deadline, nc):
    """Negamax with alpha-beta pruning. Returns a value from `player`'s perspective.

    Handles passes: if the side to move has no legal move, the turn passes
    (with unchanged depth). The game is terminal when neither side can move.
    """
    nc[0] += 1
    if not (nc[0] & 255) and time.monotonic() > deadline:
        raise SearchTimeout()
    moves = gen_moves(board, player)
    if not moves:
        if not gen_moves(board, other(player)):
            # neither side can move: game over, score by evaluation
            return evaluate(board, player)
        # pass: same depth, other side to move
        return -negamax(board, other(player), depth, -beta, -alpha, deadline, nc)
    if depth <= 0:
        return evaluate(board, player)
    # move ordering: more flips first, then better static score after the move
    entries = []
    for idx, flips in moves:
        nb = apply_move(board, idx, flips, player)
        entries.append((idx, nb, len(flips)))
    entries.sort(key=lambda e: (-e[2], -static_score(e[1], player)))
    best = NEG_INF
    for idx, nb, _n in entries:
        val = -negamax(nb, other(player), depth - 1, -beta, -alpha, deadline, nc)
        if val > best:
            best = val
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    return best


def search_root(board, player, depth, deadline, nc, salvage=False, hint=None):
    """Search to the given depth; return (best_value, best_move_idx, aborted).

    If salvage is True, the search may be cut short when the deadline hits;
    in that case the best move found so far is returned and aborted is True.
    best_move_idx is None only if there are no legal moves.
    """
    moves = gen_moves(board, player)
    if not moves:
        return None, None, False
    entries = []
    for idx, flips in moves:
        nb = apply_move(board, idx, flips, player)
        entries.append((idx, nb, len(flips)))
    # root ordering: try the hint first, then more flips, then better static
    if hint is not None:
        entries.sort(key=lambda e: (0 if e[0] == hint else 1,
                                     -e[2], -static_score(e[1], player)))
    else:
        entries.sort(key=lambda e: (-e[2], -static_score(e[1], player)))
    best_val = NEG_INF
    best_move = None
    alpha = NEG_INF
    aborted = False
    for idx, nb, _n in entries:
        if salvage and time.monotonic() > deadline:
            aborted = True
            break
        try:
            # child window: (-beta, -alpha) with beta = +INF at the root
            val = -negamax(nb, other(player), depth - 1, -POS_INF, -alpha, deadline, nc)
        except SearchTimeout:
            if not salvage:
                raise
            aborted = True
            break
        if val > best_val:
            best_val = val
            best_move = idx
        if val > alpha:
            alpha = val
    return best_val, best_move, aborted


def find_best_move(board, player, deadline, max_depth=12):
    """Iterative deepening; returns the best move found, or None."""
    nc = [0]
    best_move = None
    depth = 1
    while depth <= max_depth:
        if time.monotonic() >= deadline:
            break
        try:
            val, mv, aborted = search_root(board, player, depth, deadline, nc,
                                            salvage=True, hint=best_move)
        except SearchTimeout:
            break
        if mv is None:
            break
        best_move = mv
        if aborted:
            break
        depth += 1
    return best_move


# choose_move ----------------------------------------------------------------

def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3"."""
    t0 = time.monotonic()
    limit_ms = 5000
    if isinstance(request, dict):
        v = request.get("time_per_move_ms", 5000)
        try:
            limit_ms = int(v)
        except (TypeError, ValueError):
            limit_ms = 5000
    if limit_ms <= 0:
        limit_ms = 5000
    # leave a margin for the HTTP response
    budget = max(0.1, (limit_ms / 1000.0) * 0.8)
    deadline = t0 + budget

    b = normalize_board(board)
    moves = gen_moves(b, to_move)
    if not moves:
        # The game master handles passes; this should not normally happen.
        # Best effort: look at the opponent's moves.
        moves = gen_moves(b, other(to_move))
        if not moves:
            # Terminal position: no legal move at all.
            return square_name(0)
    if not moves:
        return None

    move_idx = find_best_move(b, to_move, deadline)
    if move_idx is None:
        # Search produced nothing (e.g. timeout before depth 1): fall back
        # to a greedy 1-ply choice by static score after the move.
        best_idx = None
        best_score = None
        for idx, flips in moves:
            nb = apply_move(b, idx, flips, to_move)
            sc = static_score(nb, to_move)
            if best_score is None or sc > best_score:
                best_score = sc
                best_idx = idx
        move_idx = best_idx
    return square_name(move_idx)


# ---------------------------------------------------------------------------
# HTTP plumbing (you normally do not need to change anything below)
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True  # avoids ~40 ms delayed-ACK stalls on keep-alive connections

    def _send(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"ok": True})
        elif self.path == "/info":
            self._send(200, {"name": PLAYER_NAME, "version": PLAYER_VERSION,
                             "author_model": AUTHOR_MODEL, "protocol": 1})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            body = self._read_json()
        except ValueError:
            self._send(400, {"error": "invalid JSON"})
            return
        if self.path == "/move":
            try:
                move = choose_move(body["board"], body["to_move"], body)
            except Exception as e:  # report the error instead of hanging up
                self._send(500, {"error": f"{type(e).__name__}: {e}"})
                return
            self._send(200, {"move": move})
        elif self.path == "/game_over":
            self._send(200, {"ok": True})
        else:
            self._send(404, {"error": "not found"})

    def log_message(self, fmt, *args):  # keep stdout quiet
        pass


def main():
    port = int(os.environ.get("PORT", "8080"))
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"{PLAYER_NAME} listening on port {port}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
