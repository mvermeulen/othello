"""Othello player: HTTP server (stdlib only) plus an alpha-beta engine.

Run locally:   PORT=8080 python player.py
Test:          arena conformance . [--full]
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "ornith-othello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "ornith-1.5:9b-ctx256k"

COLS = "abcdefgh"
DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1),
              (1, 1), (1, -1), (-1, 1), (-1, -1))

CORNER = frozenset({(0, 0), (7, 0), (0, 7), (7, 7)})

# Edge / stability weights. Values are from the mover's perspective: negative
# means it is good to *own* that square (so giving up a strong edge square is
# penalised). Corners are handled separately in order_moves().
EDGE = (
    0,  -3, -4, -5, -5, -4, -3,  0,
    -3, -6, -8, -9, -9, -8, -6, -3,
    -4, -8, -10, -12, -12, -10, -8, -4,
    -5, -9, -12, -14, -14, -12, -9, -5,
    -5, -9, -12, -14, -14, -12, -9, -5,
    -4, -8, -10, -12, -12, -10, -8, -4,
    -3, -6, -8,  -9,  -9, -8, -6, -3,
     0, -3, -4,  -5,  -5, -4, -3,  0,
)


def square(name):
    """'d3' -> (col, row)."""
    return COLS.index(name[0]), int(name[1]) - 1


def name_of(col, row):
    return COLS[col] + str(row + 1)


def opponent(p):
    return 'W' if p == 'B' else 'B'


def parse_board(board):
    """Validate and normalise the incoming board. Raises ValueError if bad."""
    if not isinstance(board, list) or len(board) != 8:
        raise ValueError("board must have 8 rows")
    for r, row in enumerate(board):
        if not isinstance(row, str) or len(row) != 8:
            raise ValueError("each row must be 8 chars")
        for c, ch in enumerate(row):
            if ch not in "BW.":
                raise ValueError(f"bad char {ch!r} at {COLS[c]}{r + 1}")
    return tuple(board)


def legal_moves(bd, player):
    """All legal moves for `player`, as (col,row) tuples."""
    opp = opponent(player)
    moves = []
    for r in range(8):
        br = bd[r]
        for c in range(8):
            if br[c] != '.':
                continue
            for dx, dy in DIRECTIONS:
                x, y = c + dx, r + dy
                line = False
                while 0 <= x < 8 and 0 <= y < 8 and bd[y][x] == opp:
                    line = True
                    x += dx
                    y += dy
                if line and 0 <= x < 8 and 0 <= y < 8 and bd[y][x] == player:
                    moves.append((c, r))
                    break
    return moves


def apply(bd, player, col, row):
    """Return new board tuple after playing at (col,row)."""
    bd = list(bd)
    bd[row] = bd[row][:]
    bd[row][col] = player
    opp = opponent(player)
    for dx, dy in DIRECTIONS:
        x, y = col + dx, row + dy
        line = []
        while 0 <= x < 8 and 0 <= y < 8 and bd[y][x] == opp:
            line.append((x, y))
            x += dx
            y += dy
        if line and 0 <= x < 8 and 0 <= y < 8 and bd[y][x] == player:
            for (cx, cy) in line:
                bd[cy][cx] = player
    return tuple(bd)


def count(bd, player):
    n = 0
    for row in bd:
        n += row.count(player)
    return n


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

W_DISC = 1.0      # disc-count weight
W_MOB = 1.0       # mobility weight


def heuristic(bd, player):
    """Static score from `player`'s perspective."""
    opp = opponent(player)
    me = count(bd, player)
    en = count(bd, opp)
    diff = (me - en) * W_DISC
    mob_me = len(legal_moves(bd, player))
    mob_op = len(legal_moves(bd, opp))
    mob_diff = (mob_me - mob_op) * W_MOB
    stab = 0.0
    for r in range(8):
        row = bd[r]
        for c in range(8):
            if row[c] == player:
                stab += EDGE[r][c]
    return diff + mob_diff + stab


def order_moves(moves, bd):
    """Best-first ordering of moves using a corner strategy."""
    def prio(c, r):
        score = 0.0
        if (c, r) in CORNER:
            score += 100.0
        else:
            # Penalise moves that hand the opponent an empty corner.
            for dx, dy in DIRECTIONS:
                x, y = c + dx, r + dy
                if (x, y) in CORNER and bd[y][x] == '.':
                    score -= 10.0
        return score

    return sorted(moves, key=prio, reverse=True)


# ---------------------------------------------------------------------------
# Symmetry normalisation for the transposition table.
# Othello is invariant under the 8 symmetries of the square (4 rotations +
# 4 reflections), so equivalent positions map to a single TT key. This turns
# many apparently different boards into cache hits and roughly halves the
# effective branching factor.
# ---------------------------------------------------------------------------

def sym_key(bd):
    """Return the lexicographically smallest board among all 8 symmetries."""
    s = ''.join(bd)
    best = s
    # Combine sign flips of (row, col) with optional transpose -> 8 total.
    for sr in (1, -1):
        for sc in (1, -1):
            off_r = 0 if sr == 1 else 7
            off_c = 0 if sc == 1 else 7
            t = bytearray(64)
            for r in range(8):
                nr = r * sr + off_r
                for c in range(8):
                    nc = c * sc + off_c
                    t[r * 8 + c] = s[nr * 8 + nc]
            cur = bytes(t).decode()
            if cur < best:
                best = cur
    for r in range(8):
        for c in range(8):
            cur = best[c][r]
            if cur < best:
                best = cur
    return best


# ---------------------------------------------------------------------------
# Search (negamax, alpha-beta + transposition table, time-bounded)
# ---------------------------------------------------------------------------

class SearchLimit(Exception):
    """Raised when the per-move wall-clock deadline is exceeded."""


def negamax(bd, player, depth, alpha, beta, tt, deadline):
    """Return the best score for `player` at this node (their perspective).

    Raises SearchLimit if `deadline` is passed so the search can never overrun
    the HTTP time limit. On a transposition-table hit we return an exact value.
    We store (and only trust) values computed by a *full* traversal (no cutoff).
    """
    moves = legal_moves(bd, player)
    if not moves:
        # No move -> terminal. Score the disc difference for `player`.
        return (count(bd, player) - count(bd, opponent(player))) * 1000

    if time.time() > deadline:
        raise SearchLimit()

    if depth <= 0:
        return heuristic(bd, player)

    key = (sym_key(bd), player, depth)
    v = tt.get(key)
    if v is not None:
        # Exact optimum for this side / depth; safe to return directly.
        return v

    best = -float('inf')
    occurred_full = False
    for m in moves:
        nb = apply(bd, player, m[0], m[1])
        s = -negamax(nb, opponent(player), depth - 1, -beta, -alpha, tt, deadline)
        if s > best:
            best = s
        if best > alpha:
            alpha = best
            if alpha >= beta:
                occurred_full = False   # cutoff -> value not a full optimum
                return best
    else:
        occurred_full = True

    tt[key] = best
    return best


def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3"."""
    try:
        bd = parse_board(board)
        player = to_move
        limit_ms = float(request.get("time_per_move_ms", 5000))

        deadline = time.time() + limit_ms * 0.9   # hard wall-clock bound
        depth_cap = 12                             # nominal max search depth
        tt = {}                                    # per-call transposition table

        root_moves = legal_moves(bd, player)
        if not root_moves:
            # Spec guarantees we are only asked when we have a move; be safe.
            raise ValueError("no legal move")

        best_col, best_row = root_moves[0]
        best_score = heuristic(bd, player)         # fallback if search aborts early

        for depth in range(2, depth_cap + 1, 2):   # even depths only
            if time.time() > deadline - 0.4:        # stop starting rounds near the limit
                break
            alpha = -float('inf')
            beta = float('inf')
            try:
                root_mvs = order_moves(root_moves, bd)
                for m in root_mvs:
                    if time.time() > deadline:
                        raise SearchLimit()         # abort this round, keep prior best
                    nb = apply(bd, player, m[0], m[1])
                    s = -negamax(nb, opponent(player), depth - 1, alpha, beta, tt, deadline)
                    if s > best_score:
                        best_score = s
                        best_col, best_row = m
                    alpha = max(alpha, s)
            except SearchLimit:
                break

        return name_of(best_col, best_row) + (";debug" if False else "")  # keep response minimal
    except Exception as e:  # never fail to answer; fall back to first legal move
        fallback = legal_moves(parse_board(board), player)
        if not fallback:
            raise
        c, r = fallback[0]
        return name_of(c, r)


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
