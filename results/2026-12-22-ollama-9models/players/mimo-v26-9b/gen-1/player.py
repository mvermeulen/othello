"""Othello (Reversi) player -- Player Protocol v1.

Implements the HTTP side of the protocol plus a negamax search with
alpha-beta pruning, move ordering by captures, and a positional
evaluation function (corners, corner-giving squares, mobility,
stability, disc count).  Python 3 standard library only.
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "mimo-othello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "mimo-v2.6:9b-ctx256k"

COLS = "abcdefgh"
SIZE = 8
DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

# Squares, by index, worth a great deal: unflippable corners, squares
# that hand the corner to whoever plays them first, edge squares, and
# the four centre squares.
CORNERS = (0, 63, 56, 7)
GIVE = (10, 47, 57, 62, 8, 15, 48, 55, 9, 49, 14, 54)
EDGE = (3, 4, 5, 6, 59, 60, 61, 62, 11, 23, 51, 53)
CENTER = (32, 39, 36, 35)

SQVAL = {}
for sq in CORNERS:
    SQVAL[sq] = 100
for sq in GIVE:
    SQVAL[sq] = 60
for sq in EDGE:
    SQVAL[sq] = 20
for sq in CENTER:
    SQVAL[sq] = 25

# Classic positional weights for black.  The board is rotated 180 deg
# when it is white's turn, so the same table applies to both colours.
POS = (
    [100, -20, 20, 10, 5, 5, 10, 100],
    [-20, 20, 10, 5, 5, 5, 20, -20],
    [20, 10, 5, 5, 5, 5, 10, 20],
    [10, 5, 5, 5, 5, 5, 5, 10],
    [5, 5, 5, 5, 0, 5, 5, 5],
    [5, 5, 5, 5, 5, 5, 5, 5],
    [10, 20, 10, 5, 5, 5, 20, 10],
    [100, -20, 20, 10, 5, 5, 10, 100],
)
POS = tuple(v for row in POS for v in row)

MOBILITY = 5   # weight of the mobility term
STABILITY = 4  # weight of the stability term
CORNER_W = 100
CENTER_W = 12
EDGE_W = 6

# ---------------------------------------------------------------------------
# Board representation: a tuple of 64 ints, 0 = empty, 1 = black, 2 = white.
# ---------------------------------------------------------------------------


def parse_board(board):
    """Turn the JSON board (list of 8 strings) into a tuple of 64 ints."""
    out = []
    for row in board:
        row = row or ""
        if len(row) != SIZE:
            raise ValueError("board row has %d characters, expected %d" % (len(row), SIZE))
        for ch in row:
            v = {"B": 1, "W": 2, ".": 0}.get(ch)
            if v is None:
                raise ValueError("bad character %r on the board" % ch)
            out.append(v)
    if len(out) != SIZE * SIZE:
        raise ValueError("board has %d squares, expected %d" % (len(out), SIZE * SIZE))
    return tuple(out)


def gen_moves(b):
    """All legal moves for the side to move.

    Returns a list of (square, flips) where ``square`` is the index of the
    square to play on and ``flips`` is the list of squares that get flipped.
    """
    ms = []
    for sq in range(SIZE * SIZE):
        if b[sq]:
            continue
        r, c = sq >> 3, sq & 7
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < SIZE and 0 <= nc < SIZE):
                continue
            nsq = nr * SIZE + nc
            if not b[nsq]:
                continue
            opp = b[nsq] ^ 1  # the opponent's colour
            fl = []
            rr, cc = nr, nc
            while 0 <= rr < SIZE and 0 <= cc < SIZE:
                if b[rr * SIZE + cc] == opp:
                    fl.append(rr * SIZE + cc)
                    rr, cc = rr + dr, cc + dc
                else:
                    break
            if fl:
                ms.append((sq, fl))
    return ms


def apply_move(b, sq, fl, mv):
    """Play a move; returns the new position as a tuple."""
    nb = list(b)
    nb[sq] = mv
    for x in fl:
        nb[x] = mv
    return tuple(nb)


def eval_static(b, mv):
    """Positional evaluation, expressed from black's point of view.

    Positive means good for black.
    """
    s = 0
    for sq in CORNERS:
        v = b[sq]
        s += CORNER_W if v == mv else -CORNER_W if v else 0
    for sq in GIVE:
        v = b[sq]
        s += CORNER_W if v == mv else -CORNER_W if v else 0
    for sq in CENTER:
        v = b[sq]
        s += CENTER_W if v == mv else -CENTER_W if v else 0
    for sq in EDGE:
        v = b[sq]
        s += EDGE_W if v == mv else -EDGE_W if v else 0

    # positional weights
    pos = b if mv == "B" else b[::-1][::-1]
    for sq in range(SIZE * SIZE):
        v = pos[sq]
        if v:
            s += POS[sq] if v == mv else -POS[sq]

    # disc count
    diff = 0
    for v in b:
        diff += 1 if v == 1 else -1 if v else 0
    s += diff

    # mobility
    my = opp = 0
    for sq, fl in gen_moves(b):
        if b[sq] == mv:
            my += 1
        else:
            opp += 1
    s += (my - opp) * MOBILITY

    # stability: moves that capture at least one disc
    stab = 0
    for sq, fl in gen_moves(b):
        if b[sq] == mv and len(fl) >= 1:
            stab += 1
    s += (stab - (my - opp)) * STABILITY
    return s


def eval_moves(b):
    """(my_moves, opp_moves, my_stable_moves) for the side to move."""
    my = opp = stab = 0
    for sq, fl in gen_moves(b):
        if b[sq] == 1:
            my += 1
            stab += len(fl)
        elif b[sq] == 2:
            opp += 1
    return my, opp, stab


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


class Stop(Exception):
    """Raised by the search when its node/time budget is exhausted."""


class Search:
    def __init__(self, budget_nodes=110000, budget_time=0.85):
        self.t0 = time.time()
        self.nodes = 0
        self.budget_nodes = budget_nodes
        self.budget_time = budget_time
        self.mcache = {}
        self.tt = {}
        self._limit = 60000
        self._count = 0

    def _evict(self):
        if self._count < self._limit:
            self._count += 1
            return
        self.mcache.clear()
        self._count = 1

    def search(self, b, mv, depth):
        """Negamax with alpha-beta pruning, from black's point of view.

        Returns (score, square) where ``square`` is the best move for black.
        ``depth`` 1 uses a quiescence search at the leaf.
        """
        self._evict()
        self.nodes += 1
        if self.nodes > self.budget_nodes or (time.time() - self.t0) > self.budget_time:
            raise Stop()
        key = b
        if key in self.tt and self.tt[key][0] >= depth:
            return self.tt[key][1], self.tt[key][2]
        ms = self.mcache.get(key)
        if ms is None:
            ms = gen_moves(b)
            self.mcache[key] = ms
        ms = sorted(ms, key=lambda x: (-len(x[1]), -SQVAL[x[0]]))
        best = None
        best_sq = None
        alpha = -10 ** 9
        beta = 10 ** 9
        for sq, fl in ms:
            nb = apply_move(b, sq, fl, mv)
            s = -self.search(nb, 1 - mv, depth - 1, alpha, beta)
            if best is None or s > best:
                best = s
                best_sq = sq
            alpha = max(alpha, s)
            if alpha >= beta:
                break
        if best is None:
            s, m = self.quiesce(b, mv, alpha, beta)
            best, best_sq = s, m
        if key not in self.tt or depth >= self.tt[key][0]:
            self.tt[key] = (depth, best, best_sq)
        return best, best_sq

    def quiesce(self, b, mv, alpha, beta):
        """Stand-pat search with capture extension."""
        self._evict()
        self.nodes += 1
        if self.nodes > self.budget_nodes or (time.time() - self.t0) > self.budget_time:
            raise Stop()
        key = b
        ms = self.mcache.get(key)
        if ms is None:
            ms = gen_moves(b)
            self.mcache[key] = ms
        ms = sorted(ms, key=lambda x: (-len(x[1]), -SQVAL[x[0]]))
        best = eval_static(b, mv)
        best_sq = None
        if best >= beta:
            return beta, None
        if best >= alpha:
            alpha = best
        for sq, fl in ms:
            nb = apply_move(b, sq, fl, mv)
            s = -self.quiesce(nb, 1 - mv, alpha, beta)
            if s >= beta:
                return beta, None
            if s > alpha:
                alpha = s
                best_sq = sq
        return alpha, best_sq

    def choose(self, b, mv):
        """Iterative deepening; returns the best square for ``mv``."""
        best_sq = None
        best_depth = 0
        for depth in range(1, 13):
            s, m = self.search(b, mv, depth)
            best_sq = m
            best_depth = depth
            if time.time() - self.t0 > self.budget_time:
                break
        return best_sq


# ---------------------------------------------------------------------------
# choose_move
# ---------------------------------------------------------------------------


def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3"."""
    b = parse_board(board)
    mv = (to_move or "").upper()
    if mv not in ("B", "W"):
        raise ValueError("bad to_move: %r" % to_move)
    st = Search()
    sq = st.choose(b, mv)
    return COLS[sq & 7] + str((sq >> 3) + 1)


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
                self._send(500, {"error": "%s: %s" % (type(e).__name__, e)})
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
    print("%s listening on port %d" % (PLAYER_NAME, port), file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()