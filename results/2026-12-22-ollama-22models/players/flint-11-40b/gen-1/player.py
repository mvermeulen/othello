"""Othello player: alpha-beta search engine with a corner/mobility
evaluation, served over HTTP (Player Protocol v1).

Run locally:   PORT=8080 python player.py
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "flint-othello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "flint-1.1:40b-a2b-ctx256k"

# ---------------------------------------------------------------------------
# Board encoding helpers
# ---------------------------------------------------------------------------
EMPTY = 0
BLACK = 1
WHITE = -1
INF = 1 << 30

DIRS = ((-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1))


def _build_rays():
    """RAYS[pos] = tuple of rays; each ray is a tuple of square indices
    along one direction away from pos."""
    rays = []
    for pos in range(64):
        r, c = divmod(pos, 8)
        lst = []
        for dr, dc in DIRS:
            line = []
            rr, cc = r + dr, c + dc
            while 0 <= rr < 8 and 0 <= cc < 8:
                line.append(rr * 8 + cc)
                rr += dr
                cc += dc
            if line:
                lst.append(tuple(line))
        rays.append(tuple(lst))
    return tuple(rays)


RAYS = _build_rays()


def sq_name(pos):
    return "abcdefgh"[pos % 8] + str(pos // 8 + 1)


def parse_board(board):
    bd = [EMPTY] * 64
    for r in range(8):
        row = board[r]
        base = r * 8
        for c in range(8):
            ch = row[c]
            if ch == "B":
                bd[base + c] = BLACK
            elif ch == "W":
                bd[base + c] = WHITE
    return bd


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

def flips_for(board, pos, color):
    """Squares that would be flipped if `color` plays at empty `pos`."""
    res = []
    for ray in RAYS[pos]:
        line = []
        term = False
        for q in ray:
            v = board[q]
            if v == EMPTY:
                break
            if v == color:
                term = True
                break
            line.append(q)
        if term and line:
            res.extend(line)
    return res


def gen_moves(board, color):
    """All legal moves for `color`: list of (pos, flips)."""
    res = []
    for pos in range(64):
        if board[pos] == EMPTY:
            f = flips_for(board, pos, color)
            if f:
                res.append((pos, f))
    return res


def make_move(board, pos, flips, color):
    board[pos] = color
    for q in flips:
        board[q] = color


def unmake_move(board, pos, flips, color):
    board[pos] = EMPTY
    for q in flips:
        board[q] = -color


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
# Value of each square for a disc: corners are most valuable, then edges,
# then the inner squares.
SQW = [0.0] * 64
for _pos in range(64):
    _r, _c = divmod(_pos, 8)
    if _r in (0, 7) and _c in (0, 7):
        SQW[_pos] = 10.0
    elif _r in (0, 7) or _c in (0, 7):
        SQW[_pos] = 5.0
    else:
        SQW[_pos] = 1.0

# Mobility is worth a small amount relative to disc differences.
MOB_W = 2.0


def eval_value(board, to_move, m1):
    """Evaluation of `board` from the perspective of the side to move.

    m1: number of legal moves for to_move (or None to skip mobility).
    """
    d = 0.0
    for pos in range(64):
        v = board[pos]
        if v:
            if v > 0:
                d += SQW[pos]
            else:
                d -= SQW[pos]
    if to_move == BLACK:
        val = d
    else:
        val = -d
    if m1 is not None:
        m0 = len(gen_moves(board, -to_move))
        val += (m1 - m0) * MOB_W
    return val


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

class Timeout(Exception):
    pass


def _tick(cnt, deadline):
    cnt[0] += 1
    if not (cnt[0] & 0xFF) and time.monotonic() > deadline:
        raise Timeout()


def negamax(board, to_move, depth, alpha, beta, deadline, cnt):
    """Negamax with alpha-beta. Returns value from the perspective of
    `to_move`. Raises Timeout when the deadline passes."""
    _tick(cnt, deadline)
    moves = gen_moves(board, to_move)
    if not moves:
        if not gen_moves(board, -to_move):
            # neither side can move: game over
            return eval_value(board, to_move, 0)
        # pass: the turn passes to the opponent; negate the value
        return -negamax(board, -to_move, depth - 1, -beta, -alpha,
                        deadline, cnt)
    if depth <= 0:
        return eval_value(board, to_move, len(moves))
    # move ordering: more flips first
    if len(moves) > 1:
        moves.sort(key=lambda m: -len(m[1]))
    a = alpha
    for pos, flips in moves:
        make_move(board, pos, flips, to_move)
        v = -negamax(board, -to_move, depth - 1, -beta, -a,
                      deadline, cnt)
        unmake_move(board, pos, flips, to_move)
        if v > a:
            a = v
        if a >= beta:
            break
    return a


def root_search(board, color, root_moves, depth, deadline, cnt, prev_vals):
    """Search the given root moves at the given depth; returns
    (best_pos, best_v)."""
    opp = -color
    # order root moves: most flips first, then previous iteration values
    root_moves = sorted(root_moves,
                        key=lambda m: (-len(m[1]), -prev_vals.get(m[0], 0.0)))
    a = -INF
    best_pos = None
    best_v = -INF
    for pos, flips in root_moves:
        make_move(board, pos, flips, color)
        v = -negamax(board, opp, depth - 1, -INF, -a,
                      deadline, cnt)
        unmake_move(board, pos, flips, color)
        if v > best_v:
            best_v = v
            best_pos = pos
        if v > a:
            a = v
    return best_pos, best_v


# ---------------------------------------------------------------------------
# choose_move
# ---------------------------------------------------------------------------

def choose_move(board, to_move, request):
    bd = parse_board(board)
    color = BLACK if to_move == "B" else WHITE
    try:
        limit = int(request.get("time_per_move_ms", 5000))
    except (TypeError, ValueError):
        limit = 5000
    if limit <= 0:
        limit = 5000
    t0 = time.monotonic()
    # keep a safety margin: search only for ~70% of the limit
    deadline = t0 + min(limit / 1000.0 * 0.7, 3.5)

    moves = gen_moves(bd, color)
    if not moves:
        lm = request.get("legal_moves")
        if isinstance(lm, list) and lm:
            return lm[0]
        for pos in range(64):
            if bd[pos] == EMPTY:
                return sq_name(pos)
        return "d3"

    cnt = [0]
    prev_vals = {}
    best = None
    prev_pos = None
    same_streak = 0
    depth = 0
    max_depth = 16
    while depth < max_depth and time.monotonic() < deadline:
        depth += 1
        try:
            pos, v = root_search(bd, color, moves, depth, deadline, cnt,
                                 prev_vals)
        except Timeout:
            break
        if pos is not None:
            if pos == prev_pos:
                same_streak += 1
            else:
                prev_pos = pos
                same_streak = 0
            best = pos
            prev_vals[pos] = v
            # stop once the choice has been stable for a few depths
            if same_streak >= 2:
                break

    if best is None:
        best = moves[0][0]
    return sq_name(best)


# ---------------------------------------------------------------------------
# HTTP plumbing (unchanged from the template)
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
