"""Othello player: HTTP server + search engine (stdlib only).

Implements Player Protocol v1 (see PLAYER_SPEC.md).
The engine: legal move generation with full flip handling, negamax with
alpha-beta pruning, iterative deepening under a time budget, and an
evaluation that rewards disc count, corners and mobility.

Run locally:   PORT=8080 python player.py
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "flint-othello"
PLAYER_VERSION = "1.1"
AUTHOR_MODEL = "flint-1.1:40b-a2b-ctx256k"

# ---------------------------------------------------------------------------
# Board encoding helpers
# ---------------------------------------------------------------------------
EMPTY = 0
BLACK = 1
WHITE = 2
INF = 1 << 30

DIRS = ((-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1))

# Precomputed rays: RAYS[s] is a tuple of rays for square s; each ray is a
# tuple of square indices starting at s's neighbour in that direction.
RAYS = []
for _s in range(64):
    _r, _c = divmod(_s, 8)
    _rays = []
    for _dr, _dc in DIRS:
        _ray = []
        _rr, _cc = _r + _dr, _c + _dc
        while 0 <= _rr < 8 and 0 <= _cc < 8:
            _ray.append(_rr * 8 + _cc)
            _rr += _dr
            _cc += _dc
        _rays.append(tuple(_ray))
    RAYS.append(tuple(_rays))

# Positional value per square, from BLACK's perspective (higher = better
# for black).  Corners are worth a lot; the rest are worth 1 each.
VAL = [1] * 64
for _r, _c in ((0, 0), (0, 7), (7, 0), (7, 7)):
    VAL[_r * 8 + _c] = 10

CHARS = "abcdefgh"


class SearchTimeout(Exception):
    pass


def parse_board(board):
    """Convert the JSON board (list of 8 row strings) into a flat list of
    64 ints: index = r*8 + c, value 0 = empty, 1 = black, 2 = white."""
    b = []
    for row in board:
        if isinstance(row, str):
            chars = row
        else:
            chars = "".join(row)
        for ch in chars:
            if ch == '.':
                b.append(EMPTY)
            elif ch == 'B':
                b.append(BLACK)
            elif ch == 'W':
                b.append(WHITE)
            else:
                b.append(EMPTY)
    return b


def sq_name(s):
    return CHARS[s % 8] + str(s // 8 + 1)


def gen_flips(b, s, color):
    """For the empty square s, return the list of opponent disc indices
    that a move there would flip (empty list if the square is not
    playable)."""
    flips = []
    opp = 3 - color
    for ray in RAYS[s]:
        cnt = 0
        n = len(ray)
        while cnt < n and b[ray[cnt]] == opp:
            cnt += 1
        if cnt > 0 and cnt < n and b[ray[cnt]] == color:
            flips.extend(ray[:cnt])
    return flips


def legal_moves(b, color):
    """All legal moves for `color`: list of (s, flips)."""
    moves = []
    for s in range(64):
        if b[s] != EMPTY:
            continue
        f = gen_flips(b, s, color)
        if f:
            moves.append((s, f))
    return moves


def apply_move(b, s, flips, color):
    """Return a new board after playing square s with `color`, flipping
    the discs in `flips`."""
    nb = b[:]
    nb[s] = color
    for i in flips:
        nb[i] = color
    return nb


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(b):
    """Static evaluation from BLACK's perspective: disc count (each disc
    worth 1, sign by colour) plus positional values (corners worth 10)."""
    s = 0
    for i in range(64):
        v = b[i]
        if v == BLACK:
            s += VAL[i]
        elif v == WHITE:
            s -= VAL[i]
    return s


def leaf_value(b, color):
    """Value of a leaf position, expressed from the perspective of the
    side to move (`color`): positive is good for that side."""
    s = evaluate(b)
    return s if color == BLACK else -s


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3"."""
    start = time.monotonic()

    # time budget for the search (leave room for HTTP overhead)
    t = 5000.0
    if isinstance(request, dict):
        t = request.get("time_per_move_ms", 5000.0)
    try:
        t = float(t)
    except (TypeError, ValueError):
        t = 5000.0
    if t != t or t <= 0:
        t = 5000.0
    budget_ms = min(t * 0.4, max(t - 300.0, 500.0))
    deadline = start + budget_ms / 1000.0

    b = parse_board(board)
    color = BLACK if to_move == "B" else WHITE
    moves = legal_moves(b, color)
    if not moves:
        # Should not happen (the game master only asks when we have a
        # move), but be safe: play the opponent's first move if any.
        for m in legal_moves(b, 3 - color):
            return sq_name(m[0])
        return "d3"

    # move ordering heuristic: more flips first, then square index
    moves.sort(key=lambda m: (-len(m[1]), m[0]))

    def tick():
        if time.monotonic() > deadline:
            raise SearchTimeout()

    def search(b, color, depth, alpha, beta):
        tick()
        moves = legal_moves(b, color)
        if not moves:
            # pass, or game over
            if not legal_moves(b, 3 - color):
                return leaf_value(b, color)
            return -search(b, 3 - color, depth, -beta, -alpha)
        if depth <= 0:
            return leaf_value(b, color)
        # order moves: most flips first
        moves.sort(key=lambda m: (-len(m[1]), m[0]))
        best = -INF
        for (s, f) in moves:
            nb = apply_move(b, s, f, color)
            v = -search(nb, 3 - color, depth - 1, -beta, -alpha)
            if v > best:
                best = v
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best

    best_move = moves[0]
    best_val = None
    depth = 0
    max_depth = 12
    val = {}  # last search value per root move, for move ordering
    try:
        while depth < max_depth:
            if time.monotonic() > deadline:
                break
            depth += 1
            alpha = -INF
            for (s, f) in moves:
                nb = apply_move(b, s, f, color)
                v = -search(nb, 3 - color, depth - 1, -INF, -alpha)
                val[s] = v
                if best_val is None or v > best_val:
                    best_val = v
                    best_move = (s, f)
                if v > alpha:
                    alpha = v
            # order the next iteration's moves by previous values
            moves.sort(key=lambda m: -val[m[0]])
    except SearchTimeout:
        pass

    return sq_name(best_move[0])


# ---------------------------------------------------------------------------
# HTTP plumbing (from the template)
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