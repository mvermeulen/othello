"""Othello player: Player Protocol v1.

Implements the HTTP side of Player Protocol v1 (see PLAYER_SPEC.md) using only
the Python standard library, plus a self-contained Othello engine (move
validation, flipping) and an alpha-beta search with iterative deepening.

Run locally:   PORT=8080 python player.py
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "ornith-othello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "ornith-1.5:9b-ctx256k"  # the model that wrote this player


# ---------------------------------------------------------------------------
# Board representation (bitboards)
#
# A bit index is `r*8 + c`, where r is the row (0..7, i.e. rank 1..8) and c is
# the column (0..7, i.e. letter a..h).  So board square "abcdefgh"[c] + str(r+1)
# corresponds to bit index r*8+c.  This matches the specification's encoding.
# ---------------------------------------------------------------------------

COLOR_BLACK = 1
COLOR_WHITE = 0

# The 8 directions as integer deltas for a `r*8 + c` indexing scheme.
DIRS = (8, 9, 16, 17, -9, -17, -16, -1)

# Precomputed constants.
FULL = 0
for _r in range(8):
    for _c in range(8):
        FULL |= 1 << (_r * 8 + _c)

COLOR_BITSET = {
    COLOR_BLACK: 0xFF_FF_FF_FF,
    COLOR_WHITE: 0xFF_00_00_00,
}

# Position weight table (classic Othello style).  Corners are very valuable and
# are handled with an explicit large bonus.  Squares diagonally adjacent to an
# empty corner (b2, g2, b7, g7) naturally score low in this table.
_WEIGHT_GRID = [
    [2, 2, 2, 2, 2, 2, 2, 2],
    [2, 4, 4, 4, 4, 4, 4, 4],
    [2, 4, 5, 5, 5, 5, 5, 4],
    [2, 5, 5, 5, 5, 5, 5, 5],
    [2, 5, 5, 5, 5, 5, 5, 5],
    [2, 4, 5, 5, 5, 5, 5, 4],
    [2, 4, 4, 4, 4, 4, 4, 4],
    [2, 2, 2, 2, 2, 2, 2, 2],
]

WEIGHTS = []
for _r in range(8):
    for _c in range(8):
        v = int(_WEIGHT_GRID[_r][_c]) * 10
        if (_r, _c) in ((0, 0), (0, 7), (7, 0), (7, 7)):  # corners
            v += 1000
        WEIGHTS.append(v)

CORNER_MASK = 1 << (0 * 8 + 0) | 1 << (0 * 8 + 7) | 1 << (7 * 8 + 0) | 1 << (7 * 8 + 7)

# Tunable evaluation constants.
DISC_WEIGHT = 1
MOBILITY_WEIGHT = 6


def decode(rows):
    """Decode the 8-row board into two bitsets: black bits and white bits."""
    bblack = 0
    bwhite = 0
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            bit = 1 << (r * 8 + c)
            if ch == "B":
                bblack |= bit
            elif ch == "W":
                bwhite |= bit
            # '.' is empty; anything else is ignored.
    return bblack, bwhite


def valid_moves(board, color):
    """Return a list of legal move bit indices for `color` on `board`.

    A move is legal if it flips at least one opponent disc (the game master
    handles passes, so we never need to return them here).
    """
    opp = color ^ 1
    empties = FULL & ~(board & COLOR_BITSET[color]) & ~(board & COLOR_BITSET[opp])
    moves = []
    b = empties
    while b:
        low = b & (-b)
        p = low.bit_length() - 1
        placed = board | low
        flipped = False
        for d in DIRS:
            n = p + d
            while (n & FULL) and (((board >> n) & 1) == ((COLOR_BITSET[opp] >> n) & 1)):
                flipped = True
                placed |= (1 << n)
                n += d
                if (placed >> n) & 1:
                    break
        if flipped:
            moves.append(p)
        b ^= low
    return moves


def apply_move(board, move, color):
    """Place a disc of `color` at `move` and flip all bracketed opponent discs."""
    opp = color ^ 1
    placed = board | (1 << move)
    for d in DIRS:
        n = move + d
        while (n & FULL) and (((board >> n) & 1) == ((COLOR_BITSET[opp] >> n) & 1)):
            placed |= (1 << n)
            n += d
    return placed


def evaluate(board, to):
    """Static evaluation of `board`, positive when favorable to player `to`.

    Counts discs and sums position weights relative to `to` vs the opponent.
    """
    opp = to ^ 1
    Sb = board & COLOR_BITSET[to]
    Ob = board & COLOR_BITSET[opp]

    disc = Sb.bit_count() - Ob.bit_count()

    pos = 0
    b = Sb
    while b:
        low = b & (-b)
        idx = low.bit_length() - 1
        pos += WEIGHTS[idx]
        b ^= low
    b = Ob
    while b:
        low = b & (-b)
        idx = low.bit_length() - 1
        pos -= WEIGHTS[idx]
        b ^= low

    mob = len(valid_moves(board, to)) - len(valid_moves(board, opp))

    return disc * DISC_WEIGHT + pos + mob * MOBILITY_WEIGHT


def alpha_beta(board, color, depth, alpha, beta):
    """Negamax alpha-beta.  Score is relative to the player `color` to move."""
    moves = valid_moves(board, color)
    if depth == 0 or not moves:
        return evaluate(board, color)

    best = -1 << 30
    best_move = moves[0]
    for m in moves:
        nb = apply_move(board, m, color)
        val = -alpha_beta(nb, color ^ 1, depth - 1, -beta, -alpha)
        if val > best:
            best = val
            best_move = m
        if best > alpha:
            alpha = best
            if alpha >= beta:
                break
    return best, best_move


def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3"."""
    try:
        bblack, bwhite = decode(list(board))
        tm = COLOR_BLACK if to_move.upper() == "B" else COLOR_WHITE

        my_moves = valid_moves(board, tm)
        if not my_moves:
            # Should never happen (we are only asked when we can move).
            return None

        best_score = -1 << 30
        best_move = my_moves[0]

        deadline = time.monotonic() + 4.5
        depth = 0
        while True:
            score, move = alpha_beta(board, tm, depth, -1 << 30, 1 << 30)
            if move is not None:
                best_score = score
                best_move = move
            if time.monotonic() >= deadline:
                break
            depth += 1

        return _to_name(best_move)
    except Exception as e:  # never crash -> would lose the game
        try:
            bblack, bwhite = decode(list(board))
            for color in (COLOR_BLACK, COLOR_WHITE):
                m = valid_moves(board, color)
                if m:
                    return _to_name(m[0])
        except Exception:
            pass
        return None


def _to_name(move):
    """Convert a bit index to the square name 'a1'..'h8'.  `move` is a bit index."""
    r = move // 8
    c = move % 8
    return "abcdefgh"[c] + str(r + 1)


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
