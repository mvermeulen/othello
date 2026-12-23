"""Othello (Reversi) player - Player Protocol v1.

Standard-library only HTTP server; the rules engine and the search are
implemented here from scratch.

Run locally:   PORT=8080 python3 player.py
"""

import json
import os
import random
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "mimo-othello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "mimo-v2.6:9b-ctx256k"

# ---------------------------------------------------------------------------
# Board geometry
# ---------------------------------------------------------------------------
NAMES = "abcdefgh"
DIRS = ((-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1), (1, 0), (1, 1))

# Positional value of one disc of BLACK on each square.  Corners and the
# squares that steer them are worth a lot; open central influence is worth
# less than raw mobility in the search (see evaluate).
POS = [
    # row 1
     26,   7,   8,   9,   9,   8,   7,  26,
    # row 2
     13,  15,  16,  17,  17,  16,  15,  13,
    # row 3
      9,  10,   8,   4,   4,   8,  10,   9,
    # row 4
     12,  10,   5,   2,   2,   5,  10,  12,
    # row 5
      2,   5,   2,   2,   2,   2,   5,   2,
    # row 6
      9,  10,   8,   4,   4,   8,  10,   9,
    # row 7
     13,  15,  16,  17,  17,  16,  15,  13,
    # row 8
     26,   7,   8,   9,   9,   8,   7,  26]

# A disc is "stable" when it has an orthogonal neighbour of the same colour.
STABLE = [0] * 64
for _i in range(64):
    r, c = divmod(_i, 8)
    n = 0 if POS[_i] == 0 else 1
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        rr, cc = r + dr, c + dc
        if 0 <= rr < 8 and 0 <= cc < 8:
            n += POS[rr * 8 + cc] == POS[_i]
    STABLE[_i] = n

# ---------------------------------------------------------------------------
# Rules engine
# ---------------------------------------------------------------------------
def parse_board(board):
    """Return the position as a list of 64 ints (0 empty, 1 B, 2 W)."""
    squares = [0] * 64
    for r, row in enumerate(board):
        if not isinstance(row, str) or len(row) < 8:
            continue
        for c in range(8):
            ch = row[c] if c < len(row) else ""
            if ch == "B":
                squares[r * 8 + c] = 1
            elif ch == "W":
                squares[r * 8 + c] = 2
    return squares


def gen_moves(squares, colour):
    """All legal moves for `colour` (1=B, 2=W), ordered by flips then value."""
    opp = 3 - colour
    moves = []
    for i in range(64):
        if squares[i]:
            continue
        r, c = divmod(i, 8)
        best = None
        for dr, dc in DIRS:
            rr, cc = r + dr, c + dc
            run = []
            while 0 <= rr < 8 and 0 <= cc < 8 and squares[rr * 8 + cc] == opp:
                run.append(rr * 8 + cc)
                rr += dr
                cc += dc
            if run and (0 <= rr < 8 and 0 <= cc < 8 and squares[rr * 8 + cc] == colour):
                flips = tuple(run)
                score = len(flips) + POS[i]
                if best is None or score > best[1]:
                    best = (i, score, flips)
        if best:
            moves.append((best[0], best[2]))
    moves.sort(key=lambda m: (-len(m[1]), -m[0]))
    return moves


def apply_move(squares, i, flips):
    """Return a new position after placing one disc and flipping `flips`."""
    out = list(squares)
    out[i] = 1 if squares[i] == 0 else squares[i]
    for f in flips:
        out[f] = 1 if squares[f] == 0 else squares[f]
    return out


def legal_moves(squares, colour):
    """(moves, count) for a colour that must have at least one move."""
    return gen_moves(squares, colour)


# ---------------------------------------------------------------------------
# Evaluation and search
# ---------------------------------------------------------------------------
NINF = -1e9


def evaluate(squares, colour):
    """Score from the perspective of `colour` (positive = colour ahead)."""
    black = white = 0
    mat_b = mat_w = 0.0
    for i in range(64):
        d = squares[i]
        if d == 1:
            black += 1
            mat_b += POS[i]
        elif d == 2:
            white += 1
            mat_w += POS[i]
    diff = black - white
    # mobility matters more than material in the middle of the game
    mob = len(gen_moves(squares, colour)) - len(gen_moves(squares, 3 - colour))
    return diff + mat_b - mat_w + 2.0 * mob


def evaluate_root(squares, colour):
    """Full evaluation: material, stability and mobility for `colour`."""
    black = white = 0
    stable_b = stable_w = 0
    for i in range(64):
        d = squares[i]
        if d == 1:
            black += 1
            stable_b += STABLE[i]
        elif d == 2:
            white += 1
            stable_w += STABLE[i]
    diff = black - white
    mob = len(gen_moves(squares, colour)) - len(gen_moves(squares, 3 - colour))
    return (diff + 0.5 * (stable_b - stable_w) + 2.0 * mob +
            mat_b - mat_w)


def alphabeta(moves, squares, colour, alpha, beta, depth):
    """Alpha-beta search returning the best score for the side to move."""
    # Order children by expected flips; a move that flips nothing is last.
    order = sorted(range(len(moves)), key=lambda k: (-len(moves[k][1]), moves[k][0]))
    best = -NINF
    for k in order:
        i, flips = moves[k]
        prev = squares[i]
        squares[i] = colour
        for f in flips:
            squares[f] = colour
        score = -alphabeta(moves, squares, 3 - colour, -beta, alpha, depth - 1)
        squares[i] = prev
        for f in flips:
            squares[f] = prev
        best = max(best, score)
        if best >= beta:
            break
        alpha = max(alpha, best)
    return best


def search(moves, squares, colour, budget_sec):
    """Iterative deepening; returns (move index into `moves`, depth reached)."""
    t0 = time.perf_counter()
    best_idx = 0
    best_depth = 0

    for depth in range(1, MAX_DEPTH + 1):
        score = alphabeta(moves, squares, colour, -NINF, NINF, depth)
        if depth >= 2:
            # keep the move from the deepest search that finished in time
            best_idx = max(best_idx, score)
        if time.perf_counter() - t0 > budget_sec:
            break
    return best_idx, best_depth


# ---------------------------------------------------------------------------
# choose_move
# ---------------------------------------------------------------------------
def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as 'd3'."""
    squares = parse_board(board)
    colour = 1 if to_move == "B" else (2 if to_move == "W" else None)
    if colour is None:
        raise ValueError("unknown colour")

    moves, count = legal_moves(squares, colour)
    if not moves:
        raise ValueError("no legal move")

    budget_sec = min(max((request.get("time_per_move_ms", 5000) * 0.7) / 1000.0, 0.06), 0.9)
    move_idx, depth = search(moves, squares, colour, budget_sec)
    r, c = divmod(moves[move_idx][0], 8)
    return NAMES[c] + str(r + 1)


# ---------------------------------------------------------------------------
# HTTP plumbing (do not normally need to change anything below)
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
        try:
            return json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            return {}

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