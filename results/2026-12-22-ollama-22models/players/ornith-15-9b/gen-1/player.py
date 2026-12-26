"""Othello player.

Implements the HTTP side of Player Protocol v1 (see PLAYER_SPEC.md) using
only the Python standard library, plus a self-contained Othello engine and an
alpha-beta search with iterative deepening.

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
# Bitboard helpers
# ---------------------------------------------------------------------------
# Square index s = r*8 + c, where r is the row (0..7, rank 1..8) and c is the
# column (0..7, letter a..h).  Bit s of the integer is the square's disc:
#   1 -> black, 0 -> white.
COLS = "abcdefgh"
FULL = (1 << 64) - 1

# Direction vectors (dr, dc).
DIRS = ((-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1))

# Classic positional weight table (black-positive).  Index s = r*8 + c.
_W = [
    -100, -20, 10,  5,  5, 10, -20, -100,
    -20, -50, -2, -1, -1, -2, -50, -20,
     10,  -2, 10,  5,  5, 10,  -2,  10,
     5,   -1,  5,  3,  3,  5,  -1,   5,
     5,   -1,  5,  3,  3,  5,  -1,   5,
     10,  -2, 10,  5,  5, 10,  -2,  10,
    -20, -50, -2, -1, -1, -2, -50, -20,
   -100, -20, 10,  5,  5, 10, -20, -100,
]
WEIGHT = tuple(_W)

DISC_BIAS = 1          # tiny endgame disc-count bias (evaluated from black's view)
MOBILITY_W = 7         # weight of a mobility advantage (from the mover's view)


def square_name(s):
    r = s >> 3
    c = s & 7
    return COLS[c] + str(r + 1)


def on_board(r, c):
    return 0 <= r < 8 and 0 <= c < 8


# ---------------------------------------------------------------------------
# Move generation / application
# ---------------------------------------------------------------------------
def generate(board, player):
    """Return a list of (heuristic_score, square) for every legal move of
    `player`.  `score` is the set of discs that would be flipped (black-positive).
    Moves are returned sorted by score descending (good ordering for search)."""
    opp = 1 - player
    out = []
    for s in range(64):
        if (board >> s) & 1:
            continue
        r = s >> 3
        c = s & 7
        flip = 0
        for dr, dc in DIRS:
            line = 0
            nr, nc = r + dr, c + dc
            while on_board(nr, nc):
                bit = nr * 8 + nc
                b = (board >> bit) & 1
                if b == opp:
                    line |= (1 << bit)
                elif b == player:
                    if line:
                        flip |= line
                        line = 0
                    break
                else:
                    break
        if flip:
            out.append((flip, s))
    out.sort(key=lambda x: -x[0])
    return out


def apply(board, player, s):
    """Play `player`'s disc at square `s` and flip everything it touches.
    Returns the new board integer."""
    opp = 1 - player
    r = s >> 3
    c = s & 7
    new = board | (1 << s)
    for dr, dc in DIRS:
        line = 0
        nr, nc = r + dr, c + dc
        while on_board(nr, nc):
            bit = nr * 8 + nc
            b = (new >> bit) & 1
            if b == opp:
                line |= (1 << bit)
            elif b == player:
                if line:
                    new |= line
                    line = 0
                break
            else:
                break
        new |= line
    return new


def count_discs(board, player):
    return bin(board & player).count("1")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(board, player):
    """Value of `board` from `player`'s perspective (positive = good for player)."""
    pos = 0
    bcount = 0
    for s in range(64):
        if (board >> s) & 1:
            pos += WEIGHT[s]
            bcount += 1
    # mobility advantage from the mover's perspective
    mb = len(generate(board, player)) - len(generate(board, 1 - player))
    v = pos + DISC_BIAS * bcount + MOBILITY_W * mb
    return v if player == 1 else -v


# ---------------------------------------------------------------------------
# Search (negamax with alpha-beta + transposition table + iterative deepening)
# ---------------------------------------------------------------------------
NEG_INF = -(1 << 30)
POS_INF = (1 << 30)

# Transposition table: maps (board, depth) -> (score, flag) with flag in
# {0=exact, 1=lower bound, 2=upper bound}.  Reset per move.
_tt = {}


def _clear_tt():
    _tt.clear()


def negamax(board, player, depth, alpha, beta):
    """Return the value of `board` from `player`'s perspective."""
    key = (board, depth)
    hit = _tt.get(key)
    if hit is not None:
        score, flag = hit
        if flag == 0:
            return score
        if flag == 1 and score > alpha:
            alpha = score
        if flag == 2 and score < beta:
            beta = score
        if alpha >= beta:
            return score

    if board == FULL or board == 0:
        # game over: score from the side-to-move's perspective
        b = count_discs(board, 1)
        w = 36 - b
        score = (b - w) if player == 1 else (w - b)
        _tt[key] = (score, 0)
        return score

    moves = generate(board, player)
    if not moves:
        # current player passes; opponent moves on the same board
        return negamax(board, 1 - player, depth - 1, alpha, beta)

    if depth == 0:
        val = evaluate(board, player)
        _tt[key] = (val, 0)
        return val

    best = NEG_INF
    alpha_orig = alpha
    for score, s in moves:
        nb = apply(board, player, s)
        val = -negamax(nb, 1 - player, depth - 1, -beta, -alpha)
        if val > best:
            best = val
            if val > alpha:
                alpha = val
                _tt[key] = (alpha, 1)  # optimistic lower bound
        if alpha >= beta:
            _tt[key] = (best, 2)  # pruning bound
            break

    if key not in _tt:
        _tt[key] = (best, 0)
    return best


def best_move(board, player, deadline):
    """Return the best square for `player` before `deadline` (a monotonic time)."""
    _clear_tt()
    alpha = NEG_INF
    beta = POS_INF
    best_score = 0
    best_move_s = None
    depth = 0
    while True:
        depth += 1
        t0 = time.monotonic()
        if t0 >= deadline:
            break
        try:
            _, best_s, score = _search_to_depth(board, player, depth,
                                                alpha, beta)
            best_score = score
            best_move_s = best_s
        except (RecursionError, TimeoutError):
            if best_move_s is not None:
                break
            if t0 >= deadline:
                break
            continue
        if t0 >= deadline:
            break
    return best_move_s


def _search_to_depth(board, player, depth, alpha, beta):
    """Run negamax to a fixed depth, returning (best_score, best_square, value)."""
    moves = generate(board, player)
    if not moves:
        return 0, None, 0
    val = negamax(board, player, depth, alpha, beta)
    # find the move achieving `val`
    best_s = None
    best_local = NEG_INF
    for score, s in moves:
        nb = apply(board, player, s)
        v = -negamax(nb, 1 - player, depth - 1, -beta, -alpha)
        if v > best_local:
            best_local = v
            best_s = s
    return best_local, best_s, val


# ---------------------------------------------------------------------------
# choose_move
# ---------------------------------------------------------------------------
def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3"."""
    if not isinstance(board, list) or len(board) != 8 or any(
            len(r) != 8 for r in board):
        raise ValueError("bad board")
    for r in board:
        for ch in r:
            if ch not in "BW." and ch != "\u2024" and ch != "\u2025":
                raise ValueError("bad char")

    # Build the bitboard from the 8x8 string grid.
    bb = 0
    for r in range(8):
        line = board[r]
        for c in range(8):
            ch = line[c]
            if ch == "B":
                bb |= 1 << (r * 8 + c)
            # 'W' and '.' map to bit 0

    player = 1 if to_move == "B" else 0

    # Honour an explicit legal-moves hint only if present and valid.
    lm = request.get("legal_moves")
    if lm:
        hint = _parse_moves(lm)
        if hint is not None:
            # Intersect with our own legality and prefer hint order.
            own = set(s for _, s in generate(board, player))
            hinted = [s for s in hint if s in own]
            if hinted:
                return COLS[ hinted[0] & 7] + str(hinted[0] >> 3 + 1)

    deadline = time.monotonic() + (float(request.get("time_per_move_ms", 5000)) / 1000.0) * 0.85
    s = best_move(bb, player, deadline)
    if s is None:
        # Fallback (should never happen: we are only called when we can move).
        for _, s in generate(bb, player):
            return COLS[s & 7] + str(s >> 3 + 1)
    return COLS[s & 7] + str(s >> 3 + 1)


def _parse_moves(squares):
    """Parse a list of square names into square indices; return [] on any error."""
    out = []
    try:
        for sq in squares:
            if len(sq) != 2:
                return []
            col = COLS.index(sq[0])
            row = int(sq[1]) - 1
            if row < 0 or row > 7:
                return []
            out.append(row * 8 + col)
    except (ValueError, IndexError):
        return []
    return out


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
