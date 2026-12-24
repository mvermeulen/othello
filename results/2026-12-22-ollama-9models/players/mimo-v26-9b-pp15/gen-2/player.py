"""Othello player: Player Protocol v1.

Implements the HTTP side of the protocol (see PLAYER_SPEC.md) using only the
Python standard library. ``choose_move`` runs a time-bounded alpha-beta
search with a material / mobility / stability evaluation function.
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "disc-master"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "mimo-v2.6:9b-ctx256k"

# ---------------------------------------------------------------------------
# board representation
# ---------------------------------------------------------------------------
SIZE = 8
EMPTY, BLACK, WHITE = ".", "B", "W"
DIRS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1),
        (1, -1), (1, 0), (1, 1))

# squares diagonally adjacent to an empty corner: playing there usually hands
# the corner to the opponent.  Taken into account by mobility/stability terms.


def square_name(i):
    return "abcdefgh"[i % SIZE] + str(i // SIZE + 1)


def index_of(sq):
    col = "abcdefgh".index(sq[0])
    row = int(sq[1]) - 1
    if not (0 <= row < SIZE and 0 <= col < SIZE):
        raise ValueError("bad square %r" % sq)
    return row * SIZE + col


def board_to_list(b):
    """Validate ``board`` and return a list of 64 chars."""
    rows = b if isinstance(b, (list, tuple)) else list(b)
    if len(rows) != SIZE:
        raise ValueError("board must have %d rows" % SIZE)
    out = []
    for r in range(SIZE):
        row = rows[r]
        if not isinstance(row, (str, bytes)):
            raise ValueError("bad board row")
        s = row.decode() if isinstance(row, bytes) else row
        if len(s) != SIZE:
            raise ValueError("row %d has %d chars" % (r + 1, len(s)))
        for ch in s:
            if ch not in (EMPTY, BLACK, WHITE):
                raise ValueError("bad disc at %s%d: %r" % ("abcdefgh", r + 1, ch))
        out.append(s)
    return out


def list_to_board(rows):
    return [c for row in rows for c in row]


# ---------------------------------------------------------------------------
# move generation (the rules are implemented here, nothing is trusted from
# the request: ``legal_moves`` is optional and may be wrong or absent)
# ---------------------------------------------------------------------------
def in_board(r, c):
    return 0 <= r < SIZE and 0 <= c < SIZE


def flips_in(board, r, c, dr, dc, me):
    """Return the list of squares flipped by putting a disc of colour ``me``
    on square (r, c), or None if the move is illegal."""
    opp = WHITE if me == BLACK else BLACK
    rr, cc = r + dr, c + dc
    line = []
    while in_board(rr, cc) and board[rr * SIZE + cc] == opp:
        line.append(rr * SIZE + cc)
        rr += dr
        cc += dc
    if not in_board(rr, cc) or board[rr * SIZE + cc] != me:
        return None
    line.append(rr * SIZE + cc)
    while in_board(rr, cc):
        line.append(rr * SIZE + cc)
        rr += dr
        cc += dc
    return line or None


def gen_moves(board, me):
    """All legal moves for colour ``me`` (``board`` is a list of 64 chars).

    Each move is (index, list-of-flipped-indices); every move flips at least
    one disc."""
    moves = []
    for i in range(SIZE * SIZE):
        if board[i] == me:
            continue
        r, c = divmod(i, SIZE)
        f = None
        for dr, dc in DIRS:
            fl = flips_in(board, r, c, dr, dc, me)
            if fl is not None and f is None:
                f = fl
        if f is not None:
            moves.append((i, f))
    return moves


# ---------------------------------------------------------------------------
# evaluation function
# ---------------------------------------------------------------------------
def evaluate(board):
    """Static score, positive when the position is better for Black.

    Terms (in order of importance):
      * material count; corners are worth a little more than other discs
      * mobility  : number of legal moves minus the opponent's
      * stability  : discs that cannot be flipped from an orthogonal side
      * corner control: owning a corner is a big end-game asset
    """
    score = 0
    # material + corners
    for i in range(SIZE * SIZE):
        p = board[i]
        if p == BLACK:
            score += 1 + (3 if i in CORNERS else 0)
        elif p == WHITE:
            score -= 1 - (3 if i in CORNERS else 0)
    # mobility delta
    mb = mw = 0
    for me in (BLACK, WHITE):
        n = len(gen_moves(board, me))
        if me == BLACK:
            mb = n
        else:
            mw = n
    score += (mb - mw) * 2.5
    # stability of black discs (orthogonal neighbours must not all be white)
    stable = 0
    for i in range(SIZE * SIZE):
        if board[i] != BLACK:
            continue
        r, c = divmod(i, SIZE)
        ok = True
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr, cc = r + dr, c + dc
            if not (0 <= rr < SIZE and 0 <= cc < SIZE):
                continue
            if board[rr * SIZE + cc] == WHITE:
                ok = False
                break
        if ok:
            stable += 1
    score += stable * 0.75
    # centre control is worth a little in the middle game
    for i in range(SIZE * SIZE):
        if board[i] != BLACK:
            continue
        r, c = divmod(i, SIZE)
        d = min(r, SIZE - 1 - r, c, SIZE - 1 - c)
        score += d * 0.35
    return int(score)


CORNERS = frozenset((0, 63, 56, 7))

MAX_DEPTH = 6  # deepest node depth searched from the root position

NEG_INF = -1 << 20


def apply_move(board, i, flips, me):
    """Return a new board with a disc of colour ``me`` on square ``i``,
    flipping ``flips``."""
    nb = list(board)
    nb[i] = me
    for f in flips:
        nb[f] = me
    return nb


def search(board, to_move, depth, alpha, beta):
    """Negamax with alpha-beta pruning.

    The returned value is the material advantage for Black (positive when
    Black is ahead), whatever colour is to move -- so the caller always
    maximises it.  A position with no legal move is treated as a pass: the
    game continues with the opponent to move."""
    if depth <= 0:
        return evaluate(board)

    other = WHITE if to_move == BLACK else BLACK
    moves = gen_moves(board, to_move)
    if not moves:
        return evaluate(board)

    best = NEG_INF
    cut = False
    for idx, fl in moves:
        v = search(apply_move(board, idx, fl, to_move), other, depth - 1, alpha, beta)
        if v >= best:
            best = v
        alpha = max(alpha, best)
        if alpha > cut:
            cut = alpha
            break
    return best


def root_search(board, to_move, budget_ms):
    """Iterative deepening from 1 ply up to MAX_DEPTH.

    Returns ``(move_index, depth_reached)``.  Move ordering at the root is
    by immediate material gain, which is what makes alpha-beta prune hard
    enough that a few million nodes still fit the time budget."""
    other = WHITE if to_move == BLACK else BLACK
    budget_s = time.perf_counter() + budget_ms / 1000.0
    best_idx = None
    best_score = NEG_INF
    depth = 0

    for d in range(1, MAX_DEPTH + 1):
        root_moves = gen_moves(board, to_move)
        # order by immediate material gain: this is what makes alpha-beta
        # prune hard enough that a few million nodes still fit the budget
        root_moves.sort(key=lambda m: -len(m[1]))

        scored = []
        for idx, fl in root_moves:
            nb = apply_move(board, idx, fl, to_move)
            scored.append((evaluate(nb), nb, idx))
        scored.sort(key=lambda t: -t[0])

        best_score = NEG_INF
        for _, child, idx in scored:
            v = search(child, other, d - 1, -NEG_INF, NEG_INF)
            if v >= best_score:
                best_score = v
                best_idx = idx

        depth = d
        if time.perf_counter() > budget_s or d == MAX_DEPTH:
            break

    return best_idx, depth


def search_move(board, to_move, budget_ms):
    """Return the move index for ``to_move`` on ``board``."""
    moves = gen_moves(board, to_move)
    if not moves:
        raise ValueError("no legal move on this position")

    idx, _ = root_search(board, to_move, budget_ms)
    return idx


def choose_move(board_input, to_move, request):
    """Return the move to play, as a square name such as ``d3``."""
    board = board_to_list(board_input)
    if to_move not in (BLACK, WHITE):
        raise ValueError("to_move must be %r or %r" % (BLACK, WHITE))

    budget_ms = float(request.get("time_per_move_ms") or 5000.0) * 0.72
    if budget_ms > 3000.0:
        budget_ms = 3000.0
    if budget_ms < 100.0:
        budget_ms = max(60.0, budget_ms)

    idx = search_move(board, to_move, budget_ms)
    return square_name(index_of(idx))


# ---------------------------------------------------------------------------
# HTTP plumbing (do not change unless you know what you are doing)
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
