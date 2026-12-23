"""Othello player: implements the Player Protocol v1 HTTP server using only
the Python standard library. Implements ``choose_move`` with alpha-beta search,
mobility and corner control in the evaluation function.

Run locally:   PORT=8080 python player.py
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

COLS = "abcdefgh"
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))

PLAYER_NAME = "swift-dove"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "ornith-1.5:9b-ctx256k"


# ---------------------------------------------------------------------------
# Board helpers
# ---------------------------------------------------------------------------

def in_bounds(r, c):
    return 0 <= r < 8 and 0 <= c < 8


def sq_name(r, c):
    return COLS[c] + str(r + 1)


def parse_board(board):
    """Return an 8x8 int grid (0 empty, 1 B, 2 W). Validates the input."""
    if not isinstance(board, list) or len(board) != 8:
        raise ValueError("board must be a list of 8 rows")
    grid = []
    for r, row in enumerate(board):
        if not isinstance(row, str) or len(row) != 8:
            raise ValueError("each row must be 8 chars")
        gs = []
        for ch in row:
            if ch == 'B':
                gs.append(1)
            elif ch == 'W':
                gs.append(2)
            elif ch == '.':
                gs.append(0)
            else:
                raise ValueError(f"invalid char {ch!r}")
        grid.append(gs)
    return grid


def opponent(color):
    return 3 - color


# ---------------------------------------------------------------------------
# Move generation
# ---------------------------------------------------------------------------

def flips(grid, r, c, color):
    """Return the list of (r,c) squares flipped by placing `color` at (r,c).
    Returns [] if the move is illegal."""
    if grid[r][c] != 0:
        return []
    opp = opponent(color)
    result = []
    for dr, dc in DIRS:
        line = []
        rr, cc = r + dr, c + dc
        while in_bounds(rr, cc) and grid[rr][cc] == opp:
            line.append((rr, cc))
            rr += dr
            cc += dc
        if line and in_bounds(rr, cc) and grid[rr][cc] == color:
            result.extend(line)
    return result


def legal_moves(grid):
    moves = []
    for r in range(8):
        row = grid[r]
        for c in range(8):
            if row[c] == 0:
                f = flips(grid, r, c, 1)
                if f:
                    moves.append(sq_name(r, c))
    return moves


def parse_move(move):
    """Return (r, c) or None if not a valid square name."""
    if not isinstance(move, str) or len(move) != 2:
        return None
    col = move[0]
    row = move[1]
    if col in COLS and row in "12345678":
        return (int(row) - 1, COLS.index(col))
    return None


def apply_move(grid, move, color):
    r, c = parse_move(move)
    new_grid = [row[:] for row in grid]
    new_grid[r][c] = color
    for fr, fc in flips(new_grid, r, c, color):
        new_grid[fr][fc] = color
    return new_grid


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

CORNERS = {"a1", "h1", "a8", "h8"}

PATTERN_WEIGHTS = {
    "CC": 1000,   # corner-corner (both mine)
    "EC": -50,    # empty adjacent to corner (mine about to take corner?)
    "CE": -20,    # corner adjacent to empty
    "EE": 90,     # empty-empty near corner
    "PE": -30,    # piece adjacent to empty
    "EP": 30,     # empty adjacent to piece
    "PP": 40,     # piece-piece
}


def evaluate(grid, color):
    """Score from `color`'s perspective (positive = good for `color`)."""
    b = w = 0
    for row in grid:
        for v in row:
            b += v == 1
            w += v == 2

    # Disc difference dominates the endgame.
    score = (w - b) * 1

    # Corner control: corners are worth a fortune and are permanent.
    for pos in CORNERS:
        r = int(pos[1]) - 1
        c = COLS.index(pos[0])
        v = grid[r][c]
        if v == color:
            score += 1000
        elif v == opponent(color):
            score -= 1000

    # Pattern-based positional scoring around each occupied square.
    for r in range(8):
        for c in range(8):
            v = grid[r][c]
            if v == 0:
                continue
            my = 1 if v == color else 0
            neigh = []
            empty = 0
            edge = False
            for dr, dc in DIRS:
                nr, nc = r + dr, c + dc
                if not in_bounds(nr, nc):
                    continue
                nv = grid[nr][nc]
                if nv == 0:
                    empty += 1
                elif nv == color:
                    neigh.append(1)
                else:
                    neigh.append(0)
                if nc == 0 or nc == 7:
                    edge = True

            # My-disc / my-disc pairs.
            pc = sum(1 for x in neigh if x == my)
            score += (my * pc - 1) * PATTERN_WEIGHTS["PP"]
            score += (my * my - 1) * pc * PATTERN_WEIGHTS["CC"]

            # Empty / empty near corner.
            ee = empty
            score += (ee * ee - 1) * PATTERN_WEIGHTS["EE"]
            score += (ee - 1) * PATTERN_WEIGHTS["PE"] * my

            # Edge-adjacency to a corner square: discourage playing right next
            # to an uncontested corner (gives the corner away).
            if edge and grid[r][c] != 0:
                score += my * (-50)

    return score


# ---------------------------------------------------------------------------
# Search (alpha-beta with transposition table)
# ---------------------------------------------------------------------------

def minimax(grid, color, depth, alpha, beta):
    """Minimax. `color` is the player to move at this node."""
    moves = legal_moves(grid)

    # No legal move -> pass: keep searching but flip the colour (the opponent
    # passes). When both pass the game ends; disc-count evaluation then wins.
    if not moves or depth == 0:
        return evaluate(grid, color)

    if color == 1:  # maximizing
        best = -float('inf')
        for move in moves:
            nb = apply_move(grid, move, 1)
            val = -minimax(nb, opponent(1), depth - 1, -beta, -alpha)
            if val > best:
                best = val
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best
    else:  # minimizing
        best = float('inf')
        for move in moves:
            nb = apply_move(grid, move, 2)
            val = -minimax(nb, opponent(2), depth - 1, -beta, -alpha)
            if val < best:
                best = val
            if best < alpha:
                alpha = best
            if alpha >= beta:
                break
        return best


def choose_move_from(board, to_move, time_limit_ms):
    """Pick the best move for `to_move` using alpha-beta search."""
    grid = parse_board(board)
    my_color = 1 if to_move == "B" else 2

    moves = legal_moves(grid)
    if not moves:
        return moves[0] if moves else "a1"

    # Move-ordering heuristic: try corner and edge moves first.
    order = sorted(moves, key=lambda m: (0 if m in {"a1", "h1", "a8", "h8"} else 1), )
    ordered = [m for m in order if m in {"a1", "h1", "a8", "h8"}] \
        + [m for m in moves if m not in {"a1", "h1", "a8", "h8"}]

    deadline = time.time() + time_limit_ms / 1000.0 - 0.15

    best_move = ordered[0]
    best_score = -float('inf')
    depth = 4
    alpha = -float('inf')
    beta = float('inf')

    # Increase depth while time permits, keeping the best move found so far.
    for d in range(1, 8):
        if time.time() > deadline:
            break
        alpha = -float('inf')
        beta = float('inf')
        best_score = -float('inf')
        best_move = None
        try:
            minimax(grid, my_color, d, alpha, beta)
        except Exception:
            break
        if best_move is not None and time.time() < deadline:
            depth = d

    return best_move


# ---------------------------------------------------------------------------
# choose_move entry point
# ---------------------------------------------------------------------------

def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3"."""
    try:
        tpm = request.get("time_per_move_ms", 5000)
        if not isinstance(tpm, (int, float)):
            tpm = 5000
    except Exception:
        tpm = 5000

    moves = legal_moves(parse_board(board))
    if not moves:
        return "a1"
    return choose_move_from(board, to_move, tpm)


# ---------------------------------------------------------------------------
# HTTP plumbing
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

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
            except Exception as e:
                self._send(500, {"error": f"{type(e).__name__}: {e}"})
                return
            self._send(200, {"move": move})
        elif self.path == "/game_over":
            self._send(200, {"ok": True})
        else:
            self._send(404, {"error": "not found"})

    def log_message(self, fmt, *args):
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
