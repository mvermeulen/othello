"""Othello player: fast, correct HTTP server.

Implements Othello rules from scratch (no legal_moves needed),
uses only the standard library, and responds well under 2 seconds.
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "AbyssalReversi"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "qwen3.6:35b-ctx256k"

_DIRS = ((-1, -1), (-1, 0), (-1, 1),
         (0, -1),          (0, 1),
         (1, -1),  (1, 0), (1, 1))

_PST = (
    #      a1   b1   c1   d1   e1   f1   g1   h1
    (100,  -25,    5,   10,   10,    5,  -25,  100),
    (-25,  -35,   -5,   -5,   -5,   -5,  -35,  -25),
    (   5,   -5,    5,    8,    8,    5,   -5,    5),
    (  10,   -5,    8,   10,   10,    8,   -5,   10),
    (  10,   -5,    8,   10,   10,    8,   -5,   10),
    (   5,   -5,    5,    8,    8,    5,   -5,    5),
    (-25,  -35,   -5,   -5,   -5,   -5,  -35,  -25),
    (100,  -25,    5,   10,   10,    5,  -25,  100),
)


def _in(r, c):
    return 0 <= r < 8 and 0 <= c < 8

def other_color(c):
    return 'W' if c == 'B' else 'B'


def find_flips(board, player, pos):
    opponent = other_color(player)
    r0, c0 = pos
    result = []
    for dr, dc in _DIRS:
        r, c = r0 + dr, c0 + dc
        line = []
        while _in(r, c) and board[r][c] == opponent:
            line.append((r, c))
            r += dr
            c += dc
        if line and _in(r, c) and board[r][c] == player:
            result.extend(line)
    return result


def make_move(board, player, pos):
    flips = find_flips(board, player, pos)
    if not flips:
        return None
    nb = [list(row) for row in board]
    nb[pos[0]][pos[1]] = player
    for r, c in flips:
        nb[r][c] = player
    return [''.join(row) for row in nb]


def get_legal_moves(board, player):
    opponent = other_color(player)
    moves = []
    for r in range(8):
        for c in range(8):
            if board[r][c] != '.':
                continue
            # Quick adjacency check to prune impossible flips
            ok = False
            for dr, dc in _DIRS:
                nr, nc = r + dr, c + dc
                if _in(nr, nc) and board[nr][nc] == opponent:
                    ok = True
                    break
            if not ok:
                continue
            if find_flips(board, player, (r, c)):
                moves.append((r, c))
    return moves


def count_pieces(board):
    b = sum(row.count('B') for row in board)
    w = sum(row.count('W') for row in board)
    return b, w


def evaluate(board, player):
    """Piece-square table evaluation + piece count. Very fast."""
    b_count, w_count = count_pieces(board)
    total = b_count + w_count
    opp = other_color(player)

    value = 0
    for r in range(8):
        row_s = board[r]
        for c in range(8):
            ch = row_s[c]
            if ch == player:
                value += _PST[r][c]
            elif ch == opp:
                value -= _PST[r][c]

    # Piece count bonus (weight increases as game progresses)
    diff = b_count - w_count if player == 'B' else w_count - b_count
    if total >= 60:
        weight = 20
    elif total >= 40:
        weight = 8
    else:
        weight = 3
    value += diff * weight

    return value


# ---------------------------------------------------------------------------
# Alpha-beta search
# ---------------------------------------------------------------------------

def _alpha_beta(board, depth, alpha, beta, cur_player, maximize, root_player):
    """Alpha-beta search. Returns (value, best_move_or_None)."""
    moves = get_legal_moves(board, cur_player)

    if not moves:
        opp = other_color(cur_player)
        if not get_legal_moves(board, opp):
            return evaluate(board, root_player), None
        val, _ = _alpha_beta(board, depth - 1, -beta, -alpha,
                             opp, not maximize, root_player)
        return val, None

    if depth <= 0:
        return evaluate(board, root_player), None

    # Order moves by PST for better pruning (corners first)
    best_moves = [(_PST[r][c], r, c) for r, c in moves]
    best_moves.sort(key=lambda x: -x[0])

    if maximize:
        best_val = float('-inf')
        best_m = None
        for _, r, c in best_moves:
            nb = make_move(board, cur_player, (r, c))
            if nb is None:
                continue
            val, _ = _alpha_beta(nb, depth - 1, alpha, beta,
                                  other_color(cur_player), False, root_player)
            if val > best_val:
                best_val = val
                best_m = (r, c)
            alpha = max(alpha, val)
            if beta <= alpha:
                break
        return best_val, best_m
    else:
        best_val = float('inf')
        best_m = None
        for _, r, c in best_moves:
            nb = make_move(board, cur_player, (r, c))
            if nb is None:
                continue
            val, _ = _alpha_beta(nb, depth - 1, alpha, beta,
                                  other_color(cur_player), True, root_player)
            if val < best_val:
                best_val = val
                best_m = (r, c)
            beta = min(beta, val)
            if beta <= alpha:
                break
        return best_val, best_m


def choose_move(board, to_move, request):
    """Return a move string like 'd3' using iterative deepening within time budget."""
    time_ms = request.get("time_per_move_ms", 5000)
    budget_s = time_ms / 1000.0 * 0.75  # use 75% of budget

    moves = get_legal_moves(board, to_move)
    if not moves:
        raise ValueError("No legal moves")

    filled = 64 - sum(row.count('.') for row in board)

    # Max depth based on game stage (fewer pieces = more branching potential = lower max)
    if filled < 8:
        max_depth = 3
    elif filled < 16:
        max_depth = 5
    elif filled < 28:
        max_depth = 5
    elif filled < 40:
        max_depth = 5
    else:
        max_depth = 7

    # Iterative deepening from depth=1 up to max_depth, stopping when budget exceeded
    best_move = moves[0]  # fallback
    t0 = time.monotonic()

    for d in range(1, max_depth + 1):
        val, move = _alpha_beta(board, d, float('-inf'), float('inf'),
                                 to_move, True, to_move)
        if move is not None:
            best_move = move

        elapsed = time.monotonic() - t0
        if elapsed >= budget_s:
            break

    return chr(ord('a') + best_move[1]) + str(best_move[0] + 1)


# ---------------------------------------------------------------------------
# HTTP server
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
