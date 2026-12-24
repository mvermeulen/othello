"""Othello player: minimax with alpha-beta pruning and a good evaluation.

Standard library only. See PLAYER_SPEC.md for the protocol.
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "cornerstone"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "inkling-2-mini:latest-ctx256k"

# 8x8 board: board[0] is rank 1 (top), board[r][c] is square "abcdefgh"[c]+str(r+1)

DIRS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

# Classical positional weights (corners dominate).
WEIGHTS = (
    (120, -25, -15,   5,   5, -15, -25, 120),
    (-25,  -8,  -3,   2,   2,  -3,  -8, -25),
    (-15,  -3,  -2,   0,   0,  -2,  -3, -15),
    (  5,   2,   0,   1,   1,   0,   2,   5),
    (  5,   2,   0,   1,   1,   0,   2,   5),
    (-15,  -3,  -2,   0,   0,  -2,  -3, -15),
    (-25,  -8,  -3,   2,   2,  -3,  -8, -25),
    (120, -25, -15,   5,   5, -15, -25, 120),
)

CORNERS = ((0, 0), (0, 7), (7, 0), (7, 7))

def other(color):
    return "W" if color == "B" else "B"

def legal_moves(board, color):
    opp = other(color)
    moves = []
    for r in range(8):
        row = board[r]
        for c in range(8):
            if row[c] != '.':
                continue
            for dr, dc in DIRS:
                rr, cc = r + dr, c + dc
                n = 0
                while 0 <= rr < 8 and 0 <= cc < 8 and board[rr][cc] == opp:
                    n += 1
                    rr += dr
                    cc += dc
                if n > 0 and 0 <= rr < 8 and 0 <= cc < 8 and board[rr][cc] == color:
                    moves.append((r, c))
                    break
    return moves


def order_moves(moves):
    """Order legal moves best-first: corners, edges, then by static weight."""
    return sorted(moves, key=lambda rc: WEIGHTS[rc[0]][rc[1]], reverse=True)

def apply_move(board, r, c, color):
    opp = other(color)
    nb = [list(row) for row in board]
    nb[r][c] = color
    for dr, dc in DIRS:
        rr, cc = r + dr, c + dc
        line = []
        while 0 <= rr < 8 and 0 <= cc < 8 and nb[rr][cc] == opp:
            line.append((rr, cc))
            rr += dr
            cc += dc
        if line and 0 <= rr < 8 and 0 <= cc < 8 and nb[rr][cc] == color:
            for x, y in line:
                nb[x][y] = color
    return tuple(''.join(row) for row in nb)

def count_discs(board):
    b = 0
    w = 0
    for row in board:
        for ch in row:
            if ch == 'B':
                b += 1
            elif ch == 'W':
                w += 1
    return b, w

def evaluate(board, root, moves_root=None, moves_opp=None):
    opp = other(root)
    score = 0
    d_root = 0
    d_opp = 0
    for r in range(8):
        row = board[r]
        wrow = WEIGHTS[r]
        for c in range(8):
            ch = row[c]
            if ch == '.':
                continue
            if ch == root:
                d_root += 1
                score += wrow[c]
            else:
                d_opp += 1
                score -= wrow[c]
    score += (d_root - d_opp) * 2
    if moves_root is None:
        moves_root = len(legal_moves(board, root))
    if moves_opp is None:
        moves_opp = len(legal_moves(board, opp))
    score += (moves_root - moves_opp) * 10
    return score

def terminal_score(board, root):
    b, w = count_discs(board)
    if root == "B":
        diff = b - w
    else:
        diff = w - b
    return diff * 1000

def moves_to_square(r, c):
    return "abcdefgh"[c] + str(r + 1)

# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

class Searcher:
    def __init__(self, root_color, time_budget_ms):
        self.root = root_color
        self.start = time.time()
        self.budget = time_budget_ms / 1000.0
        self.tt = {}
        self.nodes = 0
        self.stopped = False

    def remaining(self):
        return self.budget - (time.time() - self.start)

    def _check_time(self):
        self.nodes += 1
        if self.nodes & 255 == 0 and self.remaining() <= 0.0:
            self.stopped = True

    def search(self, board, turn, depth, alpha, beta):
        self._check_time()
        if self.stopped:
            return 0
        moves = legal_moves(board, turn)
        if not moves:
            opp = other(turn)
            if not legal_moves(board, opp):
                return terminal_score(board, turn)
            # turn has no move: pass, so the opponent moves instead (no depth consumed)
            val = -self.search(board, opp, depth, -beta, -alpha)
            return val
        if depth <= 0:
            return evaluate(board, turn, len(moves))
        key = (board, turn)
        entry = self.tt.get(key)
        if entry is not None:
            e_depth, e_score, e_flag = entry
            if e_depth >= depth:
                if e_flag == 0:
                    return e_score
                if e_flag == 1:
                    alpha = max(alpha, e_score)
                    if alpha >= beta:
                        return e_score
                elif e_flag == 2:
                    beta = min(beta, e_score)
                    if alpha >= beta:
                        return e_score
        best = -10**9
        for r, c in order_moves(moves):
            if self.stopped:
                return 0
            nb = apply_move(board, r, c, turn)
            val = -self.search(nb, other(turn), depth - 1, -beta, -alpha)
            if val > best:
                best = val
            if best > alpha:
                alpha = best
                if alpha >= beta:
                    if len(self.tt) < 50000:
                        self.tt[key] = (depth, best, 2)
                    return best
        if len(self.tt) < 50000:
            self.tt[key] = (depth, best, 0)
        return best

    def best_move(self, board):
        moves = legal_moves(board, self.root)
        best_move = moves[0]
        best_score = None
        for depth in range(1, 13):
            if self.remaining() <= 0.05:
                break
            root_best = None
            root_score = -10**9
            alpha = -10**9
            for r, c in order_moves(moves):
                if self.stopped:
                    break
                nb = apply_move(board, r, c, self.root)
                val = -self.search(nb, other(self.root), depth - 1, -10**9, -alpha)
                if val > root_score:
                    root_score = val
                    root_best = (r, c)
                if val > alpha:
                    alpha = val
            if self.stopped or root_best is None or self.nodes <= 0:
                break
            best_move = root_best
            best_score = root_score
            if self.remaining() <= 0.15:
                break
        return moves_to_square(best_move[0], best_move[1]), best_score


def choose_move(board, to_move, request):
    try:
        if not isinstance(board, (list, tuple)) or len(board) != 8:
            return _greedy_fallback(board)
        board = tuple(''.join(str(row)) for row in board)
        # Normalize: uppercase rows, validate
        for row in board:
            if len(row) != 8:
                return _greedy_fallback(board)
        limit_ms = 5000
        try:
            limit_ms = int(request.get("time_per_move_ms", 5000))
        except Exception:
            pass
        budget_ms = int(min(limit_ms * 0.55, 3500))
        budget_ms = max(budget_ms, 300)
        moves = legal_moves(board, to_move)
        if not moves:
            return _greedy_fallback(board, to_move)
        if len(moves) == 1:
            r, c = moves[0]
            return moves_to_square(r, c)
        searcher = Searcher(to_move, budget_ms)
        move, _ = searcher.best_move(board)
        if move:
            return move
        r, c = moves[0]
        return moves_to_square(r, c)
    except Exception:
        return _greedy_fallback(board, to_move)


def _greedy_fallback(board, to_move="B"):
    try:
        moves = legal_moves(board, to_move)
        if not moves:
            return "d3"
        best = None
        best_flips = -1
        opp = other(to_move)
        for r, c in moves:
            nb = apply_move(board, r, c, to_move)
            flips = 0
            for rr in range(8):
                for cc in range(8):
                    if board[rr][cc] == opp and nb[rr][cc] == to_move:
                        flips += 1
            if flips > best_flips:
                best_flips = flips
                best = (r, c)
        if best is None:
            best = moves[0]
        return moves_to_square(best[0], best[1])
    except Exception:
        return "d3"


# -------------------------------------------------------------------------------
# HTTP plumbing
# -------------------------------------------------------------------------------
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
