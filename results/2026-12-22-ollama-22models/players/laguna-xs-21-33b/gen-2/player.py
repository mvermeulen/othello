"""Othello player: advanced implementation with alpha-beta search.

Implements the HTTP side of Player Protocol v1 (see PLAYER_SPEC.md) using
only the Python standard library.
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "strategic-othello"
PLAYER_VERSION = "5.0"
AUTHOR_MODEL = "laguna-xs-2.1:latest-ctx96k"

# Evaluation weights - corners are extremely valuable
SCORE = [
    [ 100, -5,  10,   5,   5,  10,  -5, 100],
    [  -5, -10,  -2,  -2,  -2,  -2, -10,  -5],
    [  10,  -2,   5,   2,   2,   5,  -2,  10],
    [   5,  -2,   2,   1,   1,   2,  -2,   5],
    [   5,  -2,   2,   1,   1,   2,  -2,   5],
    [  10,  -2,   5,   2,   2,   5,  -2,  10],
    [  -5, -10,  -2,  -2,  -2,  -2, -10,  -5],
    [ 100, -5,  10,   5,   5,  10,  -5, 100],
]

CORNERS = ['a1', 'h1', 'a8', 'h8']
CORNER_ADJ = set(['b1', 'a2', 'g1', 'h2', 'b8', 'a7', 'g8', 'h7'])

DIRS = [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]


def parse_sq(s):
    return int(s[1]) - 1, 'abcdefgh'.index(s[0])


def fmt_sq(r, c):
    return f"{'abcdefgh'[c]}{r+1}"


def opponent(c):
    return "W" if c == "B" else "B"


def legal_moves(board, color):
    opp = opponent(color)
    moves = []
    for r in range(8):
        for c in range(8):
            if board[r][c] != '.':
                continue
            for dr, dc in DIRS:
                rr, cc = r + dr, c + dc
                found = False
                while 0 <= rr < 8 and 0 <= cc < 8 and board[rr][cc] == opp:
                    found = True
                    rr += dr
                    cc += dc
                if found and 0 <= rr < 8 and 0 <= cc < 8 and board[rr][cc] == color:
                    moves.append(fmt_sq(r, c))
                    break
    return moves


def make_move(board, move, color):
    r, c = parse_sq(move)
    new = [list(row) for row in board]
    new[r][c] = color
    opp = opponent(color)
    
    for dr, dc in DIRS:
        rr, cc = r + dr, c + dc
        tiles = []
        while 0 <= rr < 8 and 0 <= cc < 8 and new[rr][cc] == opp:
            tiles.append((rr, cc))
            rr += dr
            cc += dc
        if 0 <= rr < 8 and 0 <= cc < 8 and new[rr][cc] == color:
            for tr, tc in tiles:
                new[tr][tc] = color
    
    return [''.join(row) for row in new]


def count_flips(board, move, color):
    r, c = parse_sq(move)
    opp = opponent(color)
    total = 0
    for dr, dc in DIRS:
        rr, cc = r + dr, c + dc
        flip = 0
        while 0 <= rr < 8 and 0 <= cc < 8 and board[rr][cc] == opp:
            flip += 1
            rr += dr
            cc += dc
        if 0 <= rr < 8 and 0 <= cc < 8 and board[rr][cc] == color:
            total += flip
    return total


def has_corner_access(board, color, corner):
    """Check if player can take the given corner (a1, a8, h1, h8)."""
    corner_r, corner_c = parse_sq(corner)
    opp = opponent(color)
    
    # The corner can be taken if there's a valid move that takes it
    # We need to check if there's a path of opponent tiles to the corner
    
    # Check along the edge (for corners on the edge)
    if corner in ['a1', 'a8']:  # Left edge
        row_start = 0
        for r in range(corner_c + 1, 8):
            if board[r][corner_c] != '.':
                if board[r][corner_c] == op and r - corner_r > 1:
                    if board[r-1][corner_c] == color:
                        return True
                break
    
    return False


def evaluate(board, color):
    """Evaluate board position for color."""
    opp = opponent(color)
    
    # Positional score
    pos = 0
    for r in range(8):
        for c in range(8):
            if board[r][c] == color:
                pos += SCORE[r][c]
            elif board[r][c] == opp:
                pos -= SCORE[r][c]
    
    # Mobility
    my_mob = len(legal_moves(board, color))
    opp_mob = len(legal_moves(board, opp))
    
    # Disc count
    my_discs = sum(row.count(color) for row in board)
    opp_discs = sum(row.count(opp) for row in board)
    
    total = my_discs + opp_discs
    
    if total < 25:
        return pos * 10 + (my_mob - opp_mob) * 5
    elif total < 55:
        return pos * 10 + (my_mob - opp_mob) * 3 + (my_discs - opp_discs)
    else:
        return (my_discs - opp_discs) * 1.5 + pos * 2 + (my_mob - opp_mob)


def game_over(board):
    return len(legal_moves(board, 'B')) == 0 and len(legal_moves(board, 'W')) == 0


def minimax(board, color, depth, alpha, beta, time_limit, start_time):
    if time.time() - start_time > time_limit * 0.95:
        return evaluate(board, color)
    
    if depth == 0 or game_over(board):
        return evaluate(board, color)
    
    moves = legal_moves(board, color)
    opp = opponent(color)
    
    if not moves:
        opp_moves = legal_moves(board, opp)
        if not opp_moves:
            return evaluate(board, color)
        return -minimax(board, opp, depth - 1, -beta, -alpha, time_limit, start_time)
    
    best = float('-inf')
    for m in moves:
        nb = make_move(board, m, color)
        score = -minimax(nb, opp, depth - 1, -beta, -alpha, time_limit, start_time)
        best = max(best, score)
        alpha = max(alpha, best)
        if alpha >= beta:
            break
    
    return best


def search(board, color, time_limit):
    moves = legal_moves(board, color)
    
    if not moves:
        return None
    if len(moves) == 1:
        return moves[0]
    
    opp = opponent(color)
    
    if not legal_moves(board, opp):
        best = None
        best_e = float('-inf')
        for m in moves:
            nb = make_move(board, m, color)
            e = evaluate(nb, color)
            if e > best_e:
                best_e = e
                best = m
        return best
    
    # Move ordering: corners first, then penalize bad squares, then by flips
    def prio(m):
        p = 0
        if m in CORNERS:
            p += 1000  # Corners are most valuable
        if m in CORNER_ADJ:
            p -= 500   # Squares adjacent to corners are bad
        p += count_flips(board, m, color) * 2
        return p
    
    sorted_moves = sorted(moves, key=prio, reverse=True)
    
    start = time.time()
    best_move = sorted_moves[0]
    best_score = float('-inf')
    
    for depth in range(1, 7):
        if time.time() - start > time_limit * 0.93:
            break
        
        found_move = None
        found_score = float('-inf')
        alpha = float('-inf')
        beta = float('inf')
        
        for m in sorted_moves:
            if time.time() - start > time_limit * 0.93:
                break
            nb = make_move(board, m, color)
            score = -minimax(nb, opp, depth - 1, -beta, -alpha, time_limit, start)
            if score > found_score:
                found_score = score
                found_move = m
            alpha = max(alpha, score)
        
        if found_move:
            best_move = found_move
            best_score = found_score
    
    return best_move


def choose_move(board, to_move, request):
    time_limit = request.get("time_per_move_ms", 5000) / 1000.0
    return search(board, to_move, time_limit)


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