"""Othello player: starter template.

Implements the HTTP side of Player Protocol v1 (see PLAYER_SPEC.md) using
only the Python standard library. Your job is to implement ``choose_move``.

Run locally:   PORT=8080 python player.py
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "strategic-othello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "laguna-xs-2.1:latest-ctx96k"

# Cache for directions
DIRECTIONS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

# Corner positions
CORNERS = [(0, 0), (0, 7), (7, 0), (7, 7)]

# Pre-computed weights for evaluation
CORNER_WEIGHTS = {
    (0, 0): 100, (0, 7): 100, (7, 0): 100, (7, 7): 100
}

BAD_CORNERS = {
    (0, 1): -50, (1, 0): -50, (1, 1): 20,
    (0, 6): -50, (1, 7): -50, (1, 6): 20,
    (6, 0): -50, (7, 1): -50, (6, 1): 20,
    (6, 7): -50, (7, 6): -50, (6, 6): 20,
}

MOBILITY_WEIGHTS = [
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 18, 16, 16, 16, 16, 18, 0],
    [0, 16, 12, 12, 12, 12, 16, 0],
    [0, 16, 12, 8, 8, 12, 16, 0],
    [0, 16, 12, 8, 8, 12, 16, 0],
    [0, 16, 12, 12, 12, 12, 16, 0],
    [0, 18, 16, 16, 16, 16, 18, 0],
    [0, 0, 0, 0, 0, 0, 0, 0],
]


def get_opponent(color):
    return 'W' if color == 'B' else 'B'


def get_flips(board, row, col, color):
    """Return list of squares that would be flipped if we place color at (row, col)."""
    opponent = get_opponent(color)
    flips = []
    
    for dr, dc in DIRECTIONS:
        r, c = row + dr, col + dc
        to_flip = []
        while 0 <= r < 8 and 0 <= c < 8:
            cell = board[r][c]
            if cell == opponent:
                to_flip.append((r, c))
            elif cell == color:
                flips.extend(to_flip)
                break
            else:
                break
            r += dr
            c += dc
    
    return flips


def get_legal_moves(board, color):
    """Return list of all legal moves as (row, col) tuples."""
    moves = []
    empty_positions = []
    for row in range(8):
        for col in range(8):
            if board[row][col] == '.':
                empty_positions.append((row, col))
    
    for row, col in empty_positions:
        if get_flips(board, row, col, color):
            moves.append((row, col))
    
    return moves


def apply_move(board, row, col, color):
    """Return a new board after placing color at (row, col) and flipping."""
    new_board = [list(row_str) for row_str in board]
    new_board[row][col] = color
    
    for fr, fc in get_flips(board, row, col, color):
        new_board[fr][fc] = color
    
    return [''.join(r) for r in new_board]


def evaluate_board(board, color):
    """Evaluate the board position for the given color."""
    opponent = get_opponent(color)
    
    our_score = 0
    opp_score = 0
    
    for row in range(8):
        for col in range(8):
            cell = board[row][col]
            if cell == color:
                if (row, col) in CORNER_WEIGHTS:
                    our_score += 20
                elif (row, col) in BAD_CORNERS:
                    our_score += BAD_CORNERS[(row, col)]
                else:
                    our_score += MOBILITY_WEIGHTS[row][col]
            elif cell == opponent:
                if (row, col) in CORNER_WEIGHTS:
                    opp_score += 20
                elif (row, col) in BAD_CORNERS:
                    opp_score += BAD_CORNERS[(row, col)]
                else:
                    opp_score += MOBILITY_WEIGHTS[row][col]
    
    total_pieces = sum(cell in ('B', 'W') for row in board for cell in row)
    mobility_diff = 0
    
    if total_pieces < 40:
        our_moves = len(get_legal_moves(board, color))
        opp_moves = len(get_legal_moves(board, opponent))
        mobility_diff = (our_moves - opp_moves) * 15
    
    return our_score - opp_score + mobility_diff


def minimax(board, color, depth, alpha, beta, maximizing_player, time_limit):
    """Minimax with alpha-beta pruning."""
    if time.time() > time_limit:
        return 0, None
    
    if depth == 0:
        return evaluate_board(board, color), None
    
    current_color = color if maximizing_player else get_opponent(color)
    moves = get_legal_moves(board, current_color)
    
    if not moves:
        return evaluate_board(board, color), None
    
    best_move = moves[0]
    
    if maximizing_player:
        max_eval = float('-inf')
        for move in moves:
            new_board = apply_move(board, move[0], move[1], current_color)
            eval_score, _ = minimax(new_board, color, depth - 1, alpha, beta, 
                                    False, time_limit)
            if eval_score > max_eval:
                max_eval = eval_score
                best_move = move
            alpha = max(alpha, eval_score)
            if beta <= alpha:
                break
        return max_eval, best_move
    else:
        min_eval = float('inf')
        for move in moves:
            new_board = apply_move(board, move[0], move[1], current_color)
            eval_score, _ = minimax(new_board, color, depth - 1, alpha, beta, 
                                    True, time_limit)
            if eval_score < min_eval:
                min_eval = eval_score
                best_move = move
            beta = min(beta, eval_score)
            if beta <= alpha:
                break
        return min_eval, best_move


def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3"."""
    time_limit = time.time() + request.get('time_per_move_ms', 5000) / 1000.0
    
    moves = get_legal_moves(board, to_move)
    
    if not moves:
        return 'a1'  # Should not happen
    
    # Check for corner moves - priority
    for corner in CORNERS:
        if corner in moves:
            r, c = corner
            return f"{'abcdefgh'[c]}{r + 1}"
    
    # Simple greedy evaluation for fast response
    best_move = moves[0]
    best_score = evaluate_board(apply_move(board, best_move[0], best_move[1], to_move), to_move)
    
    for move in moves[1:]:
        if time.time() > time_limit - 0.05:
            break
        score = evaluate_board(apply_move(board, move[0], move[1], to_move), to_move)
        if score > best_score:
            best_score = score
            best_move = move
    
    return f"{'abcdefgh'[best_move[1]]}{best_move[0] + 1}"


# ---------------------------------------------------------------------------
# HTTP plumbing (you normally do not need to change anything below)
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