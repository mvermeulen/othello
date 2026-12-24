"""Othello player: starter template.

Implements the HTTP side of Player Protocol v1 (see PLAYER_SPEC.md) using
only the Python standard library. Your job is to implement ``choose_move``.

Run locally:   PORT=8080 python player.py
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "GemmaOthello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "gemma4:31b-ctx192k"


def move_to_coord(move_str):
    """Convert 'd3' to (row, col)."""
    col = ord(move_str[0]) - ord('a')
    row = int(move_str[1:]) - 1
    return (row, col)

def coord_to_move(row, col):
    """Convert (row, col) to 'd3'."""
    return chr(ord('a') + col) + str(row + 1)

def get_legal_moves(board, color):
    """Return a list of legal moves as (row, col) tuples."""
    legal_moves = []
    opponent = 'W' if color == 'B' else 'B'
    
    for r in range(8):
        for c in range(8):
            if board[r][c] == '.':
                if is_legal_move(board, r, c, color, opponent):
                    legal_moves.append((r, c))
    return legal_moves

def is_legal_move(board, r, c, color, opponent):
    """Check if placing a disc at (r, c) is legal for 'color'."""
    directions = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]
    
    for dr, dc in directions:
        nr, nc = r + dr, c + dc
        if 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == opponent:
            while 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == opponent:
                nr += dr
                nc += dc
            if 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == color:
                return True
    return False

def apply_move(board, move, color):
    """Return a new board after applying the move."""
    r, c = move
    opponent = 'W' if color == 'B' else 'B'
    new_board = [row[:] for row in board]
    new_board[r][c] = color
    
    directions = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]
    
    for dr, dc in directions:
        nr, nc = r + dr, c + dc
        if 0 <= nr < 8 and 0 <= nc < 8 and new_board[nr][nc] == opponent:
            temp_list = []
            while 0 <= nr < 8 and 0 <= nc < 8 and new_board[nr][nc] == opponent:
                temp_list.append((nr, nc))
                nr += dr
                nc += dc
            if 0 <= nr < 8 and 0 <= nc < 8 and new_board[nr][nc] == color:
                for fr, fc in temp_list:
                    new_board[fr][fc] = color
                    
    return new_board

def evaluate_board(board, color):
    """Evaluate the board from the perspective of 'color'."""
    opponent = 'W' if color == 'B' else 'B'
    
    weights = [
        [100, -20, 10, 5, 5, 10, -20, 100],
        [-20, -50, -2, 1, 1, -2, -50, -20],
        [10, -2, 5, 1, 1, 5, -2, 10],
        [5, 1, 1, 0, 0, 1, 1, 5],
        [5, 1, 1, 0, 0, 1, 1, 5],
        [10, -2, 5, 1, 1, 5, -2, 10],
        [-20, -50, -2, 1, 1, -2, -50, -20],
        [100, -20, 10, 5, 5, 10, -20, 100],
    ]
    
    score = 0
    my_discs = 0
    opp_discs = 0
    
    for r in range(8):
        for c in range(8):
            if board[r][c] == color:
                score += weights[r][c]
                my_discs += 1
            elif board[r][c] == opponent:
                score -= weights[r][c]
                opp_discs += 1
                
    my_moves = len(get_legal_moves(board, color))
    opp_moves = len(get_legal_moves(board, opponent))
    score += 10 * (my_moves - opp_moves)
    score += (my_discs - opp_discs)
    
    return score

def minimax(board, depth, alpha, beta, maximizing_player, color):
    """Minimax search with Alpha-Beta pruning."""
    opponent = 'W' if color == 'B' else 'B'
    current_player = color if maximizing_player else opponent
    
    legal_moves = get_legal_moves(board, current_player)
    
    if depth == 0:
        return evaluate_board(board, color)
    
    if not legal_moves:
        # If current player cannot move, the other player moves again
        # But for simplicity in Othello, we can just evaluate or skip
        return minimax(board, depth - 1, alpha, beta, not maximizing_player, color)

    if maximizing_player:
        max_eval = -float('inf')
        for move in legal_moves:
            new_board = apply_move(board, move, current_player)
            eval = minimax(new_board, depth - 1, alpha, beta, False, color)
            max_eval = max(max_eval, eval)
            alpha = max(alpha, eval)
            if beta <= alpha:
                break
        return max_eval
    else:
        min_eval = float('inf')
        for move in legal_moves:
            new_board = apply_move(board, move, current_player)
            eval = minimax(new_board, depth - 1, alpha, beta, True, color)
            min_eval = min(min_eval, eval)
            beta = min(beta, eval)
            if beta <= alpha:
                break
        return min_eval

def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3"."""
    game_board = [list(row) for row in board]
    legal_moves = get_legal_moves(game_board, to_move)
    
    if not legal_moves:
        return None

    best_move = None
    best_score = -float('inf')
    
    # Search depth: 4 is usually safe for 5s in Python
    depth = 4
    
    for move in legal_moves:
        new_board = apply_move(game_board, move, to_move)
        score = minimax(new_board, depth - 1, -float('inf'), float('inf'), False, to_move)
        if score > best_score:
            best_score = score
            best_move = move
            
    return coord_to_move(*best_move)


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
