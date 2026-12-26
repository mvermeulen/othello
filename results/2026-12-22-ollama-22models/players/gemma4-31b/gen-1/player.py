"""Othello player: starter template.

Implements the HTTP side of Player Protocol v1 (see PLAYER_SPEC.md) using
only the Python standard library. Your job is to implement ``choose_move``.

Run locally:   PORT=8080 python player.py
"""

import json
import os
import sys
import random
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "GemmaOthello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "gemma4:31b-ctx192k"  # the model that wrote this player

# Board Constants
BOARD_SIZE = 8
EMPTY = '.'
BLACK = 'B'
WHITE = 'W'

# Evaluation Weights Matrix
WEIGHTS = [
    [100, -20,  10,  -5,  -5,  10, -20, 100],
    [-20, -50,  -2,  -2,  -2,  -2, -50, -20],
    [ 10,   -2,   5,   1,   1,   5,   -2,  10],
    [ -5,   -2,   1,   0,   0,   1,   -2,   -5],
    [ -5,   -2,   1,   0,   0,   1,   -2,   -5],
    [ 10,   -2,   5,   1,   1,   5,   -2,  10],
    [-20, -50,  -2,  -2,  -2,  -2, -50, -20],
    [100, -20,  10,  -5,  -5,  10, -20, 100],
]

def coord_to_square(r, c):
    """Convert (row, col) to square name like 'd3'."""
    return f"{chr(ord('a') + c)}{r + 1}"

def square_to_coord(square):
    """Convert square name like 'd3' to (row, col)."""
    c = ord(square[0]) - ord('a')
    r = int(square[1:]) - 1
    return r, c

def get_legal_moves(board, color):
    """Find all legal moves for the given color."""
    opponent = WHITE if color == BLACK else BLACK
    legal_moves = []
    
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if board[r][c] != EMPTY:
                continue
            
            # Check all 8 directions
            found_legal = False
            for dr, dc in [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE and board[nr][nc] == opponent:
                    # Keep going in this direction
                    while 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                        if board[nr][nc] == EMPTY:
                            break
                        if board[nr][nc] == color:
                            found_legal = True
                            break
                        nr += dr
                        nc += dc
                if found_legal:
                    break
            
            if found_legal:
                legal_moves.append(coord_to_square(r, c))
                
    return legal_moves

def apply_move(board, move_square, color):
    """Return a new board after applying the move."""
    r, c = square_to_coord(move_square)
    opponent = WHITE if color == BLACK else BLACK
    new_board = [list(row) for row in board]
    new_board[r][c] = color
    
    for dr, dc in [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]:
        path = []
        nr, nc = r + dr, c + dc
        while 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE and new_board[nr][nc] == opponent:
            path.append((nr, nc))
            nr += dr
            nc += dc
        
        if path and 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE and new_board[nr][nc] == color:
            for pr, pc in path:
                new_board[pr][pc] = color
                
    return ["".join(row) for row in new_board]

def evaluate_board(board, color):
    """Heuristic evaluation of the board from the perspective of 'color'."""
    opponent = WHITE if color == BLACK else BLACK
    score = 0
    
    # Position weights
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if board[r][c] == color:
                score += WEIGHTS[r][c]
            elif board[r][c] == opponent:
                score -= WEIGHTS[r][c]
                
    # Mobility
    my_moves = len(get_legal_moves(board, color))
    opp_moves = len(get_legal_moves(board, opponent))
    score += 10 * (my_moves - opp_moves)
    
    return score

def minimax(board, depth, alpha, beta, maximizing_player, color):
    """Alpha-beta pruning search."""
    opponent = WHITE if color == BLACK else BLACK
    current_player = color if maximizing_player else opponent
    
    moves = get_legal_moves(board, current_player)
    
    if not moves:
        # current_player must pass. Check if opponent can move.
        other_player = opponent if maximizing_player else color
        if not get_legal_moves(board, other_player):
            # Both pass -> Game over
            return evaluate_board(board, color)
        else:
            # Opponent moves instead.
            return minimax(board, depth - 1, alpha, beta, not maximizing_player, color)

    if depth == 0:
        return evaluate_board(board, color)
    
    if maximizing_player:
        max_eval = -float('inf')
        # Sort moves to improve pruning
        def move_priority(move):
            r, c = square_to_coord(move)
            return WEIGHTS[r][c]
        
        for move in sorted(moves, key=move_priority, reverse=True):
            new_board = apply_move(board, move, current_player)
            eval_score = minimax(new_board, depth - 1, alpha, beta, False, color)
            max_eval = max(max_eval, eval_score)
            alpha = max(alpha, eval_score)
            if beta <= alpha:
                break
        return max_eval
    else:
        min_eval = float('inf')
        def move_priority(move):
            r, c = square_to_coord(move)
            return WEIGHTS[r][c]
            
        for move in sorted(moves, key=move_priority, reverse=True):
            new_board = apply_move(board, move, current_player)
            eval_score = minimax(new_board, depth - 1, alpha, beta, True, color)
            min_eval = min(min_eval, eval_score)
            beta = min(beta, eval_score)
            if beta <= alpha:
                break
        return min_eval

def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3"."""
    moves = get_legal_moves(board, to_move)
    if not moves:
        return "pass"
    
    depth = 4
    
    best_move = None
    best_score = -float('inf')
    
    def move_priority(move):
        r, c = square_to_coord(move)
        return WEIGHTS[r][c]
    
    sorted_moves = sorted(moves, key=move_priority, reverse=True)
    
    for move in sorted_moves:
        new_board = apply_move(board, move, to_move)
        # Next move is the opponent's (minimizing)
        score = minimax(new_board, depth - 1, -float('inf'), float('inf'), False, to_move)
        if score > best_score:
            best_score = score
            best_move = move
            
    return best_move if best_move else random.choice(moves)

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
