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

PLAYER_NAME = "GemmaOthello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "gemma4:31b-ctx192k"  # the model that wrote this player


# --- Othello Logic ---

def square_to_coord(square):
    """Convert square name like 'd3' to (row, col)."""
    col = ord(square[0]) - ord('a')
    row = int(square[1:]) - 1
    return row, col

def coord_to_square(row, col):
    """Convert (row, col) to square name like 'd3'."""
    return chr(ord('a') + col) + str(row + 1)

def get_legal_moves(board, color):
    """Return a list of legal moves for the given color."""
    moves = []
    opponent = 'W' if color == 'B' else 'B'
    
    for r in range(8):
        for c in range(8):
            if board[r][c] != '.':
                continue
            
            # Check 8 directions
            is_legal = False
            for dr, dc in [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == opponent:
                    # Continue in this direction
                    while True:
                        nr += dr
                        nc += dc
                        if not (0 <= nr < 8 and 0 <= nc < 8):
                            break
                        if board[nr][nc] == '.':
                            break
                        if board[nr][nc] == color:
                            is_legal = True
                            break
                        # must be opponent color
                    if is_legal:
                        break
            if is_legal:
                moves.append(coord_to_square(r, c))
    return moves

def apply_move(board, move, color):
    """Return a new board after applying the move."""
    r, c = square_to_coord(move)
    opponent = 'W' if color == 'B' else 'B'
    
    final_board = [list(row) for row in board]
    final_board[r][c] = color
    for dr, dc in [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]:
        nr, nc = r + dr, c + dc
        count = 0
        while 0 <= nr < 8 and 0 <= nc < 8 and final_board[nr][nc] == opponent:
            nr += dr
            nc += dc
            count += 1
        if count > 0 and 0 <= nr < 8 and 0 <= nc < 8 and final_board[nr][nc] == color:
            # Flip the discs
            for i in range(count):
                final_board[r + dr*(i+1)][c + dc*(i+1)] = color
                
    return ["".join(row) for row in final_board]

# --- AI Evaluation ---

CORNERS = {(0, 0), (0, 7), (7, 0), (7, 7)}
WEIGHTS = [
    [100, -20, 10, 5, 5, 10, -20, 100],
    [-20, -40, -5, 2, 2, -5, -40, -20],
    [10, -5, 10, 2, 2, 10, -5, 10],
    [5, 2, 2, 2, 2, 2, 2, 5],
    [5, 2, 2, 2, 2, 2, 2, 5],
    [10, -5, 10, 2, 2, 10, -5, 10],
    [-20, -40, -5, 2, 2, -5, -40, -20],
    [100, -20, 10, 5, 5, 10, -20, 100],
]

def evaluate(board, color):
    """Heuristic evaluation of the board."""
    opponent = 'W' if color == 'B' else 'B'
    score = 0
    
    # 1. Weighted square value
    for r in range(8):
        for c in range(8):
            if board[r][c] == color:
                score += WEIGHTS[r][c]
            elif board[r][c] == opponent:
                score -= WEIGHTS[r][c]
                
    # 2. Mobility
    moves_me = len(get_legal_moves(board, color))
    moves_opp = len(get_legal_moves(board, opponent))
    score += (moves_me - moves_opp) * 15
    
    return score

def minimax(board, depth, alpha, beta, maximizing, color):
    opponent = 'W' if color == 'B' else 'B'
    current_player = color if maximizing else opponent
    
    moves = get_legal_moves(board, current_player)
    
    if depth == 0:
        return evaluate(board, color)
    
    if not moves:
        # Check if opponent can move
        if not get_legal_moves(board, opponent):
            # Game over
            return evaluate(board, color)
        else:
            # Pass move
            return minimax(board, depth - 1, alpha, beta, not maximizing, color)

    if maximizing:
        max_eval = -float('inf')
        for move in moves:
            new_board = apply_move(board, move, current_player)
            eval = minimax(new_board, depth - 1, alpha, beta, False, color)
            max_eval = max(max_eval, eval)
            alpha = max(alpha, eval)
            if beta <= alpha:
                break
        return max_eval
    else:
        min_eval = float('inf')
        for move in moves:
            new_board = apply_move(board, move, current_player)
            eval = minimax(new_board, depth - 1, alpha, beta, True, color)
            min_eval = min(min_eval, eval)
            beta = min(beta, eval)
            if beta <= alpha:
                break
        return min_eval

def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3"."""
    moves = get_legal_moves(board, to_move)
    if not moves:
        return "pass"
    
    # Priority 1: Corners
    for move in moves:
        r, c = square_to_coord(move)
        if (r, c) in CORNERS:
            return move
            
    # Priority 2: Alpha-beta search
    best_move = moves[0]
    best_val = -float('inf')
    
    depth = 4
    
    for move in moves:
        new_board = apply_move(board, move, to_move)
        val = minimax(new_board, depth - 1, -float('inf'), float('inf'), False, to_move)
        if val > best_val:
            best_val = val
            best_move = move
            
    return best_move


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
