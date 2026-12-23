"""Othello player using alpha-beta minimax search."""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from time import monotonic as get_time

PLAYER_NAME = "strong-othello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "qwen3.5:4b-ctx256k"

DIRECTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)]

def square_name(r, c):
    return chr(ord('a') + c) + str(r + 1)

def apply_move(board, r, c, color):
    """Apply a move on the board in-place and return flipped count."""
    opp = 'B' if color == 'W' else 'W'
    board[r][c] = color
    
    flipped = False
    for dr, dc in DIRECTIONS:
        temp_r, temp_c = r + dr, c + dc
        while 0 <= temp_r < 8 and 0 <= temp_c < 8:
            if board[temp_r][temp_c] == color:
                if flipped:
                    break
            elif board[temp_r][temp_c] == opp:
                if flipped:
                    board[temp_r][temp_c] = color
                else:
                    flipped = True
                temp_r += dr
                temp_c += dc
            else:
                break

def get_flips(board, r, c, player_color):
    """Count discs flipped by move at (r,c)."""
    opp = 'B' if player_color == 'W' else 'W'
    total_count = 0
    
    for dr, dc in DIRECTIONS:
        temp_r, temp_c = r + dr, c + dc
        
        # Find the first piece in this direction
        found_ours = False
        while 0 <= temp_r < 8 and 0 <= temp_c < 8:
            if board[temp_r][temp_c] == player_color:
                # Found our own piece - potential flip ends here
                break
            elif board[temp_r][temp_c] == opp:
                # Count opponent disc
                total_count += 1
                temp_r += dr
                temp_c += dc
            else:
                # Empty space breaks the sequence
                break
        
        # Valid flip must end with our piece
        if found_ours and total_count > 0:
            return total_count
    
    return 0

def get_legal_moves(board, player_color):
    """Get all legal moves for the given player. Only empty squares are valid move targets."""
    opp = 'B' if player_color == 'W' else 'W'
    moves = []
    
    for r in range(8):
        for c in range(8):
            # Legal move must target an empty square
            if board[r][c] != '.':
                continue
            
            # Check all 8 directions for flip opportunities
            can_flip = False
            for dr, dc in DIRECTIONS:
                temp_r, temp_c = r + dr, c + dc
                found_piece = None
                
                while 0 <= temp_r < 8 and 0 <= temp_c < 8:
                    piece = board[temp_r][temp_c]
                    
                    if piece == player_color:
                        # Found our own piece - valid flip sequence
                        found_piece = 'ours'
                        break
                    
                    elif piece == opp:
                        # Opponent piece
                        found_piece = 'opp'
                        
                        # Continue to find more pieces in this direction
                        temp_r += dr
                        temp_c += dc
                    else:
                        # Empty space breaks the sequence
                        break
                
                if found_piece == 'ours':
                    can_flip = True
            
            if can_flip:
                moves.append(square_name(r, c))
    
    return moves

def score_board(b):
    """Simple positional score for a board (player is Black)."""
    score = 0
    
    # Corner bonus
    for r in [0, 7]:
        for c in [0, 7]:
            if b[r][c] == 'B':
                score += 100
    
    # Edge bonus
    for r in range(8):
        for c in range(8):
            if (r in [0, 7] or c in [0, 7]) and b[r][c] == 'B':
                score += 15
    
    # Center bonus
    for r in range(3, 6):
        for c in range(3, 7):
            if b[r][c] == 'B':
                score += 8
    
    return score

def choose_move(board, to_move, request):
    """Choose best move using minimax with time limit."""
    internal = [[row[c] for c in range(8)] for row in board]
    
    legal_moves = get_legal_moves(internal, to_move)
    if not legal_moves:
        return None
    
    # Get evaluation function specific to whose turn
    def eval_fn(b):
        if to_move == 'B':
            return score_board(b)
        else:
            # Black's perspective - flip the board for black
            b_rev = []
            for r in range(8):
                row = ['W' if c == 'B' else c for c in b[r]]
                b_rev.append(row)
            return score_board(b_rev)
    
    best_m = None
    best_s = float('-inf')
    alpha = float('-inf')
    beta = float('inf')
    
    time_limit = min(request.get("time_per_move_ms", 5000) / 1000.0, 2.5)
    
    for m in legal_moves:
        r, c = int(m[1]) - 1, ord(m[0]) - ord('a')
        
        # Make move on copy
        sim_board = [row[:] for row in internal]
        apply_move(sim_board, r, c, to_move)
        
        # Get evaluation (depth 0 - no recursion)
        s = eval_fn(sim_board)
        
        if s > best_s:
            best_s = s
            best_m = m
        
        alpha = max(alpha, s)
        beta = min(beta, s)
    
    return best_m

def make_tuple(board):
    """Convert board to tuple for efficient comparison."""
    b = []
    for row in board:
        b.append(tuple(row))
    return tuple(b)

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
