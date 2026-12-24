"""Othello player with alpha-beta minimax."""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "qwen3.5-othello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "qwen3.5:4b-ctx256k"

DIRECTIONS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def square_to_coords(square):
    """Convert 'd3' to (row, col) coordinates."""
    col = ord(square[0].lower()) - ord('a')
    row = int(square[1]) - 1
    return row, col


def coords_to_square(row, col):
    """Convert (row, col) to 'd3' format."""
    return chr(ord('a') + col) + str(row + 1)


def get_opponent(color):
    return 'W' if color == 'B' else 'B'


def find_flips(b, r, c, color, direction):
    """Check if placing at (r,c) flips any opponent discs in given direction.
    
    Args:
        b: Board as list of lists
        r, c: Position to place piece
        color: Player's color
        direction: (dr, dc) tuple
    
    Returns True if this creates a valid flip sequence.
    """
    flips = []
    dr, dc = direction[0], direction[1]
    
    # Check positions in direction AFTER the placed piece
    rc, cc = r + dr, c + dc
    
    while 0 <= rc < 8 and 0 <= cc < 8:
        cell = b[rc][cc]
        if cell == get_opponent(color):
            flips.append((rc, cc))
            rc += dr
            cc += dc
        elif cell != '.':
            # Found non-empty but not opponent - stop
            break
    
    # Valid if we found at least one W and next is either B or off-board
    valid = len(flips) >= 1
    if not valid:
        re, ce = rc + dr, cc + dc
        if 0 <= re < 8 and 0 <= ce < 8:
            cell_after = b[re][ce]
            valid &= (cell_after == color or False)  # cell_after == color
    
    return len(flips) > 0


def get_legal_moves(b, color):
    """Find all legal moves. Board is list of lists."""
    moves = []
    
    for row in range(8):
        for col in range(8):
            if b[row][col] != '.':
                continue
            
            # Check all 8 directions for flips
            for direction in DIRECTIONS:
                found = find_flips(b, row, col, color, direction)
                if found:
                    moves.append((row, col))
                    break
    
    return moves


def make_move(b, square, color):
    """Apply move and flip discs. Returns new board."""
    b = [list(row) for row in b]  # Ensure mutable
    row, col = square_to_coords(square)
    
    # Place our piece first
    b[row][col] = color
    
    # Flip opponent pieces in all directions from our placed piece
    for direction in DIRECTIONS:
        flips = find_flips(b, row, col, color, direction)
        for r_f, c_f in flips:
            b[r_f][c_f] = color
    
    return b


def evaluate(b):
    """Score the board. Higher is better for Black (more pieces)."""
    black = sum(row.count('B') for row in b)
    white = sum(row.count('W') for row in b)
    return black - white


def minimax(b, to_move, depth, alpha, beta):
    """Alpha-beta search. Board is list of lists."""
    
    moves = get_legal_moves(b, to_move)
    
    # No legal moves - this is a terminal state (must pass)
    if not moves:
        score = evaluate(b) if to_move == 'B' else -evaluate(b)
        return score, None
    
    # Terminal depth or only one move available
    if depth == 0 or len(moves) <= 1:
        val = evaluate(b) if to_move == 'B' else -evaluate(b)
        return val, moves[0] if moves else None
    
    best_val = float('inf') if to_move == 'B' else -float('inf')
    best_move = None
    
    for move in moves:
        new_b = make_move(b, move, to_move)
        next_player = get_opponent(to_move)
        
        val, _ = minimax(new_b, next_player, depth - 1, -alpha, -beta)
        
        # Our perspective score (negamax style)
        if to_move == 'B':
            score = -val
        else:
            score = val
        
        if score < best_val:
            best_val = score
            best_move = move
        
        alpha = max(alpha, best_val)
        if alpha >= beta:
            break
    
    return best_val, best_move


def choose_move(board, to_move, request):
    """Return the best move. Board is list of strings."""
    time_limit = request.get('time_per_move_ms', 5000)
    
    # Convert input board (list of strings) to mutable format
    b = [list(row) for row in board]
    
    moves = get_legal_moves(b, to_move)
    
    if not moves:
        return None
    
    # Max depth based on time limit
    max_depth = min(4, int((time_limit / 1000.0) / 2))
    if max_depth < 1:
        max_depth = 1
    
    best_val = float('inf') if to_move == 'B' else -float('inf')
    best_move = moves[0]
    
    for move in moves:
        new_b = make_move(b, move, to_move)
        
        val, _ = minimax(new_b, get_opponent(to_move), max_depth, -float('inf'), float('inf'))
        
        if to_move == 'B':
            score = -val
        else:
            score = val
        
        if score < best_val:
            best_val = score
            best_move = move
    
    return coords_to_square(best_move[0], best_move[1])


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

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
