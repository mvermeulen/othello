"""Othello player: implements HTTP server and choose_move."""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from copy import deepcopy

# Player configuration
PLAYER_NAME = "qwen3.5-othello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "qwen3.5:4b-ctx256k"

# Board directions: (row_delta, col_delta)
DIRECTIONS = [
    (-1, 0),  # north
    (1, 0),   # south
    (0, -1),  # west
    (0, 1),   # east
    (-1, -1), # northwest
    (-1, 1),  # northeast
    (1, -1),  # southwest
    (1, 1),   # southeast
]

# Valid move squares
VALID_MOVES = set("abcdefgh12345678")


def square_to_coords(s):
    """Convert 'a1' to (row, col) where row 0 is rank 1."""
    col = ord(s[0].lower()) - ord('a')
    row = int(s[1]) - 1
    return (row, col)


def coords_to_square(row, col):
    """Convert (row, col) to 'a1' format."""
    return chr(col + ord('a')) + str(row + 1)


def board_to_list(board):
    """Ensure board is a list of 8 strings."""
    if isinstance(board, str):
        return [board]
    return board


def parse_board(board_data):
    """Parse board into a list of 8 strings."""
    b = board_to_list(board_data)
    return [row.upper() for row in b]


def is_legal_move(board, move, to_move):
    """Check if a move is legal: empty square and at least one flip."""
    row, col = square_to_coords(move)
    
    # Must be on the board
    if row < 0 or row > 7 or col < 0 or col > 7:
        return False
    if board[row][col] != '.':
        return False
    
    opponent = 'W' if to_move == 'B' else 'B'
    
    # Check all 8 directions for flips
    flips = []
    for dr, dc in DIRECTIONS:
        r, c = row + dr, col + dc
        while 0 <= r < 8 and 0 <= c < 8 and board[r][c] == opponent:
            flips.append((r, c))
            r += dr
            c += dc
        
        # Must have our own piece at the end of the chain (after collecting opponents)
        if len(flips) > 0 and 0 <= r < 8 and 0 <= c < 8:
            if board[r][c] == to_move:
                flips.append((r, c))
    
    return len(flips) > 0


def get_legal_moves(board, to_move):
    """Generate all legal moves for the given player."""
    moves = []
    opponent = 'W' if to_move == 'B' else 'B'
    
    for row in range(8):
        for col in range(8):
            if board[row][col] != '.' and board[row][col] == to_move:
                continue
            
            if is_legal_move(board, coords_to_square(row, col), to_move):
                moves.append(coords_to_square(row, col))
    
    return moves


def apply_move(board, move, to_move):
    """Apply a move to the board and return the new board."""
    row, col = square_to_coords(move)
    new_board = [list(row) for row in board]  # Deep copy as list of lists
    
    # Place the piece
    new_board[row][col] = to_move
    
    # Flip opponent pieces in all directions
    opponent = 'W' if to_move == 'B' else 'B'
    
    for dr, dc in DIRECTIONS:
        r, c = row + dr, col + dc
        while 0 <= r < 8 and 0 <= c < 8 and new_board[r][c] == opponent:
            new_board[r][c] = to_move
            r += dr
            c += dc
    
    return [''.join(row) for row in new_board]


def count_pieces(board, color):
    """Count pieces of the given color."""
    return sum(1 for row in board for cell in row if cell == color)


def evaluate_board(board, to_move):
    """Evaluate board position. Returns score for to_move's perspective."""
    # Corner bonus (highest value)
    corners = [(0, 0), (0, 7), (7, 0), (7, 7)]
    corner_score = 0
    for row, col in corners:
        if board[row][col] == to_move:
            corner_score += 15
    
    # Mobility score (number of legal moves opponent has) - we want our mobility high
    b_moves = get_legal_moves(board, 'B')
    w_moves = get_legal_moves(board, 'W')
    
    mobility_b = len(b_moves)
    mobility_w = len(w_moves)
    
    # Mobility differential: we want high mobility for us
    if to_move == 'B':
        mobility_score = mobility_b - mobility_w + corner_score
    else:
        mobility_score = mobility_w - mobility_b + corner_score
    
    # Piece count (with bias towards current player's advantage)
    b_count = count_pieces(board, 'B')
    w_count = count_pieces(board, 'W')
    
    if to_move == 'B':
        piece_score = b_count * 10 - w_count * 5
    else:
        piece_score = w_count * 10 - b_count * 5
    
    # Stability: pieces protected by neighbors
    stability = 0
    for row in range(8):
        for col in range(8):
            if board[row][col] == to_move:
                neighbors = sum(1 for r, c in DIRECTIONS 
                               if 0 <= r < 8 and 0 <= c < 8 and board[r][c] != '.')
                stability += neighbors * 2
    
    # Combine scores
    score = mobility_score + piece_score + (stability / 4)
    return score


def minimax(board, to_move, depth, alpha, beta, max_depth):
    """Alpha-beta minimax."""
    if depth == 0 or get_legal_moves(board, to_move) == []:
        return evaluate_board(board, to_move), depth
    
    opponent = 'W' if to_move == 'B' else 'B'
    
    # Get and sort legal moves for efficiency (best first)
    moves = sorted(get_legal_moves(board, to_move), 
                   key=lambda m: evaluate_board(apply_move(list(board), m, to_move), 'W'), reverse=True)
    
    best_score = -float('inf')
    best_move = None
    
    for move in moves:
        new_board = apply_move(list(board), move, to_move)
        score, _ = minimax(new_board, opponent, depth - 1, alpha, beta, max_depth)
        
        if score > best_score:
            best_score = score
            best_move = move
        
        alpha = max(alpha, best_score)
        if alpha >= beta:
            break
    
    return best_score, best_move


def get_best_move(board, to_move, time_limit_ms):
    """Find the best move within time limit."""
    moves = get_legal_moves(board, to_move)
    
    if not moves:
        return None
    
    max_depth = min(3, max(len(moves), 2))
    
    best_score = -float('inf')
    best_moves = []
    
    start_time = time.perf_counter_ns() / 1_000_000  # Convert to ms
    
    for move in sorted(moves, key=lambda m: evaluate_board(apply_move(list(board), m, to_move), 'W'), reverse=True):
        if (time.perf_counter_ns() - start_time) / 1_000_000 > time_limit_ms:
            break
        
        new_board = apply_move(list(board), move, to_move)
        score, depth = minimax(new_board, 'W', max_depth - 1, 
                             -float('inf'), float('inf'), min(max_depth, int(time_limit_ms / 500)))
        
        if score > best_score:
            best_score = score
            best_moves = [move]
        elif abs(score - best_score) < 0.01:
            best_moves.append(move)
    
    return best_moves[0] if best_moves else moves[0]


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
            self._send(200, {
                "name": PLAYER_NAME, 
                "version": PLAYER_VERSION,
                "author_model": AUTHOR_MODEL, 
                "protocol": 1
            })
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
                board_data = body.get("board", ["........"] * 8)
                to_move = body.get("to_move", "B")
                time_limit = body.get("time_per_move_ms", 5000)
                
                board = parse_board(board_data)
                move = get_best_move(board, to_move, time_limit)
                
                if move is None:
                    self._send(200, {"move": "pass"})
                else:
                    self._send(200, {"move": move})
            except Exception as e:
                self._send(500, {"error": str(e)})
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
