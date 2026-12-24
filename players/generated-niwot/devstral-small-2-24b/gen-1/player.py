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

PLAYER_NAME = "Devstral-Othello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "devstral-small-2:24b-ctx128k"


def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3".

    board:   list of 8 strings of 8 characters ('B', 'W' or '.');
             board[0] is rank 1, and board[r][c] is square "abcdefgh"[c] + str(r + 1).
    to_move: "B" or "W", the colour you are playing in this request.
    request: the full JSON request (history, move_number, time_per_move_ms, ...).
              "legal_moves" MAY be present but is NOT guaranteed; do not rely on it.

    You are only called when you have at least one legal move.
    """
    time_limit_ms = request.get("time_per_move_ms", 5000)
    time_limit = time_limit_ms / 1000.0
    
    # Find all legal moves
    legal_moves = get_legal_moves(board, to_move)
    
    if not legal_moves:
        return "pass"
    
    # If only one legal move, play it
    if len(legal_moves) == 1:
        return legal_moves[0]
    
    # Alpha-beta search with iterative deepening
    best_move = None
    best_score = -float('inf')
    depth = 1
    start_time = time.time()
    
    # Order moves by heuristic to improve alpha-beta pruning
    ordered_moves = order_moves(board, to_move, legal_moves)
    
    while time.time() - start_time < time_limit * 0.85:  # Leave 15% safety margin
        current_best = -float('inf')
        current_best_move = None
        
        for move in ordered_moves:
            new_board = make_move(board, to_move, move)
            score = alpha_beta(new_board, depth, -float('inf'), float('inf'), 
                             get_opponent(to_move), start_time, time_limit)
            
            if score > current_best:
                current_best = score
                current_best_move = move
        
        if current_best_move is not None:
            best_move = current_best_move
            best_score = current_best
        
        depth += 1
    
    return best_move


def order_moves(board, color, moves):
    """Order moves by heuristic to improve alpha-beta pruning."""
    # Prioritize corners
    corners = ['a1', 'h1', 'a8', 'h8']
    corner_moves = [m for m in moves if m in corners]
    
    # Then prioritize moves that capture most discs
    other_moves = [m for m in moves if m not in corners]
    
    # Sort by capture count (more captures first)
    capture_counts = []
    for move in other_moves:
        new_board = make_move(board, color, move)
        my_count = sum(row.count(color) for row in new_board)
        capture_counts.append((move, my_count))
    
    capture_counts.sort(key=lambda x: x[1], reverse=True)
    sorted_other = [m[0] for m in capture_counts]
    
    return corner_moves + sorted_other


def get_opponent(color):
    """Return the opponent's color."""
    return 'W' if color == 'B' else 'B'


def get_legal_moves(board, color):
    """Get all legal moves for a given color on the current board."""
    legal_moves = []
    opponent = get_opponent(color)
    
    for r in range(8):
        for c in range(8):
            if board[r][c] == '.':
                # Check if this square is a legal move
                for dr, dc in [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]:
                    if is_legal_move(board, r, c, color, opponent, dr, dc):
                        legal_moves.append(chr(ord('a') + c) + str(r + 1))
                        break
    
    return legal_moves


def is_legal_move(board, r, c, color, opponent, dr, dc):
    """Check if placing a disc at (r, c) is a legal move in direction (dr, dc)."""
    nr, nc = r + dr, c + dc
    
    # Check if the direction has at least one opponent disc followed by our disc
    has_opponent = False
    while 0 <= nr < 8 and 0 <= nc < 8:
        if board[nr][nc] == opponent:
            has_opponent = True
            nr += dr
            nc += dc
        elif board[nr][nc] == color:
            return has_opponent
        else:
            break
    
    return False


def make_move(board, color, move):
    """Make a move on the board and return the new board state."""
    r = int(move[1]) - 1
    c = ord(move[0]) - ord('a')
    opponent = get_opponent(color)
    
    # Create a deep copy of the board
    new_board = [list(row) for row in board]
    
    # Place the disc
    new_board[r][c] = color
    
    # Flip discs in all directions
    for dr, dc in [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]:
        flip_discs(new_board, r, c, color, opponent, dr, dc)
    
    return [''.join(row) for row in new_board]


def flip_discs(board, r, c, color, opponent, dr, dc):
    """Flip discs in a given direction and return True if any were flipped."""
    nr, nc = r + dr, c + dc
    flipped = []
    
    # Find all opponent discs in this direction
    while 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == opponent:
        flipped.append((nr, nc))
        nr += dr
        nc += dc
    
    # If we found our own disc at the end, flip the opponent discs
    if 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == color and flipped:
        for fr, fc in flipped:
            board[fr][fc] = color
        return True
    
    return False


def evaluate_board(board, color):
    """Evaluate the board position from the perspective of the given color."""
    score = 0
    opponent = get_opponent(color)
    
    # Corner control (very valuable)
    corners = [(0,0), (0,7), (7,0), (7,7)]
    for r, c in corners:
        if board[r][c] == color:
            score += 100
        elif board[r][c] == opponent:
            score -= 100
    
    # Edge control (valuable)
    for r in range(8):
        for c in range(8):
            if (r == 0 or r == 7 or c == 0 or c == 7) and board[r][c] == '.':
                # Check if edge square is adjacent to corner
                if (r, c) in [(0,1), (0,6), (7,1), (7,6), (1,0), (1,7), (6,0), (6,7)]:
                    if board[r][c] == color:
                        score -= 20  # Discourages playing next to corners
    
    # Disc count
    my_discs = sum(row.count(color) for row in board)
    opponent_discs = sum(row.count(opponent) for row in board)
    score += (my_discs - opponent_discs) * 10
    
    # Mobility (number of legal moves)
    my_moves = len(get_legal_moves(board, color))
    opponent_moves = len(get_legal_moves(board, opponent))
    score += (my_moves - opponent_moves) * 20
    
    # Stability (discs that won't be flipped)
    score += stability(board, color) * 5
    
    return score


def stability(board, color):
    """Calculate stability: discs that are surrounded by friendly discs."""
    opponent = get_opponent(color)
    stable = 0
    
    for r in range(8):
        for c in range(8):
            if board[r][c] == color:
                stable_disc = True
                for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 8 and 0 <= nc < 8:
                        if board[nr][nc] == opponent:
                            stable_disc = False
                            break
                if stable_disc:
                    stable += 1
    
    return stable


def alpha_beta(board, depth, alpha, beta, to_move, start_time, time_limit):
    """Alpha-beta pruning search."""
    if depth == 0 or time.time() - start_time > time_limit * 0.95:
        return evaluate_board(board, to_move)
    
    legal_moves = get_legal_moves(board, to_move)
    
    if not legal_moves:
        # No legal moves, pass and let opponent move
        opponent = get_opponent(to_move)
        opponent_moves = get_legal_moves(board, opponent)
        if not opponent_moves:
            # Game over, evaluate current board
            return evaluate_board(board, to_move)
        return -evaluate_board(board, opponent)
    
    for move in legal_moves:
        new_board = make_move(board, to_move, move)
        value = -alpha_beta(new_board, depth - 1, -beta, -alpha, get_opponent(to_move), 
                          start_time, time_limit)
        
        if value >= beta:
            return beta
        
        if value > alpha:
            alpha = value
    
    return alpha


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
