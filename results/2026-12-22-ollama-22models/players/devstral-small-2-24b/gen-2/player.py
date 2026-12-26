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


def get_legal_moves(board, color):
    """Get all legal moves for a given color on the current board."""
    legal_moves = []
    opponent = 'W' if color == 'B' else 'B'
    
    for r in range(8):
        for c in range(8):
            if board[r][c] == '.':
                # Check if this square is a legal move
                if is_legal_move(board, r, c, color):
                    legal_moves.append(f"{chr(97 + c)}{r + 1}")
    
    return legal_moves


def is_legal_move(board, r, c, color):
    """Check if a move at (r, c) is legal for the given color."""
    if board[r][c] != '.':
        return False
    
    opponent = 'W' if color == 'B' else 'B'
    directions = [(-1, -1), (-1, 0), (-1, 1), 
                  (0, -1),           (0, 1), 
                  (1, -1),  (1, 0), (1, 1)]
    
    for dr, dc in directions:
        if has_capture(board, r, c, dr, dc, color, opponent):
            return True
    
    return False


def has_capture(board, r, c, dr, dc, color, opponent):
    """Check if there's a capture in the given direction."""
    r += dr
    c += dc
    
    if not (0 <= r < 8 and 0 <= c < 8):
        return False
    
    if board[r][c] != opponent:
        return False
    
    # Move until we hit the edge, an empty square, or our own piece
    while True:
        r += dr
        c += dc
        
        if not (0 <= r < 8 and 0 <= c < 8):
            return False
        
        if board[r][c] == '.':
            return False
        
        if board[r][c] == color:
            return True


def make_move(board, move, color):
    """Make a move on the board and return the new board state."""
    c = ord(move[0]) - 97
    r = int(move[1]) - 1
    
    if board[r][c] != '.':
        return board
    
    new_board = [list(row) for row in board]
    opponent = 'W' if color == 'B' else 'B'
    directions = [(-1, -1), (-1, 0), (-1, 1), 
                  (0, -1),           (0, 1), 
                  (1, -1),  (1, 0), (1, 1)]
    
    # Place the disc
    new_board[r][c] = color
    
    # Flip opponent discs
    for dr, dc in directions:
        flipped = flip_discs(new_board, r, c, dr, dc, color, opponent)
    
    return [''.join(row) for row in new_board]


def flip_discs(board, r, c, dr, dc, color, opponent):
    """Flip discs in the given direction and return True if any were flipped."""
    r += dr
    c += dc
    flipped = []
    
    if not (0 <= r < 8 and 0 <= c < 8):
        return False
    
    if board[r][c] != opponent:
        return False
    
    # Move until we hit the edge, an empty square, or our own piece
    while True:
        flipped.append((r, c))
        r += dr
        c += dc
        
        if not (0 <= r < 8 and 0 <= c < 8):
            return False
        
        if board[r][c] == '.':
            return False
        
        if board[r][c] == color:
            # Flip all captured discs
            for fr, fc in flipped:
                board[fr][fc] = color
            return True


def evaluate_board(board, color):
    """Evaluate the board position from the perspective of the given color."""
    score = 0
    opponent = 'W' if color == 'B' else 'B'
    
    # Corner control (very valuable)
    corners = [(0, 0), (0, 7), (7, 0), (7, 7)]
    for r, c in corners:
        if board[r][c] == color:
            score += 100
        elif board[r][c] == opponent:
            score -= 100
    
    # Edge control
    for r in range(8):
        for c in range(8):
            if (r == 0 or r == 7 or c == 0 or c == 7) and board[r][c] == '.':
                # Check if edge square is adjacent to corner
                if (r, c) in [(0, 1), (0, 6), (7, 1), (7, 6), 
                             (1, 0), (1, 7), (6, 0), (6, 7)]:
                    if board[r][c] == color:
                        score += 5
                    elif board[r][c] == opponent:
                        score -= 5
    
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
    """Calculate stability score - discs that are unlikely to be flipped."""
    opponent = 'W' if color == 'B' else 'B'
    stable = 0
    
    for r in range(8):
        for c in range(8):
            if board[r][c] == color:
                # Check if disc is stable (surrounded by own discs or corners)
                stable += 1
    
    return stable


def alpha_beta(board, depth, alpha, beta, to_move, start_time, time_limit_ms):
    """Alpha-beta pruning search."""
    if depth == 0:
        return evaluate_board(board, to_move)
    
    legal_moves = get_legal_moves(board, to_move)
    
    if not legal_moves:
        # No legal moves, pass
        return evaluate_board(board, to_move)
    
    opponent = 'W' if to_move == 'B' else 'B'
    
    if to_move == 'B':  # Maximizing player
        value = -float('inf')
        for move in legal_moves:
            new_board = make_move(board, move, to_move)
            value = max(value, alpha_beta(new_board, depth - 1, alpha, beta, opponent, start_time, time_limit_ms))
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        return value
    else:  # Minimizing player
        value = float('inf')
        for move in legal_moves:
            new_board = make_move(board, move, to_move)
            value = min(value, alpha_beta(new_board, depth - 1, alpha, beta, opponent, start_time, time_limit_ms))
            beta = min(beta, value)
            if alpha >= beta:
                break
        return value


def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3".

    board:   list of 8 strings of 8 characters ('B', 'W' or '.');
             board[0] is rank 1, and board[r][c] is square "abcdefgh"[c] + str(r + 1).
    to_move: "B" or "W", the colour you are playing in this request.
    request: the full JSON request (history, move_number, time_per_move_ms, ...).
              "legal_moves" MAY be present but is NOT guaranteed; do not rely on it.

    You are only called when you have at least one legal move.
    """
    # Find all legal moves
    legal_moves = get_legal_moves(board, to_move)
    
    if not legal_moves:
        return "pass"
    
    # Time management
    time_limit_ms = request.get("time_per_move_ms", 5000)
    start_time = time.time()
    
    best_move = None
    best_score = -float('inf')
    opponent = 'W' if to_move == 'B' else 'B'
    
    # Alpha-beta search with iterative deepening
    max_depth = 6
    for depth in range(1, max_depth + 1):
        current_time = time.time()
        elapsed = (current_time - start_time) * 1000
        
        if elapsed > time_limit_ms * 0.7:  # Leave 30% time for response
            break
        
        alpha = -float('inf')
        beta = float('inf')
        
        for move in legal_moves:
            new_board = make_move(board, move, to_move)
            score = alpha_beta(new_board, depth - 1, alpha, beta, opponent, start_time, time_limit_ms)
            
            if score > best_score:
                best_score = score
                best_move = move
            
            alpha = max(alpha, score)
            
            # Time check
            current_time = time.time()
            elapsed = (current_time - start_time) * 1000
            if elapsed > time_limit_ms * 0.75:
                break
    
    # If no move found (shouldn't happen as we're guaranteed legal moves), pick first legal move
    if best_move is None and legal_moves:
        best_move = legal_moves[0]
    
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
