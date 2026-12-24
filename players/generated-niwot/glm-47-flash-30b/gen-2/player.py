"""Othello player: complete implementation.

Implements the HTTP side of Player Protocol v1 (see PLAYER_SPEC.md) using
only the Python standard library. Your job is to implement ``choose_move``.

Run locally:   PORT=8080 python player.py
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "AlphaBeta-Optimal"
PLAYER_VERSION = "2.0"
AUTHOR_MODEL = "glm-4.7-flash:latest-ctx198k"

# --------------------------------------------------------------------------- #
# Board representation and Othello rules
# --------------------------------------------------------------------------- #

# Column and row indices
COLS = "abcdefgh"
ROWS = range(1, 9)

# Direction vectors (dr, dc)
DIRECTIONS = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1)
]

# Position weights for evaluation
# Corners are extremely valuable, X-squares (adjacent to corners) are terrible
POSITION_WEIGHTS = [
    100, -20, 10,  5,  5, 10, -20, 100,
    -20, -50, -2, -2, -2, -2, -50, -20,
    10,  -2, -1, -1, -1, -1,  -2,  10,
     5,  -2, -1, -1, -1, -1,  -2,   5,
     5,  -2, -1, -1, -1, -1,  -2,   5,
    10,  -2, -1, -1, -1, -1,  -2,  10,
    -20, -50, -2, -2, -2, -2, -50, -20,
    100, -20, 10,  5,  5, 10, -20, 100
]

def col_from_char(c):
    return COLS.index(c.lower())

def row_from_char(r):
    return int(r) - 1

def make_move(board, move, color):
    """Return a new board with the move applied. Does NOT validate legality."""
    # Handle move that might be integer or string
    move = str(move)
    c = col_from_char(move[0])
    r = int(move[1]) - 1

    # Make a copy of the board as mutable lists
    new_board = [list(row) for row in board]

    # Place the piece
    new_board[r][c] = color

    # Flip pieces in each direction
    for dr, dc in DIRECTIONS:
        r2, c2 = r + dr, c + dc
        to_flip = []
        while 0 <= r2 < 8 and 0 <= c2 < 8 and new_board[r2][c2] in ('B', 'W') and new_board[r2][c2] != color:
            to_flip.append((r2, c2))
            r2 += dr
            c2 += dc
        if 0 <= r2 < 8 and 0 <= c2 < 8 and new_board[r2][c2] == color and to_flip:
            for rf, cf in to_flip:
                new_board[rf][cf] = color

    return [''.join(row) for row in new_board]

def legal_moves(board, color):
    """Return list of legal moves for 'color' (B or W)."""
    opponent = 'W' if color == 'B' else 'B'
    moves = []

    # Keep board as list of strings for consistency
    board_rows = board

    for r in ROWS:
        for c in COLS:
            col_idx = col_from_char(c)
            if board_rows[r-1][col_idx] != '.':
                continue

            # Check if placing here flips anything
            for dr, dc in DIRECTIONS:
                r2 = r + dr
                c2 = col_idx + dc
                found_opponent = False
                while 0 <= r2 < 8 and 0 <= c2 < 8 and board_rows[r2][c2] == opponent:
                    found_opponent = True
                    r2 += dr
                    c2 += dc
                if found_opponent and 0 <= r2 < 8 and 0 <= c2 < 8 and board_rows[r2][c2] == color:
                    moves.append(c + str(r))
                    break

    return moves

def count_discs(board, color):
    """Count discs of a specific color on the board."""
    total = 0
    for row in board:
        total += row.count(color)
    return total

def evaluate(board, color):
    """Evaluate the board from 'color's perspective.
    Returns a positive value for advantage, negative for disadvantage."""
    score = 0

    try:
        # Direct disc count difference
        black = sum(row.count('B') for row in board)
        white = sum(row.count('W') for row in board)
        score += (black - white)

        # Position weights
        for r in ROWS:
            for c in COLS:
                square = board[r-1][col_from_char(c)]
                if square == 'B':
                    score += POSITION_WEIGHTS[(r-1)*8 + col_from_char(c)]
                elif square == 'W':
                    score -= POSITION_WEIGHTS[(r-1)*8 + col_from_char(c)]
    except Exception:
        pass

    return score

# --------------------------------------------------------------------------- #
# Minimax with alpha-beta pruning
# --------------------------------------------------------------------------- #

# Transposition table for move ordering: position -> list of moves
TRANSPOSITION_TABLE = {}

def get_ordered_moves(board, color):
    """Get legal moves with ordering heuristics for better alpha-beta."""
    opponent = 'W' if color == 'B' else 'B'
    moves = legal_moves(board, color)

    # Score each move (static evaluation after making it)
    scored_moves = []
    for move in moves:
        # Make a copy of the board first
        board_copy = [row[:] for row in board]
        try:
            new_board = make_move(board_copy, move, color)
            score = evaluate(new_board, color)
            scored_moves.append((score, move))
        except Exception:
            scored_moves.append((0, move))

    # Sort by score descending
    scored_moves.sort(reverse=True, key=lambda x: x[0])
    return [m for _, m in scored_moves]

def minimax(board, color, depth, alpha, beta, maximizing, start_time, time_limit):
    """Alpha-beta search. Returns (move, score) or (None, score) for leaf nodes."""
    elapsed = time.time() - start_time

    # Check if out of time
    if elapsed > time_limit * 0.95:  # Safety margin
        return None, evaluate(board, color) if maximizing else evaluate(board, 'W' if color == 'B' else 'B')

    if depth == 0:
        return None, evaluate(board, color)

    opponent = 'W' if color == 'B' else 'B'
    moves = get_ordered_moves(board, color)

    if not moves:
        # No moves, pass (but we're called only when we have moves)
        return None, evaluate(board, color)

    if maximizing:
        max_score = -float('inf')
        best_move = None
        for move in moves:
            try:
                new_board = make_move(board, move, color)
                _, score = minimax(new_board, opponent, depth - 1, alpha, beta, False, start_time, time_limit)
                if score > max_score:
                    max_score = score
                    best_move = move
                alpha = max(alpha, score)
                if beta <= alpha:
                    break
            except Exception:
                # Skip illegal or invalid moves
                continue
        return best_move, max_score
    else:
        min_score = float('inf')
        best_move = None
        for move in moves:
            try:
                new_board = make_move(board, move, opponent)
                _, score = minimax(new_board, color, depth - 1, alpha, beta, True, start_time, time_limit)
                if score < min_score:
                    min_score = score
                    best_move = move
                beta = min(beta, score)
                if beta <= alpha:
                    break
            except Exception:
                # Skip illegal or invalid moves
                continue
        return best_move, min_score

def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3".
    Uses iterative deepening alpha-beta search with time management.
    """
    color = to_move
    opponent = 'W' if color == 'B' else 'B'

    start_time = time.time()
    time_limit = request.get('time_per_move_ms', 5000) / 1000.0

    # Get legal moves
    moves = legal_moves(board, color)

    if not moves:
        return moves[0] if moves else "pass"  # Should not happen per spec

    # Simple heuristic: prefer corners
    corner_moves = [m for m in moves if m in ['a1', 'a8', 'h1', 'h8']]
    if corner_moves:
        return corner_moves[0]

    # Opening book: prioritize known good moves
    # Start position legal moves: d3, c4, f5, e6
    # We prefer c4 (corner strategy) and e6 (active corner control)
    start_moves = {'d3', 'c4', 'f5', 'e6'}
    for move in moves:
        if move in start_moves:
            return move

    # Try increasing depths with time management
    best_move = moves[0]
    for depth in range(1, 7):  # Reduced depth for speed
        remaining_time = time_limit - (time.time() - start_time)
        if remaining_time < time_limit * 0.1:
            break

        try:
            move, score = minimax(board, color, depth, -float('inf'), float('inf'),
                                   True, start_time, remaining_time)
            if move:
                best_move = move
        except Exception:
            break

    return best_move

# --------------------------------------------------------------------------- #
# HTTP plumbing
# --------------------------------------------------------------------------- #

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
            except Exception as e:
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