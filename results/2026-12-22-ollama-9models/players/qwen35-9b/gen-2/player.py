"""Othello player: implements HTTP server and game logic.

Implements the HTTP side of Player Protocol v1 using only Python standard library.
Author: qwen3.5:9b-ctx256k
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "OthelloBot"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "qwen3.5:9b-ctx256k"


def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as 'd3'.

    board:   list of 8 strings of 8 characters ('B', 'W' or '.');
              board[0] is rank 1, and board[r][c] is square "abcdefgh"[c] + str(r + 1).
    to_move: "B" or "W", the colour you are playing in this request.
    request: the full JSON request (history, move_number, time_per_move_ms, ...).

    You are only called when you have at least one legal move.
    """
    # Get time limit from request (default 5 seconds)
    time_limit_ms = request.get("time_per_move_ms", 5000)
    time_limit = time_limit_ms / 1000.0

    player = to_move
    opponent = 'W' if player == 'B' else 'B'

    # Quick move selection based on position evaluation
    legal_moves = get_legal_moves(board, player, opponent)
    if not legal_moves:
        return "pass"

    # Sort moves by evaluation
    sorted_moves = sort_by_evaluation(board, player, opponent, legal_moves)

    # Take the best move
    return sorted_moves[0][1]


def get_legal_moves(board, player, opponent):
    """Get all legal moves for a player on the given board.
    
    A move is legal if placing a piece there sandwiches opponent pieces 
    between an existing player piece and either another existing player piece
    or an empty square (for opening play).
    """
    directions = [(-1, -1), (-1, 0), (-1, 1),
                   (0, -1),           (0, 1),
                   (1, -1),  (1, 0),  (1, 1)]

    legal_moves = []

    # Special case: empty board - Black can only start at d3 or e4
    if player == 'B' and all(cell == '.' for row in board for cell in row):
        return [(2, 3, [0]), (3, 4, [1])]
    
    for r in range(8):
        for c in range(8):
            if board[r][c] == player or board[r][c] == opponent:
                continue  # Skip non-empty squares
            
            move_r, move_c = r, c
            for dr, dc in directions:
                piece_positions = []
                pr, pc = move_r + dr, move_c + dc
                
                # Scan in this direction looking for opponent pieces
                while 0 <= pr < 8 and 0 <= pc < 8 and board[pr][pc] == opponent:
                    piece_positions.append((pr, pc))
                    pr += dr
                    pc += dc
                
                # Check if we have our own piece or empty square after the opponents
                if len(piece_positions) > 0:
                    next_r, next_c = pr, pc
                    if 0 <= next_r < 8 and 0 <= next_c < 8:
                        if board[next_r][next_c] == player:
                            # Valid sandwich between two existing pieces of our color
                            legal_moves.append((move_r, move_c, piece_positions))
                        elif board[next_r][next_c] == '.':
                            # Opening play: sandwich opponent pieces with empty end
                            legal_moves.append((move_r, move_c, piece_positions))
    
    return legal_moves


def sort_by_evaluation(board, player, opponent, legal_moves):
    """Sort moves by comprehensive evaluation."""
    results = []
    
    for (r, c, positions) in legal_moves:
        score = evaluate_position(r, c) - evaluate_opponent_positions(board, r, c, player, opponent)
        
        # Add position-specific bonuses/penalties
        if (r, c) == (1, 1):  # b2 - dangerous for black
            score -= 50
        elif (r, c) == (6, 6):  # g7 - dangerous for black
            score -= 50
        elif (r, c) == (1, 6):  # g2 - dangerous for white
            score += 50
        elif (r, c) == (6, 1):  # b7 - dangerous for white
            score += 50
            
        results.append((score, f"{chr(ord('a') + c)}{r + 1}"))
    
    # Sort by score descending
    results.sort(key=lambda x: -x[0])
    return results


def evaluate_position(r, c):
    """Base evaluation for a position."""
    # Corners are very valuable to own
    if (r, c) == (0, 0):  # a1
        return 200
    if (r, c) == (7, 7):  # h8
        return 200
    if (r, c) == (0, 7):  # h1
        return 200
    if (r, c) == (7, 0):  # a8
        return 200
    
    # Squares adjacent to corners are dangerous
    corner_adjacent = [(1, 1), (1, 6), (6, 1), (6, 6)]
    if (r, c) in corner_adjacent:
        return -30
    
    # Prefer mobility in center and edges
    if r == 0 or r == 7:  # Top/bottom edges
        return 25
    elif c == 0 or c == 7:  # Left/right edges
        return 25
    elif r == 1 or r == 6:  # Near top/bottom
        return 15
    elif c == 1 or c == 6:  # Near left/right
        return 15
    
    # Center squares are good for mobility
    if 2 <= r <= 5 and 2 <= c <= 5:
        return 30
    
    return 15


def evaluate_opponent_positions(board, r, c, player, opponent):
    """Evaluate dangerous positions for the opponent based on their pieces nearby."""
    danger = 0
    directions = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    
    for dr, dc in directions:
        pr, pc = r + dr, c + dc
        while 0 <= pr < 8 and 0 <= pc < 8:
            if board[pr][pc] == opponent:
                danger += 5  # Opponent has pieces nearby - might trap us
            elif board[pr][pc] != '.':
                break
            pr += dr
            pc += dc
    
    return danger


def main():
    port = int(os.environ.get("PORT", "8080"))
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"{PLAYER_NAME} listening on port {port}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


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


if __name__ == "__main__":
    main()
