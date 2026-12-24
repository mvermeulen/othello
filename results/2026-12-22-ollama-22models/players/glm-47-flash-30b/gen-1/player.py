"""Othello player: starter template.

Implements the HTTP side of Player Protocol v1 (see PLAYER_SPEC.md) using
only the Python standard library. Your job is to implement ``choose_move``.

Run locally:   PORT=8080 python player.py
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "smart-othello-player"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "glm-4.7-flash:latest-ctx198k"

# Board dimensions
ROWS = 8
COLS = 8
COLS_STR = "abcdefgh"

# Direction vectors for 8 neighbors
DIRECTIONS = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1)
]

# Position weights - corners are most valuable, then squares adjacent to corners
# Note: positions that give opponent a corner are penalized
POSITION_VALUES = {
    # Corners - never flipped, extremely valuable
    'a1': 100, 'h1': 100, 'a8': 100, 'h8': 100,
    # Squares that can give opponent corner - very dangerous
    'b2': -25, 'g2': -25, 'b7': -25, 'g7': -25,
    # Next to corners - moderately valuable
    'c1': 20, 'f1': 20, 'c8': 20, 'f8': 20,
    'a2': 20, 'h2': 20, 'a7': 20, 'h7': 20,
    # Next to dangerous squares - okay value
    'b1': -10, 'g1': -10, 'b8': -10, 'g8': -10,
    'a3': -10, 'h3': -10, 'a6': -10, 'h6': -10,
    # Central squares - valuable
    'd4': 50, 'd5': 50, 'e4': 50, 'e5': 50,
    'd3': 30, 'e3': 30, 'd6': 30, 'e6': 30,
    'c4': 30, 'f4': 30, 'c5': 30, 'f5': 30,
    'c3': 10, 'f3': 10, 'c6': 10, 'f6': 10,
    # Other edge squares
    'b4': 10, 'g4': 10, 'b5': 10, 'g5': 10,
    'c2': 0, 'f2': 0, 'c7': 0, 'f7': 0,
    # Deep edge squares
    'b3': 0, 'g3': 0, 'b6': 0, 'g6': 0,
    'a4': 0, 'h4': 0, 'a5': 0, 'h5': 0,
}


def get_position_key(row, col):
    """Convert row and column to board position string like 'd3'."""
    return COLS_STR[col] + str(row + 1)


def get_opponent(player):
    """Return opponent of given player."""
    return 'W' if player == 'B' else 'B'


def get_legal_moves(board, player):
    """Return list of legal moves as (row, col) tuples for given player."""
    legal = []
    opponent = get_opponent(player)

    for row in range(ROWS):
        for col in range(COLS):
            if board[row][col] != '.':
                continue

            # Check if placing here would flip any opponent discs
            can_flip = False
            for dr, dc in DIRECTIONS:
                r, c = row + dr, col + dc
                found_opponent = False

                while 0 <= r < ROWS and 0 <= c < COLS and board[r][c] == opponent:
                    found_opponent = True
                    r += dr
                    c += dc

                # Found a line: opponent disc, then our disc or edge
                if found_opponent and 0 <= r < ROWS and 0 <= c < COLS and board[r][c] == player:
                    can_flip = True
                    break

            if can_flip:
                legal.append((row, col))

    return legal


def flip_discs(board, row, col, player):
    """Flip opponent discs in all valid directions and return new board."""
    opponent = get_opponent(player)
    # Deep copy the board
    new_board = [list(row) for row in board]
    new_board[row][col] = player

    # Check all 8 directions
    for dr, dc in DIRECTIONS:
        flipped = []
        r, c = row + dr, col + dc

        while 0 <= r < ROWS and 0 <= c < COLS and new_board[r][c] == opponent:
            flipped.append((r, c))
            r += dr
            c += dc

        # Flip all opponent discs in this direction if we found a line
        if flipped and 0 <= r < ROWS and 0 <= c < COLS and new_board[r][c] == player:
            for fr, fc in flipped:
                new_board[fr][fc] = player

    return [''.join(row) for row in new_board]


def count_discs(board):
    """Count black and white discs."""
    black = sum(row.count('B') for row in board)
    white = sum(row.count('W') for row in board)
    return black, white


def evaluate_position(board):
    """Evaluate current position. Positive = good for player to move."""
    black, white = count_discs(board)
    disc_diff = black - white

    # Mobility: number of legal moves available
    my_mobility = len(get_legal_moves(board, 'B'))
    opp_mobility = len(get_legal_moves(board, 'W'))
    mobility_score = my_mobility - opp_mobility

    # Positional score based on position weights
    pos_score = 0
    for row in range(ROWS):
        for col in range(COLS):
            square = COLS_STR[col] + str(row + 1)
            disc = board[row][col]
            if disc == 'B':
                pos_score += POSITION_VALUES.get(square, 0)
            elif disc == 'W':
                pos_score -= POSITION_VALUES.get(square, 0)

    # Capture bonus: encourage moves that flip opponent discs
    capture_bonus = black - white + (my_mobility - opp_mobility) * 0.1

    # Combine with weighted factors
    # Positional values (corners) are most important early/mid game
    # Mobility matters more in mid-game
    # Disc advantage is important in all phases
    if my_mobility == 0:  # No moves = definitely bad position
        return -1000

    return capture_bonus * 0.25 + mobility_score * 0.35 + pos_score * 0.4


def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3"."""

    # Get all legal moves
    legal_moves = get_legal_moves(board, to_move)

    # Shouldn't happen per spec, but handle edge case
    if not legal_moves:
        return "pass"

    # Simple greedy approach: evaluate each move and choose best
    # This is fast and effective for well under 5 seconds
    best_score = -float('inf')
    best_move = legal_moves[0]

    for row, col in legal_moves:
        # Simulate move and evaluate resulting position
        new_board = flip_discs(board, row, col, to_move)
        score = evaluate_position(new_board)

        if score > best_score:
            best_score = score
            best_move = (row, col)

    return get_position_key(*best_move)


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