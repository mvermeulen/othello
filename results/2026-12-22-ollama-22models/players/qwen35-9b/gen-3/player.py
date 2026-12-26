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

PLAYER_NAME = "alpha-othello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "qwen3.5:9b-ctx256k"

# Direction deltas for the 8 directions (horizontal, vertical, diagonal)
DIRECTIONS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def get_flips(board, r, c, color):
    """Given an empty position and a color, return list of positions of opponent discs that would flip."""
    if board[r][c] != '.':
        return []

    opponent = 'W' if color == 'B' else 'B'
    flips = []

    for dr, dc in DIRECTIONS:
        piece_positions = []
        nr, nc = r + dr, c + dc

        # Walk in this direction until we hit a non-opponent piece or edge
        while 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == opponent:
            piece_positions.append((nr, nc))
            nr += dr
            nc += dc

        # If we found at least one opponent disc and now have our own color, all pieces in between flip
        if piece_positions and (0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == color):
            flips.extend(piece_positions)

    return flips


def find_all_moves(board, color):
    """Find all legal moves for the given color."""
    moves = []
    for r in range(8):
        for c in range(8):
            if board[r][c] == '.':
                flips = get_flips(board, r, c, color)
                if flips:
                    moves.append((r, c))
    return moves


def apply_move(board, r, c, color):
    """Apply a move to the board, flipping discs in place. Returns new board as list of strings."""
    new_board = [list(row) for row in board]
    new_board[r][c] = color

    opponent = 'W' if color == 'B' else 'B'
    for dr, dc in DIRECTIONS:
        nr, nc = r + dr, c + dc

        # Find all opponent pieces starting from (nr, nc)
        piece_positions = []
        while 0 <= nr < 8 and 0 <= nc < 8 and new_board[nr][nc] == opponent:
            piece_positions.append((nr, nc))
            nr += dr
            nc += dc

        # If we found our own color after some opponent pieces, flip them all
        if piece_positions and (0 <= nr < 8 and 0 <= nc < 8 and new_board[nr][nc] == color):
            for pr, pc in piece_positions:
                new_board[pr][pc] = color

    return ["".join(row) for row in new_board]


def count_mobility(board, color):
    """Count number of legal moves available to the given color."""
    return len(find_all_moves(board, color))


def count_stable_territory(board, color):
    """Count territory that is hard to flip (near edges/corners)."""
    safe = 0
    corners = [(0, 0), (0, 7), (7, 0), (7, 7)]
    for r, c in corners:
        if board[r][c] == color:
            safe += 4  # Full corner control

    for c in range(1, 7):
        if board[0][c] == color:
            safe += 2  # Top edge
        if board[7][c] == color:
            safe += 2  # Bottom edge

    for r in range(1, 7):
        if board[r][0] == color:
            safe += 2  # Left edge
        if board[r][7] == color:
            safe += 2  # Right edge

    return safe


def evaluate_position(board, color):
    """Evaluate a board position from the perspective of 'color'."""
    corners = [(0, 0), (0, 7), (7, 0), (7, 7)]
    my_corners = sum(1 for r, c in corners if board[r][c] == color)

    # Corner control is extremely valuable - never be first in a corner
    opp_corners = sum(1 for r, c in corners if board[r][c] != '.' and board[r][c] != color)

    # Edge control - edges are generally stable territory
    edge_territory = 0
    for c in range(1, 7):
        if board[0][c] == color:
            edge_territory += 3
        if board[7][c] == color:
            edge_territory += 3
    for r in range(1, 7):
        if board[r][0] == color:
            edge_territory += 3
        if board[r][7] == color:
            edge_territory += 3

    # Mobility is crucial - having more legal moves than opponent means better position
    my_mobility = count_mobility(board, color)
    opp_mobility = count_mobility(board, 'W' if color == 'B' else 'B')

    # Disc count matters but is less important than mobility and stability
    my_discs = sum(row.count(color) for row in board)
    opp_discs = sum(row.count('W' if color == 'B' else 'B') for row in board)

    # Stability: pieces near edges/corners are harder to flip
    my_stable = count_stable_territory(board, color)
    opp_stable = count_stable_territory(board, 'W' if color == 'B' else 'B')

    # Combined evaluation - corners > mobility > stability > disc count
    score = (my_corners - opp_corners) * 20 + \
            (my_mobility - opp_mobility) * 5 + \
            (my_stable - opp_stable) * 2 + \
            (my_discs - opp_discs)

    return score


def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as 'd3'."""
    start_time = time.time()

    time_limit_ms = request.get('time_per_move_ms', 5000)

    my_legal_moves = find_all_moves(board, to_move)

    if not my_legal_moves:
        return "pass"

    best_move = None
    best_score = float('-inf') if to_move == 'B' else float('inf')

    for move in my_legal_moves:
        r, c = move
        next_board = apply_move(board, r, c, to_move)

        # Quick evaluation - this is fast enough for all positions
        score = evaluate_position(next_board, to_move) - evaluate_position(next_board, 'W' if to_move == 'B' else 'B')

        if score > best_score:
            best_score = score
            best_move = move

    if best_move is None:
        # Shouldn't happen, but fallback to first legal move
        best_move = my_legal_moves[0]

    return f"{chr(ord('a') + best_move[1])}{best_move[0] + 1}"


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
