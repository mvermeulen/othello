"""Othello player: implements the HTTP server and game logic."""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "OthelloAI"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "qwen3.5:9b-ctx256k"

# Directions: (col_delta, row_delta)
DIRECTIONS = [
    (-1, -1), (0, -1), (1, -1),
    (-1, 0),           (1, 0),
    (-1, 1),  (0, 1),  (1, 1)
]

SQUARES = {
    (0, 0): 'a1', (1, 0): 'b1', (2, 0): 'c1', (3, 0): 'd1',
    (4, 0): 'e1', (5, 0): 'f1', (6, 0): 'g1', (7, 0): 'h1',
    (0, 1): 'a2', (1, 1): 'b2', (2, 1): 'c2', (3, 1): 'd2',
    (4, 1): 'e2', (5, 1): 'f2', (6, 1): 'g2', (7, 1): 'h2',
    (0, 2): 'a3', (1, 2): 'b3', (2, 2): 'c3', (3, 2): 'd3',
    (4, 2): 'e3', (5, 2): 'f3', (6, 2): 'g3', (7, 2): 'h3',
    (0, 3): 'a4', (1, 3): 'b4', (2, 3): 'c4', (3, 3): 'd4',
    (4, 3): 'e4', (5, 3): 'f4', (6, 3): 'g4', (7, 3): 'h4',
    (0, 4): 'a5', (1, 4): 'b5', (2, 4): 'c5', (3, 4): 'd5',
    (4, 4): 'e5', (5, 4): 'f5', (6, 4): 'g5', (7, 4): 'h5',
    (0, 5): 'a6', (1, 5): 'b6', (2, 5): 'c6', (3, 5): 'd6',
    (4, 5): 'e6', (5, 5): 'f6', (6, 5): 'g6', (7, 5): 'h6',
    (0, 6): 'a7', (1, 6): 'b7', (2, 6): 'c7', (3, 6): 'd7',
    (4, 6): 'e7', (5, 6): 'f7', (6, 6): 'g7', (7, 6): 'h7',
    (0, 7): 'a8', (1, 7): 'b8', (2, 7): 'c8', (3, 7): 'd8',
    (4, 7): 'e8', (5, 7): 'f8', (6, 7): 'g8', (7, 7): 'h8',
}

col_names = 'abcdefgh'


def sq_to_coord(sq):
    """Convert square name like 'd3' to (col, row) coordinates."""
    col = ord(sq[0]) - ord('a')
    row = int(sq[1]) - 1
    return (col, row)


def get_flips(board, col, row, color):
    """
    Return list of all squares that would be flipped by placing a disc at (col, row).
    
    board: list of strings representing the board.
    col, row: coordinates (0-indexed) of the move.
    color: 'B' or 'W'.
    """
    player_char = color
    opponent_char = 'W' if color == 'B' else 'B'
    flips = []
    
    for dc, dr in DIRECTIONS:
        opp_list = []
        for steps in range(1, 8):
            nc, nr = col + dc * steps, row + dr * steps
            if nr < 0 or nr > 7 or nc < 0 or nc > 7:
                break
            cell = board[nr][nc]
            if cell == player_char:
                # Found our own piece at the end of a line
                for c, r in opp_list:
                    flips.append((c, r))
                break
            elif cell == opponent_char:
                # Continue looking for our piece
                opp_list.append((nc, nr))
            else:
                # Empty square or wrong color - line is broken
                break
    
    return flips


def make_move(board, move_str, color):
    """Make a move and return the new board (as list of lists) and flipped squares."""
    col, row = sq_to_coord(move_str)
    player_char = color
    opponent_char = 'W' if color == 'B' else 'B'
    
    # Convert to list of lists for mutability
    new_board = [list(row_str) for row_str in board]
    
    # Place the piece
    new_board[row][col] = player_char
    
    # Flip opponent pieces
    flips = get_flips(board, col, row, color)
    for c, r in flips:
        new_board[r][c] = player_char
    
    return new_board


def is_square_legal(board, move, color):
    """Check if a move is legal for the given color."""
    col, row = sq_to_coord(move)
    # Square must be empty
    if board[row][col] != '.':
        return False
    
    # Must flip at least one opponent piece
    flips = get_flips(board, col, row, color)
    return len(flips) > 0


def get_legal_moves(board, color):
    """Get all legal moves for the given color."""
    legal = []
    for r in range(8):
        for c in range(8):
            if board[r][c] == '.':
                sq_name = col_names[c] + str(r + 1)
                if is_square_legal(board, sq_name, color):
                    legal.append(sq_name)
    return legal


def count_discs(board, color):
    """Count discs of a given color."""
    count = 0
    for row in board:
        count += row.count(color)
    return count


def get_opponent(color):
    """Return opponent color."""
    return 'W' if color == 'B' else 'B'


def evaluate_move_score(board, move_str, color):
    """
    Evaluate a specific move for the given color.
    Returns (score) where score is from to_move's perspective.
    Only considers legal moves - if not legal, returns very bad score.
    """
    col, row = sq_to_coord(move_str)
    
    # First check if legal
    if board[row][col] != '.':
        return float('-inf') if color == 'B' else float('inf')
    
    flips = get_flips(board, col, row, color)
    if len(flips) == 0:
        return float('-inf') if color == 'B' else float('inf')
    
    # Make the move to calculate material advantage after
    new_board = make_move(board, move_str, color)
    
    b_after = count_discs(new_board, 'B')
    w_after = count_discs(new_board, 'W')
    
    if color == 'B':
        base_score = b_after - w_after
    else:
        base_score = w_after - b_after
    
    # Stability bonus after the move (count edge and corner pieces of our color)
    stability_bonus = 0
    for r in range(8):
        for c in range(8):
            if new_board[r][c] == color:
                # Edge bonus (left/right or top/bottom)
                if c == 0 or c == 7:  # Left or right edge
                    stability_bonus += 2.5
                elif r == 0 or r == 7:  # Top or bottom edge
                    stability_bonus += 1.5
    
    # Corner bonus (very valuable - corners are extremely stable)
    corner_squares = ['a1', 'h1', 'a8', 'h8']
    for sq in corner_squares:
        if new_board[sq[1]-1][ord(sq[0]) - ord('a')] == color:
            stability_bonus += 6
    
    # Mobility: count how many moves we'll have after this move vs opponent
    b_moves_after = get_legal_moves(new_board, 'B')
    w_moves_after = get_legal_moves(new_board, 'W')
    
    if color == 'B':
        mobility_diff = len(b_moves_after) - len(w_moves_after)
    else:
        mobility_diff = len(w_moves_after) - len(b_moves_after)
    
    # Normalize mobility (multiply by 0.5 to scale)
    normalized_mobility = max(0, mobility_diff) * 0.3
    
    # Capture bonus - capturing more pieces is generally better
    capture_bonus = len(flips) * 0.2
    
    return base_score + stability_bonus / 5.0 + normalized_mobility + capture_bonus


def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as 'd3'.
    
    board:   list of 8 strings of 8 characters ('B', 'W' or '.');
              board[0] is rank 1, and board[r][c] is square "abcdefgh"[c] + str(r + 1).
    to_move: "B" or "W", the colour you are playing in this request.
    request: the full JSON request (history, move_number, time_per_move_ms, ...).
              "legal_moves" MAY be present but is NOT guaranteed; do not rely on it.
    
    You are only called when you have at least one legal move.
    """
    start_time = time.time()
    
    time_limit_ms = request.get('time_per_move_ms', 5000)
    time_limit_s = time_limit_ms / 1000.0
    
    # Ensure we're working with a copy of the board (list of lists for mutability)
    board_list = [list(row) for row in board]
    
    move_number = request.get('move_number', 1)
    
    # Opening book strategy - only applies to the very first few moves
    if move_number == 1 and to_move == 'B':
        # Black's legal moves in starting position: d3, c4, f5, e6
        # Prefer d3 for solid play
        return 'd3'
    
    if move_number == 2 and to_move == 'W':
        # White's response to d3 - prefer edge play with c4 or e6
        # Try c4 first as it's generally safe
        return 'c4'
    
    # Get all legal moves
    my_moves = get_legal_moves(board_list, to_move)
    
    if not my_moves:
        # This should never happen - we're only called when we have legal moves
        raise RuntimeError(f"No legal moves found for {to_move}!")
    
    # Evaluate each move and sort by score
    def make_eval(move):
        return evaluate_move_score(board_list, move, to_move)
    
    sorted_moves = sorted(my_moves, key=make_eval, reverse=True)
    
    # Use a reasonable depth of search if time permits
    elapsed = time.time() - start_time
    remaining_s = time_limit_s - elapsed
    
    if remaining_s > 0.1:
        # Look at top few moves and return the best
        top_moves = sorted_moves[:5]
        
        # Check if there's a clear best move (significantly better than others)
        best_score = evaluate_move_score(board_list, top_moves[0], to_move)
        second_best = evaluate_move_score(board_list, sorted_moves[1], to_move) \
                      if len(top_moves) > 1 else float('-inf') if to_move == 'B' else float('inf')
        
        threshold = abs(best_score - second_best)
        clear_best = (to_move == 'B' and best_score > second_best + 3) or \
                     (to_move == 'W' and best_score < second_best - 3)
        
        if clear_best:
            return top_moves[0]
    
    # If no clear best move, just pick the highest scored one
    best_move = sorted_moves[0]
    
    # Additional safety: verify it's actually legal (defensive programming)
    if not is_square_legal(board_list, best_move, to_move):
        raise RuntimeError(f"Selected illegal move {best_move}!")
    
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
