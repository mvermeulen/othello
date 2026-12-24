"""Othello player: complete implementation.

Implements the HTTP side of Player Protocol v1 using only Python standard library.
Uses evaluation-based move selection with corner/stability prioritization.
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


PLAYER_NAME = "QwenOthello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "qwen3.5:9b-ctx256k"

# Evaluation weights
CORNERS = 100
SIDE_STABILITY = 20
EDGE_MOBILITY_BONUS = 15


def opponent(color):
    return 'W' if color == 'B' else 'B'


def get_col(square):
    """Get column index from square name (e.g., 'd3' -> 3)."""
    return ord(square[0].lower()) - ord('a')


def get_row(square):
    """Get row index from square name (e.g., 'd3' -> 2, since rows are 1-indexed)."""
    return int(square[1]) - 1


def parse_square_to_coords(square):
    """Convert square like 'd3' to (row_idx, col_idx) tuple."""
    if len(square) < 2:
        return None
    row_idx = get_row(square)
    col_idx = get_col(square)
    # Validate
    if not (0 <= row_idx < 8 and 0 <= col_idx < 8):
        return None
    return (row_idx, col_idx)


def coords_to_square(row_idx, col_idx):
    """Convert (row_idx, col_idx) to square like 'd3'."""
    return f"{['abcdefgh'][col_idx]}{row_idx + 1}"


def make_move(board, square, player):
    """Make a move on the board and return the new board.
    
    Flips all bracketed opponent discs in one or more directions.
    """
    coords = parse_square_to_coords(square)
    if coords is None:
        return board
    
    r, c = coords
    new_board = [list(row) for row in board]  # Make mutable copy
    new_board[r][c] = player
    
    flipped = []
    directions = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    
    for dr, dc in directions:
        i, j = r + dr, c + dc
        opp = opponent(player)
        
        line = []
        while 0 <= i < 8 and 0 <= j < 8 and new_board[i][j] == opp:
            line.append((i, j))
            i += dr
            j += dc
        
        if not line:
            continue
        
        ii, jj = r + dr * (len(line) + 1), c + dc * (len(line) + 1)
        if 0 <= ii < 8 and 0 <= jj < 8 and new_board[ii][jj] == player:
            for pos in line:
                flipped.append(pos)
    
    for pr, pc in set(flipped):
        new_board[pr][pc] = player
    
    return new_board


def is_legal_move(board, square, player):
    """Check if placing a disc at square is legal for the given player."""
    coords = parse_square_to_coords(square)
    if coords is None:
        return False
    
    r, c = coords
    
    # Square must be empty
    if board[r][c] != '.':
        return False
    
    directions = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    
    for dr, dc in directions:
        i, j = r + dr, c + dc
        opp = opponent(player)
        
        line = []
        while 0 <= i < 8 and 0 <= j < 8 and board[i][j] == opp:
            line.append((i, j))
            i += dr
            j += dc
        
        if not line:
            continue
        
        ii, jj = r + dr * (len(line) + 1), c + dc * (len(line) + 1)
        if 0 <= ii < 8 and 0 <= jj < 8 and board[ii][jj] == player:
            return True
    
    return False


def count_legal_moves(board, player):
    """Count all legal moves for a player."""
    count = 0
    directions = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    
    for r in range(8):
        for c in range(8):
            if board[r][c] == '.':
                for dr, dc in directions:
                    i, j = r + dr, c + dc
                    opp = opponent(player)
                    
                    line = []
                    while 0 <= i < 8 and 0 <= j < 8 and board[i][j] == opp:
                        line.append((i, j))
                        i += dr
                        j += dc
                    
                    if not line:
                        continue
                    
                    ii, jj = r + dr * (len(line) + 1), c + dc * (len(line) + 1)
                    if 0 <= ii < 8 and 0 <= jj < 8 and board[ii][jj] == player:
                        count += 1
                        break
    
    return count


def get_legal_moves(board, player):
    """Get all legal moves for a player as square names."""
    moves = []
    directions = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    
    for r in range(8):
        for c in range(8):
            if board[r][c] == '.':
                is_legal = False
                for dr, dc in directions:
                    i, j = r + dr, c + dc
                    opp = opponent(player)
                    
                    line = []
                    while 0 <= i < 8 and 0 <= j < 8 and board[i][j] == opp:
                        line.append((i, j))
                        i += dr
                        j += dc
                    
                    if not line:
                        continue
                    
                    ii, jj = r + dr * (len(line) + 1), c + dc * (len(line) + 1)
                    if 0 <= ii < 8 and 0 <= jj < 8 and board[ii][jj] == player:
                        is_legal = True
                        break
                
                if is_legal:
                    moves.append(coords_to_square(r, c))
    
    return moves


def evaluate_position(board, my_player):
    """Evaluate a board position. Positive = good for my_player."""
    
    # Count discs
    black_count = sum(row.count('B') for row in board)
    white_count = sum(row.count('W') for row in board)
    
    if my_player == 'B':
        my_discs = black_count
        opp_discs = white_count
    else:
        my_discs = white_count
        opp_discs = black_count
    
    # Material advantage (normalized)
    material_advantage = (my_discs - opp_discs) * 1.5
    
    # Corner evaluation
    corner_positions = [(0, 0), (0, 7), (7, 0), (7, 7)]
    corners_valued = 0
    for r, c in corner_positions:
        if board[r][c] == my_player:
            corners_valued += CORNERS
    
    # Side stability - evaluate each piece's position quality
    side_stability = 0
    directions = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    
    for r in range(8):
        for c in range(8):
            if board[r][c] == my_player:
                protected_count = 0
                
                for dr, dc in directions:
                    i, j = r + dr, c + dc
                    is_protection = False
                    
                    if not (0 <= i < 8 and 0 <= j < 8):
                        is_protection = True
                    elif board[i][j] != my_player:
                        is_protection = True
                
                if is_protection:
                    protected_count += 1
                
                if (r, c) not in corner_positions:
                    if r == 0 or r == 7:
                        side_stability += min(protected_count, 4) * 25
                    elif c == 0 or c == 7:
                        side_stability += min(protected_count, 4) * 25
                    elif protected_count >= 3:
                        side_stability += 18
                    elif protected_count >= 2:
                        side_stability += 10
                    elif protected_count >= 1:
                        side_stability += 5
    
    # Mobility bonus
    mob_b = count_legal_moves(board, 'B')
    mob_w = count_legal_moves(board, 'W')
    
    if my_player == 'B':
        mobility_bonus = (mob_b - mob_w) * EDGE_MOBILITY_BONUS
    else:
        mobility_bonus = (mob_w - mob_b) * EDGE_MOBILITY_BONUS
    
    return corners_valued + side_stability + material_advantage + mobility_bonus


def apply_move(board, square, player):
    """Apply a move to the board and return the modified board."""
    coords = parse_square_to_coords(square)
    if coords is None:
        return board
    
    new_board = [row[:] for row in board]
    r, c = coords
    new_board[r][c] = player
    
    flipped = []
    directions = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    
    for dr, dc in directions:
        i, j = r + dr, c + dc
        opp = opponent(player)
        
        line = []
        while 0 <= i < 8 and 0 <= j < 8 and new_board[i][j] == opp:
            line.append((i, j))
            i += dr
            j += dc
        
        if not line:
            continue
        
        ii, jj = r + dr * (len(line) + 1), c + dc * (len(line) + 1)
        if 0 <= ii < 8 and 0 <= jj < 8 and new_board[ii][jj] == player:
            for pos in line:
                flipped.append(pos)
    
    for pr, pc in set(flipped):
        new_board[pr][pc] = player
    
    return new_board


def choose_move(board, to_move, request):
    """Return the move to play.

    board:   list of 8 strings of 8 characters ('B', 'W' or '.');
              board[0] is rank 1, and board[r][c] is square "abcdefgh"[c] + str(r + 1).
    to_move: "B" or "W", the colour you are playing in this request.
    request: the full JSON request (history, move_number, time_per_move_ms, ...).

    You are only called when you have at least one legal move.
    """
    start_time = time.time()
    total_time_ms = request.get("time_per_move_ms", 5000)
    elapsed_ms = (time.time() - start_time) * 1000
    remaining_time_ms = max(200, total_time_ms - elapsed_ms)
    
    # Convert board to mutable list of lists
    b = [list(row) for row in board]
    
    # Opening position: Black's first move from start position
    if to_move == 'B' and (b[3][3] == 'W' and b[3][4] == 'B' and 
                           b[4][3] == 'B' and b[4][4] == 'W'):
        return "d3"
    
    # Get all legal moves
    legal_moves = get_legal_moves(b, to_move)
    
    if not legal_moves:
        # Should not happen based on spec - should always have at least one legal move
        return legal_moves[0] if legal_moves else "a1"
    
    best_move = None
    best_score = float('-inf') if to_move == 'B' else float('inf')
    
    for move in legal_moves:
        new_board = apply_move(b, move, to_move)
        score = evaluate_position(new_board, to_move)
        
        if (to_move == 'B' and score > best_score) or \
           (to_move == 'W' and score < best_score):
            best_score = score
            best_move = move
    
    return best_move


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
                import traceback
                print(f"Error: {type(e).__name__}: {e}", file=sys.stderr)
                traceback.print_exc()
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
