"""Othello player: starter template.

Implements the HTTP side of Player Protocol v1 (see PLAYER_SPEC.md) using
only the Python standard library. Your job is to implement ``choose_move``.

Run locally:   PORT=8080 python player.py
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "AlphaOthello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "qwen3-coder:30b-ctx192k"


def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3".

    board:   list of 8 strings of 8 characters ('B', 'W' or '.');
             board[0] is rank 1, and board[r][c] is square "abcdefgh"[c] + str(r + 1).
    to_move: "B" or "W", the colour you are playing in this request.
    request: the full JSON request (history, move_number, time_per_move_ms, ...).
             "legal_moves" MAY be present but is NOT guaranteed; do not rely on it.

    You are only called when you have at least one legal move.
    """
    # Convert board to a more convenient format
    def parse_board(board):
        """Convert the board from list of strings to 2D array."""
        return [list(row) for row in board]
    
    def square_to_coords(square):
        """Convert square name like 'd3' to coordinates (row, col)."""
        col = ord(square[0]) - ord('a')
        row = int(square[1]) - 1
        return (row, col)
    
    def coords_to_square(row, col):
        """Convert coordinates (row, col) to square name."""
        return chr(ord('a') + col) + str(row + 1)
    
    def is_valid_square(row, col):
        """Check if the square coordinates are valid."""
        return 0 <= row < 8 and 0 <= col < 8
    
    def get_legal_moves(board_array, player):
        """Get all legal moves for the given player."""
        moves = []
        opponent = 'W' if player == 'B' else 'B'
        
        # For each square on the board
        for row in range(8):
            for col in range(8):
                # If the square is empty, check if it's a legal move
                if board_array[row][col] == '.':
                    # Check all 8 directions
                    for dr, dc in [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]:
                        r, c = row + dr, col + dc
                        # Look for opponent discs in this direction
                        found_opponent = False
                        while is_valid_square(r, c) and board_array[r][c] == opponent:
                            found_opponent = True
                            r, c = r + dr, c + dc
                        
                        # If we found opponent discs and then our own disc, it's a legal move
                        if found_opponent and is_valid_square(r, c) and board_array[r][c] == player:
                            moves.append(coords_to_square(row, col))
                            break  # No need to check other directions once we find one valid line
        return moves
    
    def make_move(board_array, player, square):
        """Make a move on the board and return the new board."""
        row, col = square_to_coords(square)
        new_board = [row[:] for row in board_array]  # Deep copy
        new_board[row][col] = player
        
        opponent = 'W' if player == 'B' else 'B'
        
        # Flip discs in all directions
        for dr, dc in [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]:
            r, c = row + dr, col + dc
            # Look for opponent discs in this direction
            line_to_flip = []
            while is_valid_square(r, c) and new_board[r][c] == opponent:
                line_to_flip.append((r, c))
                r, c = r + dr, c + dc
            
            # If we found opponent discs and then our own disc, flip the line
            if line_to_flip and is_valid_square(r, c) and new_board[r][c] == player:
                for flip_row, flip_col in line_to_flip:
                    new_board[flip_row][flip_col] = player
        
        return new_board
    
    def evaluate_board(board_array):
        """Evaluate the board position using a simple heuristic."""
        # Corner evaluation
        corners = [(0, 0), (0, 7), (7, 0), (7, 7)]
        corner_value = 0
        for row, col in corners:
            if board_array[row][col] == 'B':
                corner_value += 100
            elif board_array[row][col] == 'W':
                corner_value -= 100
        
        # Mobility evaluation (number of legal moves)
        black_moves = len(get_legal_moves(board_array, 'B'))
        white_moves = len(get_legal_moves(board_array, 'W'))
        mobility_value = black_moves - white_moves
        
        # Disc difference
        black_discs = sum(row.count('B') for row in board_array)
        white_discs = sum(row.count('W') for row in board_array)
        disc_value = black_discs - white_discs
        
        # Stability evaluation (discs near corners are more stable)
        stability = 0
        # Check squares adjacent to corners
        corner_adjacent = [
            (0, 1), (1, 0), (1, 1),   # top-left corner adjacents
            (0, 6), (1, 7), (1, 6),   # top-right corner adjacents  
            (6, 0), (7, 1), (6, 1),   # bottom-left corner adjacents
            (6, 7), (7, 6), (6, 6)    # bottom-right corner adjacents
        ]
        
        for row, col in corner_adjacent:
            if is_valid_square(row, col):
                if board_array[row][col] == 'B':
                    stability += 10
                elif board_array[row][col] == 'W':
                    stability -= 10
        
        # Return combined evaluation
        return disc_value * 0.3 + mobility_value * 0.2 + corner_value * 0.4 + stability * 0.1
    
    def alphabeta(board_array, player, depth, alpha, beta, maximizing_player):
        """Alpha-beta minimax search."""
        if depth == 0:
            return evaluate_board(board_array)
        
        opponent = 'W' if player == 'B' else 'B'
        legal_moves = get_legal_moves(board_array, player)
        
        if not legal_moves:
            # If no moves, check if opponent can move
            opponent_moves = get_legal_moves(board_array, opponent)
            if not opponent_moves:
                # Game over - return final score
                black_discs = sum(row.count('B') for row in board_array)
                white_discs = sum(row.count('W') for row in board_array)
                return black_discs - white_discs if maximizing_player else white_discs - black_discs
            else:
                # Pass turn to opponent
                return alphabeta(board_array, opponent, depth - 1, alpha, beta, not maximizing_player)
        
        if maximizing_player:
            max_eval = float('-inf')
            for move in legal_moves:
                new_board = make_move(board_array, player, move)
                eval_score = alphabeta(new_board, opponent, depth - 1, alpha, beta, False)
                max_eval = max(max_eval, eval_score)
                alpha = max(alpha, eval_score)
                if beta <= alpha:
                    break  # Beta cutoff
            return max_eval
        else:
            min_eval = float('inf')
            for move in legal_moves:
                new_board = make_move(board_array, player, move)
                eval_score = alphabeta(new_board, opponent, depth - 1, alpha, beta, True)
                min_eval = min(min_eval, eval_score)
                beta = min(beta, eval_score)
                if beta <= alpha:
                    break  # Alpha cutoff
            return min_eval
    
    # Get legal moves
    legal_moves = get_legal_moves(parse_board(board), to_move)
    
    # If only one move, play it
    if len(legal_moves) == 1:
        return legal_moves[0]
    
    # Simple heuristic: prioritize corners and edge squares
    corner_squares = ['a1', 'h1', 'a8', 'h8']
    side_squares = ['b1', 'c1', 'd1', 'e1', 'f1', 'g1', 'b8', 'c8', 'd8', 'e8', 'f8', 'g8',
                    'a2', 'a3', 'a4', 'a5', 'a6', 'a7', 'h2', 'h3', 'h4', 'h5', 'h6', 'h7']
    
    # Prefer corner moves if available
    for move in legal_moves:
        if move in corner_squares:
            return move
    
    # Prefer side moves if available  
    for move in legal_moves:
        if move in side_squares:
            return move
    
    # If no corners or sides, use a quick search to find the best move
    # Use iterative deepening with depth 2-3 and early termination for faster response
    best_move = None
    best_value = float('-inf') if to_move == 'B' else float('inf')
    
    # For better performance, do a shallow but efficient search
    depth = 3
    
    # Early pruning: if we can find a move that is clearly good (like taking a corner)
    # we might not need to search all moves
    for move in legal_moves:
        # If the move is a corner or side square, evaluate it more carefully
        new_board = make_move(parse_board(board), to_move, move)
        opponent = 'W' if to_move == 'B' else 'B'
        eval_score = alphabeta(new_board, opponent, depth - 1, float('-inf'), float('inf'), False)
        
        if to_move == 'B':
            if eval_score > best_value:
                best_value = eval_score
                best_move = move
        else:
            if eval_score < best_value:
                best_value = eval_score
                best_move = move
    
    return best_move if best_move is not None else legal_moves[0]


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
