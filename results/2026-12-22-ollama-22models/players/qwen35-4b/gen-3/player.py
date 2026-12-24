"""Othello player implementation."""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "qwen3.5-othello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "qwen3.5:4b-ctx256k"


# Directions: (row_delta, col_delta) for the 8 directions
DIRECTIONS = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
]

CORNERS = {('a', '1'), ('h', '1'), ('a', '8'), ('h', '8')}


def square_to_coords(sq):
    """Convert square like 'd4' to (row, col)."""
    col = ord(sq[0].lower()) - ord('a')
    row = int(sq[1:]) - 1
    return row, col


def coords_to_square(row, col):
    """Convert (row, col) to square like 'd4'."""
    cols = "abcdefgh"
    return cols[col] + str(row + 1)


def is_valid_coords(row, col):
    """Check if coords are within board bounds."""
    return 0 <= row < 8 and 0 <= col < 8


def get_flips_for_move(board, move_sq, player):
    """Get list of (r, c, d_row, d_col) for each disc that would be flipped."""
    row, col = square_to_coords(move_sq)
    opponent = 'W' if player == 'B' else 'B'
    flips = []

    for dr, dc in DIRECTIONS:
        r, c = row + dr, col + dc
        consecutive = True
        
        while is_valid_coords(r, c):
            cell = board[r][c]
            if cell == opponent:
                flips.append((r, c, dr, dc))
                r, c = r + dr, c + dc
            else:
                consecutive = False
                break
        
        # Only check for our own disc if we found at least one opponent disc
        if consecutive and is_valid_coords(row + dr, col + dc):
            cell = board[row + dr][col + dc]
            if cell == player:
                flips.append((row + dr, col + dc, dr, dc))

    return flips


def is_legal_move(board, sq, player):
    """Check if a move is legal for the given player."""
    row, col = square_to_coords(sq)
    if board[row][col] != '.':
        return False
    
    flips = get_flips_for_move(board, sq, player)
    return len(flips) > 0


def make_move(board, sq, player):
    """Make a move on the board and return the new board."""
    row, col = square_to_coords(sq)
    
    new_board = [list(row) for row in board]
    new_board[row][col] = player
    
    flips = get_flips_for_move(board, sq, player)
    for r, c, dr, dc in flips:
        new_board[r][c] = player
    
    return new_board


def evaluate_board(board, player):
    """Evaluate the board position from player's perspective."""
    my_color = 'B' if player == 'B' else 'W'
    
    total_score = 0
    
    for r in range(8):
        for c in range(8):
            disc = board[r][c]
            sq_name = coords_to_square(r, c)
            
            if disc == my_color:
                total_score += 1.0
                # Corner weight is highest
                if sq_name in CORNERS:
                    total_score += 2.0
                else:
                    total_score += 0.5
    
    mobility = sum(1 for r in range(8) for c in range(8) 
                   if is_legal_move(board, coords_to_square(r, c), my_color))
    total_score -= mobility * 0.3
    
    return total_score


def get_legal_moves(board, player):
    """Get all legal moves for a player."""
    moves = []
    for r in range(8):
        for c in range(8):
            sq = coords_to_square(r, c)
            if is_legal_move(board, sq, player):
                moves.append(sq)
    return moves


def minimax(board, depth, alpha, beta, maximizing_player, time_left):
    """Minimax with alpha-beta pruning."""
    legal_moves = get_legal_moves(board, 'B') if board[3][3] == 'B' else get_legal_moves(board, 'W')
    
    if not legal_moves or depth == 0:
        score = evaluate_board(board, 'B') if maximizing_player else -evaluate_board(board, 'B')
        return score, None

    # Check for timeout early
    if time_left <= 0.1:
        score = evaluate_board(board, 'B') if maximizing_player else -evaluate_board(board, 'B')
        return score, None

    if maximizing_player:
        max_eval = float('-inf')
        best_move = None
        for move in legal_moves:
            new_board = make_move(board, move, 'B')
            eval_score, _ = minimax(new_board, depth - 1, alpha, beta, False, time_left)
            if eval_score > max_eval:
                max_eval = eval_score
                best_move = move
            alpha = max(alpha, eval_score)
            if beta <= alpha:
                break
        return max_eval, best_move
    else:
        min_eval = float('inf')
        best_move = None
        for move in legal_moves:
            new_board = make_move(board, move, 'W')
            eval_score, _ = minimax(new_board, depth - 1, alpha, beta, True, time_left)
            if eval_score < min_eval:
                min_eval = eval_score
                best_move = move
            beta = min(beta, eval_score)
            if beta <= alpha:
                break
        return min_eval, best_move


def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as 'd3'."""
    time_limit = request.get('time_per_move_ms', 5000) / 1000.0
    
    legal_moves = get_legal_moves(board, to_move)
    
    if len(legal_moves) == 1:
        move = legal_moves[0]
    else:
        max_depth = min(3, int((time_limit - 0.1) / 0.5))
        
        best_score = float('-inf') if to_move == 'B' else float('inf')
        best_moves = []
        
        for move in legal_moves:
            new_board = make_move(board, move, to_move)
            score, _ = minimax(new_board, max_depth - 1, float('-inf'), float('inf'), 
                       to_move == 'B', time_limit)
            
            is_better = False
            if to_move == 'B':
                is_better = score > best_score
            else:
                is_better = score < best_score
            
            if is_better:
                best_score = score
                best_moves = [move]
            elif abs(score - best_score) < 0.1:
                best_moves.append(move)
        
        if len(best_moves) == 1:
            move = best_moves[0]
        else:
            # Tie-break using evaluation score
            for m in best_moves:
                new_board = make_move(board, m, to_move)
                eval_score = evaluate_board(new_board, to_move)
                move = m
                break
    
    return move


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
