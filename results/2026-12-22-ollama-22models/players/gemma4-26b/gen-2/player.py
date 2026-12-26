"""Othello player: Gemma's Othello.
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "Gemma's Othello"
PLAYER_VERSION = "1.1"
AUTHOR_MODEL = "gemma4:26b-ctx256k"

# ---------------------------------------------------------------------------
# Othello Engine
# ---------------------------------------------------------------------------

class Board:
    def __init__(self, board_input):
        self.board = [list(row) for row in board_input]
        self.size = 8

    def get_copy(self):
        return Board(["".join(row) for row in self.board])

    def get_legal_moves(self, color):
        moves = []
        opponent = 'W' if color == 'B' else 'B'
        for r in range(self.size):
            for c in range(self.size):
                if self.board[r][c] == '.':
                    flipped = self.get_flipped_discs(r, c, color, opponent)
                    if flipped:
                        moves.append((r, c))
        return moves

    def get_flipped_discs(self, r, c, color, opponent):
        flipped_all = []
        directions = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1)
        ]
        for dr, dc in directions:
            flipped_this_dir = []
            nr, nc = r + dr, c + dc
            while 0 <= nr < self.size and 0 <= nc < self.size and self.board[nr][nc] == opponent:
                flipped_this_dir.append((nr, nc))
                nr += dr
                nc += dc
            if 0 <= nr < self.size and 0 <= nc < self.size and self.board[nr][nc] == color:
                flipped_all.extend(flipped_this_dir)
        return flipped_all

    def make_move(self, r, c, color):
        opponent = 'W' if color == 'B' else 'B'
        flipped = self.get_flipped_discs(r, c, color, opponent)
        self.board[r][c] = color
        for fr, fc in flipped:
            self.board[fr][fc] = color

    def get_score(self, color):
        opponent = 'W' if color == 'B' else 'B'
        score = 0
        for r in range(self.size):
            for c in range(self.size):
                if self.board[r][c] == color:
                    score += 1
                elif self.board[r][c] == opponent:
                    score -= 1
        return score

class PlayerEngine:
    def __init__(self, board, color):
        self.board = board
        self.color = color
        self.opponent = 'W' if color == 'B' else 'B'
        self.start_time = 0
        self.time_limit = 0
        self.best_move = None

    def set_time_limit(self, limit_ms):
        self.time_limit = limit_ms / 1000.0
        self.start_time = time.perf_counter()

    def is_time_up(self):
        return time.perf_counter() - self.start_time > self.time_limit * 0.8

    def evaluate(self, board, color):
        opponent = 'W' if color == 'B' else 'B'
        score = 0
        
        # Weight table for squares
        # Corners are very valuable
        # Squares next to corners are bad
        # Edges are good
        weights = [
            [100, -20, 10, 5, 5, 10, -20, 100],
            [-20, -50, -2, -2, -2, -2, -50, -20],
            [10, -2, 5, 1, 1, 5, -2, 10],
            [5, -2, 1, 1, 1, 1, -2, 5],
            [5, -2, 1, 1, 1, 1, -2, 5],
            [10, -2, 5, 1, 1, 5, -2, 10],
            [-20, -50, -2, -2, -2, -2, -50, -20],
            [100, -20, 10, 5, 5, 10, -20, 100],
        ]

        for r in range(8):
            for c in range(8):
                if board.board[r][c] == color:
                    score += weights[r][c]
                elif board.board[r][c] == opponent:
                    score -= weights[r][c]

        # Mobility
        my_moves = board.get_legal_moves(color)
        opp_moves = board.get_legal_moves(opponent)
        score += len(my_moves) * 15
        score -= len(opp_moves) * 15

        return score

    def get_move_priority(self, r, c, color):
        # Simple move ordering
        if (r, c) in [(0, 0), (0, 7), (7, 0), (7, 7)]:
            return 100
        if r in [0, 7] or c in [0, 7]:
            return 50
        return 0

    def minimax(self, board, depth, alpha, beta, current_color, maximizing):
        if depth == 0 or self.is_time_up():
            return self.evaluate(board, self.color)

        opponent = 'W' if current_color == 'B' else 'B'
        moves = board.get_legal_moves(current_color)

        if not moves:
            # Current player passes
            opp_moves = board.get_legal_moves(opponent)
            if not opp_moves:
                return self.evaluate(board, self.color)
            else:
                new_board = board.get_copy()
                return self.minimax(new_board, depth - 1, alpha, beta, opponent, not maximizing)

        # Move ordering
        moves.sort(key=lambda m: self.get_move_priority(m[0], m[1], current_color), reverse=True)

        if maximizing:
            max_eval = -float('inf')
            for r, c in moves:
                new_board = board.get_copy()
                new_board.make_move(r, c, current_color)
                eval = self.minimax(new_board, depth - 1, alpha, beta, opponent, False)
                max_eval = max(max_eval, eval)
                alpha = max(alpha, eval)
                if beta <= alpha:
                    break
            return max_eval
        else:
            min_eval = float('inf')
            for r, c in moves:
                new_board = board.get_copy()
                new_board.make_move(r, c, current_color)
                eval = self.minimax(new_board, depth - 1, alpha, beta, opponent, True)
                min_eval = min(min_eval, eval)
                beta = min(beta, eval)
                if beta <= alpha:
                    break
            return min_eval

    def choose_move(self, board):
        moves = board.get_legal_moves(self.color)
        if not moves:
            return None

        # Iterative Deepening
        best_move = moves[0]
        for depth in range(1, 10): # Try increasing depths
            if self.is_time_up():
                break
            
            current_best_move = None
            best_val = -float('inf')
            
            # We need to re-evaluate for each depth
            # To simplify, we just do one minimax call and get the best move from it
            # But minimax returns a value, not a move.
            # Let's do the search properly.
            
            # Sort moves for the top level
            moves.sort(key=lambda m: self.get_move_priority(m[0], m[1], self.color), reverse=True)
            
            temp_best_move = None
            temp_best_val = -float('inf')
            
            for r, c in moves:
                new_board = board.get_copy()
                new_board.make_move(r, c, self.color)
                # Note: the next player is the opponent
                val = self.minimax(new_board, depth - 1, -float('inf'), float('inf'), 
                                   self.opponent, False)
                
                if val > temp_best_val:
                    temp_best_val = val
                    temp_best_move = (r, c)
                
                if self.is_time_up():
                    break
            
            if temp_best_move:
                best_move = temp_best_move
                # If we finished the depth, it's a good sign
            
            if self.is_time_up():
                break
                
        return best_move

# ---------------------------------------------------------------------------
# Revised choose_move for the HTTP handler
# ---------------------------------------------------------------------------

def choose_move_wrapper(board_input, to_move, request):
    board = Board(board_input)
    engine = PlayerEngine(board, to_move)
    engine.set_time_limit(request.get("time_per_move_ms", 5000))
    
    move = engine.choose_move(board)
    
    if move is None:
        return "pass"
    
    cols = "abcdefgh"
    return f"{cols[move[1]]}{move[0] + 1}"


# ---------------------------------------------------------------------------
# HTTP plumbing
# ---------------------------------------------------------------------------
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
                move = choose_move_wrapper(body["board"], body["to_move"], body)
            except Exception as e:
                import traceback
                print(traceback.format_exc(), file=sys.stderr)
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
