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

PLAYER_NAME = "GemmaOthello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "gemma4:12b-ctx256k"  # the model that wrote this player


class OthelloBoard:
    def __init__(self, board):
        self.board = [list(row) for row in board]

    def get_square(self, row, col):
        if 0 <= row < 8 and 0 <= col < 8:
            return self.board[row][col]
        return None

    def get_legal_moves(self, to_move):
        moves = []
        for r in range(8):
            for c in range(8):
                if self.board[r][c] == ".":
                    if self.is_legal(r, c, to_move):
                        moves.append(f"{chr(ord('a') + c)}{r + 1}")
        return moves

    def is_legal(self, r, c, to_move):
        opponent = "W" if to_move == "B" else "B"
        directions = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1)
        ]
        for dr, dc in directions:
            temp_r, temp_c = r + dr, c + dc
            line = []
            while self.get_square(temp_r, temp_c) == opponent:
                line.append((temp_r, temp_c))
                temp_r += dr
                temp_c += dc
            if len(line) > 0 and self.get_square(temp_r, temp_c) == to_move:
                return True
        return False

    def apply_move(self, move_str, to_move):
        c = ord(move_str[0]) - ord('a')
        r = int(move_str[1:]) - 1
        self.board[r][c] = to_move
        opponent = "W" if to_move == "B" else "B"
        directions = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1)
        ]
        for dr, dc in directions:
            temp_r, temp_c = r + dr, c + dc
            line = []
            while self.get_square(temp_r, temp_c) == opponent:
                line.append((temp_r, temp_c))
                temp_r += dr
                temp_c += dc
            if len(line) > 0 and self.get_square(temp_r, temp_c) == to_move:
                for lr, lc in line:
                    self.board[lr][lc] = to_move
        return self.board

    def count_discs(self):
        b_count = 0
        w_count = 0
        for row in self.board:
            for cell in row:
                if cell == "B":
                    b_count += 1
                elif cell == "W":
                    w_count += 1
        return b_count, w_count

    def evaluate(self):
        # Weights for squares
        weights = [
            [100,  20,  10,   5,   5,  10,  20, 100],
            [ 20,  10,   5,   2,   2,   5,  10,  20],
            [ 10,   5,   2,   1,   1,   2,   5,  10],
            [  5,   2,   1,   0,   0,   1,   2,   5],
            [  5,   2,   1,   0,   0,   1,   2,   5],
            [ 10,   5,   2,   1,   1,   2,   5,  10],
            [ 20,  10,   5,   2,   2,   5,  10,  20],
            [100,  20,  10,   5,   5,  10,  20, 100]
        ]
        b_count, w_count = self.count_discs()
        score = 0
        for r in range(8):
            for c in range(8):
                if self.board[r][c] == "B":
                    score += weights[r][c]
                elif self.board[r][c] == "W":
                    score -= weights[r][c]
        return score

    def get_mobility(self, to_move):
        opponent = "W" if to_move == "B" else "B"
        moves = []
        for r in range(8):
            for c in range(8):
                if self.board[r][c] == ".":
                    if self.is_legal(r, c, to_move):
                        moves.append((r, c))
        return len(moves)


def minimax(board_obj, depth, alpha, beta, to_move, alpha_beta=True):
    if depth == 0 or board_obj.get_legal_moves(to_move) == []:
        # Basic check if no legal moves for opponent
        opponent = "W" if to_move == "B" else "B"
        if board_obj.get_legal_moves(opponent) == []:
             # Game over, return score
             b_count, w_count = board_obj.count_discs()
             # Adjust score for mobility if game is over
             # but normally we just return evaluation.
             return board_obj.evaluate()
        return board_obj.evaluate()

    moves = board_obj.get_legal_moves(to_move)
    if not moves:
        return board_obj.evaluate()

    if to_move == "B":
        max_eval = -float('inf')
        for move_str in moves:
            new_board = OthelloBoard(board_obj.apply_move(move_str, "B"))
            eval = minimax(new_board, depth - 1, alpha, beta, "W", alpha_beta)
            max_eval = max(max_eval, eval)
            alpha = max(alpha, eval)
            if beta <= alpha:
                break
        return max_eval
    else:
        min_eval = float('inf')
        for move_str in moves:
            new_board = OthelloBoard(board_obj.apply_move(move_str, "W"))
            eval = minimax(new_board, depth - 1, alpha, beta, "B", alpha_beta)
            min_eval = min(min_eval, eval)
            beta = min(beta, eval)
            if beta <= alpha:
                break
        return min_eval

def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3".

    board:   list of 8 strings of 8 characters ('B', 'W' or '.');
             board[0] is rank 1, and board[r][c] is square "abcdefgh"[c] + str(r + 1).
    to_move: "B" or "W", the colour you are playing in this request.
    request: the full JSON request (history, move_number, time_per_move_ms, ...).
             "legal_moves" MAY be present but is NOT guaranteed; do not rely on it.

    You are only called when you have at least one legal move.
    """
    if "legal_moves" in request and request["legal_moves"]:
        return request["legal_moves"][0]

    othello = OthelloBoard(board)
    legal_moves = othello.get_legal_moves(to_move)
    if not legal_moves:
        return "pass"

    # Iterative deepening
    best_move = None
    best_val = -float('inf') if to_move == "B" else float('inf')
    
    start_time = time.time()
    time_limit = request.get("time_per_move_ms", 5000) / 1000.0 - 0.5
    
    for depth in range(1, 6): # try depths 1 to 5
        if time.time() - start_time > time_limit:
            break
        
        current_best_move = None
        if to_move == "B":
            current_best_val = -float('inf')
            for move_str in legal_moves:
                new_board = OthelloBoard(othello.apply_move(move_str, "B"))
                val = minimax(new_board, depth - 1, -float('inf'), float('inf'), "W")
                if val > current_best_val:
                    current_best_val = val
                    current_best_move = move_str
            best_move = current_best_move
            best_val = current_best_val
        else:
            current_best_val = float('inf')
            for move_str in legal_moves:
                new_board = OthelloBoard(othello.apply_move(move_str, "W"))
                val = minimax(new_board, depth - 1, -float('inf'), float('inf'), "B")
                if val < current_best_val:
                    current_best_val = val
                    current_best_move = move_str
            best_move = current_best_move
            best_val = current_best_val

    return best_move or legal_moves[0]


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
