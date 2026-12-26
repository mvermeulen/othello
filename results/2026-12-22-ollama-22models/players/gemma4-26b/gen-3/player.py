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

PLAYER_NAME = "gemma-othello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "gemma4:26b-ctx256k"


def get_board_coords(move_str):
    col = ord(move_str[0]) - ord('a')
    row = int(move_str[1:]) - 1
    return row, col

def move_to_str(row, col):
    return f"{chr(ord('a') + col)}{row + 1}"

def get_legal_moves(board, to_move):
    opponent = 'W' if to_move == 'B' else 'B'
    legal_moves = []
    
    directions = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]
    
    for r in range(8):
        for c in range(8):
            if board[r][c] != '.':
                continue
            
            # Check if this is a legal move
            can_move = False
            for dr, dc in directions:
                nr, nc = r + dr, c + dc
                found_opponent = False
                
                while 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == opponent:
                    nr += dr
                    nc += dc
                    found_opponent = True
                
                if found_opponent and 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == to_move:
                    can_move = True
                    break
            
            if can_move:
                legal_moves.append((r, c))
    
    return legal_moves

def make_move(board, row, col, to_move):
    new_board = [list(r) for r in board]
    opponent = 'W' if to_move == 'B' else 'B'
    new_board[row][col] = to_move
    
    directions = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]
    
    for dr, dc in directions:
        nr, nc = row + dr, col + dc
        path = []
        while 0 <= nr < 8 and 0 <= nc < 8 and new_board[nr][nc] == opponent:
            path.append((nr, nc))
            nr += dr
            nc += dc
        
        if path and 0 <= nr < 8 and 0 <= nc < 8 and new_board[nr][nc] == to_move:
            for pr, pc in path:
                new_board[pr][pc] = to_move
                
    return ["".join(r) for r in new_board]

def evaluate(board, original_to_move):
    opponent = 'W' if original_to_move == 'B' else 'B'
    
    corners = [(0, 0), (0, 7), (7, 0), (7, 7)]
    c_squares = [(1, 1), (1, 6), (6, 1), (6, 6)]
    
    score = 0
    
    for r in range(8):
        for c in range(8):
            if board[r][c] == original_to_move:
                score += 1
            elif board[r][c] == opponent:
                score -= 1
                
    for r, c in corners:
        if board[r][c] == original_to_move:
            score += 15
        elif board[r][c] == opponent:
            score -= 15
            
    for r, c in c_squares:
        if board[r][c] == original_to_move:
            score -= 10
        elif board[r][c] == opponent:
            score += 10

    to_move_moves = len(get_legal_moves(board, original_to_move))
    opponent_moves = len(get_legal_moves(board, opponent))
    score += (to_move_moves - opponent_moves) * 5

    return score

def minimax(board, depth, alpha, beta, current_player, original_to_move, maximizing_player, start_time, time_limit):
    if time.time() - start_time > time_limit * 0.8:
        return 0 # Signal timeout
    
    if depth == 0:
        return evaluate(board, original_to_move)
    
    opponent = 'W' if current_player == 'B' else 'B'
    moves = get_legal_moves(board, current_player)
    
    if not moves:
        opponent_moves = get_legal_moves(board, opponent)
        if not opponent_moves:
            return evaluate(board, original_to_move)
        else:
            return minimax(board, depth - 1, alpha, beta, opponent, original_to_move, not maximizing_player, start_time, time_limit)

    if maximizing_player:
        max_eval = -float('inf')
        # Sort moves to improve pruning
        moves.sort(key=lambda m: (m[0] in [0, 7] and m[1] in [0, 7]), reverse=True)
        for r, c in moves:
            new_board = make_move(board, r, c, current_player)
            eval = minimax(new_board, depth - 1, alpha, beta, opponent, original_to_move, False, start_time, time_limit)
            if eval == 0 and time.time() - start_time > time_limit * 0.8:
                return 0
            max_eval = max(max_eval, eval)
            alpha = max(alpha, eval)
            if beta <= alpha:
                break
        return max_eval
    else:
        min_eval = float('inf')
        moves.sort(key=lambda m: (m[0] in [0, 7] and m[1] in [0, 7]), reverse=True)
        for r, c in moves:
            new_board = make_move(board, r, c, current_player)
            eval = minimax(new_board, depth - 1, alpha, beta, opponent, original_to_move, True, start_time, time_limit)
            if eval == 0 and time.time() - start_time > time_limit * 0.8:
                return 0
            min_eval = min(min_eval, eval)
            beta = min(beta, eval)
            if beta <= alpha:
                break
        return min_eval

def choose_move(board, to_move, request):
    time_limit = request.get("time_per_move_ms", 5000) / 1000.0
    start_time = time.time()
    
    moves = get_legal_moves(board, to_move)
    if not moves:
        return "pass"
    
    opponent = 'W' if to_move == 'B' else 'B'
    best_move = moves[0]
    
    for d in range(1, 10):
        current_best_move = None
        current_max_eval = -float('inf')
        
        if time.time() - start_time > time_limit * 0.8:
            break
            
        found_timeout = False
        for r, c in moves:
            new_board = make_move(board, r, c, to_move)
            eval = minimax(new_board, d - 1, -float('inf'), float('inf'), opponent, to_move, False, start_time, time_limit)
            
            if eval == 0 and time.time() - start_time > time_limit * 0.8:
                found_timeout = True
                break
                
            if eval > current_max_eval:
                current_max_eval = eval
                current_best_move = (r, c)
        
        if found_timeout:
            break
            
        if current_best_move:
            best_move = current_best_move
        else:
            break

    r, c = best_move
    return move_to_str(r, c)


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
