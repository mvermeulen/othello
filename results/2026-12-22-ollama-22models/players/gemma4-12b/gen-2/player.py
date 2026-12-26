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
 
PLAYER_NAME = "Gemma4-Othello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "gemma4:12b-ctx256k"  # the model that wrote this player
 
def get_legal_moves(board, to_move):
    opponent = "W" if to_move == "B" else "B"
    legal_moves = []
    rows = len(board)
    for r in range(rows):
        cols = len(board[r])
        for c in range(cols):
            if board[r][c] == '.':
                # Check all 8 directions
                for dr, dc in [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]:
                    nr, nc = r + dr, c + dc
                    has_opponent = False
                    # Follow the line of opponent pieces
                    while 0 <= nr < rows and 0 <= nc < cols and board[nr][nc] == opponent:
                        nr += dr
                        nc += dc
                        has_opponent = True
                    # Check if the line ends with one of our pieces
                    if has_opponent and 0 <= nr < rows and 0 <= nc < cols and board[nr][nc] == to_move:
                        legal_moves.append(f"{chr(ord('a') + c)}{r + 1}")
                        break
    return legal_moves

def apply_move(board, move, to_move):
    r_str = move[1:]
    c_char = move[0]
    r = int(r_str) - 1
    c = ord(c_char) - ord('a')
    opponent = "W" if to_move == "B" else "B"
    
    new_board = [list(row) for row in board]
    new_board[r][c] = to_move
    
    directions = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]
    
    for dr, dc in directions:
        nr, nc = r + dr, c + dc
        line = []
        while 0 <= nr < len(new_board) and 0 <= nc < len(new_board[nr]) and new_board[nr][nc] == opponent:
            line.append((nr, nc))
            nr += dr
            nc += dc
        
        if line and 0 <= nr < len(new_board) and 0 <= nc < len(new_board[nr]) and new_board[nr][nc] == to_move:
            for lr, lc in line:
                new_board[lr][lc] = to_move
                
    return ["".join(row) for row in new_board]

def evaluate(board):
    score = 0
    corners = [(0, 0), (0, 7), (7, 0), (7, 7)]
    edges = []
    for r in range(1, 7):
        edges.append((r, 0))
        edges.append((r, 7))
    for c in range(1, 7):
        edges.append((0, c))
        edges.append((7, c))
    
    for r in range(len(board)):
        for c in range(len(board[r])):
            piece = board[r][c]
            if piece == 'B':
                if (r, c) in corners:
                    score += 10
                elif (r, c) in edges:
                    score += 3
                else:
                    score += 1
            elif piece == 'W':
                if (r, c) in corners:
                    score -= 10
                elif (r, c) in edges:
                    score -= 3
                else:
                    score -= 1
    return score

def minimax(board, depth, alpha, beta, to_move, max_depth):
    if depth == 0 or max_depth == 0:
        return evaluate(board), None
    
    legal_moves = get_legal_moves(board, to_move)
    if not legal_moves:
        return evaluate(board), None
    
    best_move = None
    if to_move == "B":
        max_eval = -float('inf')
        for move in legal_moves:
            new_board = apply_move(board, move, to_move)
            eval_score, _ = minimax(new_board, depth - 1, alpha, beta, "W", max_depth)
            if eval_score > max_eval:
                max_eval = eval_score
                best_move = move
            alpha = max(alpha, eval_score)
            if beta <= alpha:
                break
        return max_eval, best_move
    else:
        min_eval = float('inf')
        for move in legal_moves:
            new_board = apply_move(board, move, to_move)
            eval_score, _ = minimax(new_board, depth - 1, alpha, beta, "B", max_depth)
            if eval_score < min_eval:
                min_eval = eval_score
                best_move = move
            beta = min(beta, eval_score)
            if beta <= alpha:
                break
        return min_eval, best_move

def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3".
    
    board:   list of 8 strings of 8 characters ('B', 'W' or '.');
              board[0] is rank 1, and board[r][c] is square "abcdefgh"[c] + str(r + 1).
    to_move: "B" or "W", the colour you are playing in this request.
    request: the full JSON request (history, move_number, time_per_move_ms, ...).
              "legal_moves" MAY be present but is NOT guaranteed; do not rely on it.
    
    You are only called when you have at least one legal move.
    """
    legal_moves = get_legal_moves(board, to_move)
    if not legal_moves:
        return "d3"
    return legal_moves[0]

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
