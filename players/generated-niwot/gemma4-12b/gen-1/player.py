"""Othello player: starter template.

Implements the HTTP side of Player Protocol v1 (see PLAYER_SPEC.md) using
only the Python standard library. Your job is to implement ``choose_move``.

Run locally:   PORT=8080 python player.py
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "gemma4-othello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "gemma4:12b-ctx256k"

def get_legal_moves(grid, player):
    opponent = "W" if player == "B" else "B"
    moves = []
    for r in range(8):
        for c in range(8):
            if grid[r][c] == ".":
                directions = [
                    (-1, -1), (-1, 0), (-1, 1),
                    (0, -1),           (0, 1),
                    (1, -1),  (1, 0),  (1, 1)
                ]
                for dr, dc in directions:
                    r_next, c_next = r + dr, c + dc
                    if 0 <= r_next < 8 and 0 <= c_next < 8 and grid[r_next][c_next] == opponent:
                        curr_r, curr_c = r_next, c_next
                        valid_line = True
                        line = []
                        while 0 <= curr_r < 8 and 0 <= curr_c < 8:
                            if grid[curr_r][curr_c] == player:
                                break
                            elif grid[curr_r][curr_c] == opponent:
                                line.append((curr_r, curr_c))
                                curr_r += dr
                                curr_c += dc
                                continue
                            else:
                                valid_line = False
                                break
                        
                        if valid_line and line and 0 <= curr_r < 8 and 0 <= curr_c < 8 and grid[curr_r][curr_c] == player:
                            moves.append((r, c))
                            break
    return moves

def make_move_inplace(grid, move_coords, to_move):
    r, c = move_coords
    opponent = "W" if to_move == "B" else "B"
    grid[r][c] = to_move
    
    directions = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]
    
    flipped = []
    for dr, dc in directions:
        curr_r, curr_c = r + dr, c + dc
        line = []
        while 0 <= curr_r < 8 and 0 <= curr_c < 8 and grid[curr_r][curr_c] == opponent:
            line.append((curr_r, curr_c))
            curr_r += dr
            curr_c += dc
        
        if 0 <= curr_r < 8 and 0 <= curr_c < 8 and grid[curr_r][curr_c] == to_move and line:
            for lr, lc in line:
                grid[lr][lc] = to_move
                flipped.append((lr, lc))
    
    return flipped

def undo_move(grid, move_coords, to_move, flipped):
    r, c = move_coords
    grid[r][c] = "."
    opponent = "W" if to_move == "B" else "B"
    for lr, lc in flipped:
        grid[lr][lc] = opponent

def evaluate_board(grid, to_move):
    opponent = "W" if to_move == "B" else "B"
    score = 0
    # Weights for squares
    # Corners are very valuable
    # (r, c)
    weights = {
        (0, 0): 100, (0, 7): 100, (7, 0): 100, (7, 7): 100,
        (1, 1): -20, (1, 6): -20, (6, 1): -20, (6, 6): -20,
        (0, 1): 10, (0, 6): 10, (1, 0): 10, (6, 0): 10,
        (7, 1): 10, (7, 6): 10, (6, 7): 10, (1, 7): 10,
    }
    
    for r in range(8):
        for c in range(8):
            if grid[r][c] == to_move:
                score += weights.get((r, c), 1)
            elif grid[r][c] == opponent:
                score -= weights.get((r, c), 1)
                
    # Mobility component
    my_moves = len(get_legal_moves(grid, to_move))
    opp_moves = len(get_legal_moves(grid, opponent))
    score += (my_moves - opp_moves) * 5
    
    return score

def get_moves_with_captures(current_grid, player):
    opponent = "W" if player == "B" else "B"
    moves = []
    for r in range(8):
        for c in range(8):
            if current_grid[r][c] == ".":
                directions = [
                    (-1, -1), (-1, 0), (-1, 1),
                    (0, -1),           (0, 1),
                    (1, -1),  (1, 0),  (1, 1)
                ]
                for dr, dc in directions:
                    r_next, c_next = r + dr, c + dc
                    if 0 <= r_next < 8 and 0 <= c_next < 8 and current_grid[r_next][c_next] == opponent:
                        curr_r, curr_c = r_next, c_next
                        valid_line = True
                        line = []
                        while 0 <= curr_r < 8 and 0 <= curr_c < 8:
                            if current_grid[curr_r][curr_c] == player:
                                break
                            elif current_grid[curr_r][curr_c] == opponent:
                                line.append((curr_r, curr_c))
                                curr_r += dr
                                curr_c += dc
                                continue
                            else:
                                valid_line = False
                                break
                        
                        if valid_line and line and 0 <= curr_r < 8 and 0 <= curr_c < 8 and current_grid[curr_r][curr_c] == player:
                            moves.append(((r, c), len(line)))
                            break
    # Sort moves by number of captures descending
    moves.sort(key=lambda x: x[1], reverse=True)
    return moves

def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3".

    board:   list of 8 strings of 8 characters ('B', 'W' or '.');
              board[0] is rank 1, and board[r][c] is square "abcdefgh"[c] + str(r + 1).
    to_move: "B" or "W", the colour you are playing in this request.
    request: the full JSON request (history, move_number, time_per_move_ms, ...).
             "legal_moves" MAY be present but is NOT guaranteed; do not rely on it.

    You are only called when you have at least one legal move.
    """
    grid = [list(row) for row in board]
    
    # Minimax with alpha-beta pruning
    best_move = None
    best_score = -float('inf')
    
    # Depth of search
    depth = 5
    
    # Simple alpha-beta
    def minimax(current_grid, player, depth, alpha, beta):
        moves = get_moves_with_captures(current_grid, player)
        if depth == 0 or not moves:
            return evaluate_board(current_grid, player), None
        
        best_m = None
        if player == to_move:
            max_eval = -float('inf')
            for move_coords, _ in moves:
                flipped = make_move_inplace(current_grid, move_coords, player)
                eval_score, _ = minimax(current_grid, "W" if player == "B" else "B", depth - 1, alpha, beta)
                undo_move(current_grid, move_coords, player, flipped)
                if eval_score > max_eval:
                    max_eval = eval_score
                    best_m = move_coords
                alpha = max(alpha, eval_score)
                if beta <= alpha:
                    break
            return max_eval, best_m
        else:
            min_eval = float('inf')
            for move_coords, _ in moves:
                flipped = make_move_inplace(current_grid, move_coords, player)
                eval_score, _ = minimax(current_grid, "B" if player == "W" else "W", depth - 1, alpha, beta)
                undo_move(current_grid, move_coords, player, flipped)
                if eval_score < min_eval:
                    min_eval = eval_score
                    best_m = move_coords
                beta = min(beta, eval_score)
                if beta <= alpha:
                    break
            return min_eval, best_m

    score, move_coords = minimax(grid, to_move, depth, -float('inf'), float('inf'))
    
    if move_coords is None:
        # Fallback if no move is found (shouldn't happen as per spec)
        legal_moves = get_legal_moves(grid, to_move)
        move_coords = legal_moves[0]
        
    r, c = move_coords
    move_name = "abcdefgh"[c] + str(r + 1)
    return move_name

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
