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

PLAYER_NAME = "Devstral-Othello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "devstral-small-2:24b-ctx128k"


def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3".

    board:   list of 8 strings of 8 characters ('B', 'W' or '.');
             board[0] is rank 1, and board[r][c] is square "abcdefgh"[c] + str(r + 1).
    to_move: "B" or "W", the colour you are playing in this request.
    request: the full JSON request (history, move_number, time_per_move_ms, ...).
              "legal_moves" MAY be present but is NOT guaranteed; do not rely on it.

    You are only called when you have at least one legal move.
    """
    # Find all legal moves
    legal_moves = get_legal_moves(board, to_move)
    
    if not legal_moves:
        return "pass"
    
    # Time management
    time_limit_ms = request.get("time_per_move_ms", 5000)
    start_time = time.time()
    
    best_move = None
    best_score = -float('inf')
    
    # Alpha-beta search with iterative deepening
    max_depth = 8
    for depth in range(1, max_depth + 1):
        current_time = time.time()
        elapsed = (current_time - start_time) * 1000
        
        if elapsed > time_limit_ms * 0.8:  # Leave 20% time for final move
            break
        
        alpha = -float('inf')
        beta = float('inf')
        
        for move in legal_moves:
            new_board = apply_move(board, to_move, move)
            score = alpha_beta(new_board, depth - 1, -beta, -alpha, to_move == 'B')
            
            if score > best_score:
                best_score = score
                best_move = move
            
            alpha = max(alpha, score)
            
            # Time check
            current_time = time.time()
            elapsed = (current_time - start_time) * 1000
            if elapsed > time_limit_ms * 0.9:  # Leave 10% time buffer
                break
    
    # If no move found (shouldn't happen), pick first legal move
    if best_move is None and legal_moves:
        best_move = legal_moves[0]
    
    return best_move


def get_legal_moves(board, color):
    """Get all legal moves for a given color."""
    opponent = 'W' if color == 'B' else 'B'
    legal_moves = []
    
    for r in range(8):
        for c in range(8):
            if board[r][c] == '.':
                # Check if this square is a legal move
                for dr, dc in [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]:
                    if is_legal_move(board, r, c, color, opponent, dr, dc):
                        legal_moves.append(f"{chr(ord('a') + c)}{r + 1}")
                        break
    
    return legal_moves


def is_legal_move(board, r, c, color, opponent, dr, dc):
    """Check if a move at (r, c) is legal in direction (dr, dc)."""
    nr, nc = r + dr, c + dc
    
    if nr < 0 or nr >= 8 or nc < 0 or nc >= 8:
        return False
    
    if board[nr][nc] != opponent:
        return False
    
    # Follow the line
    nr, nc = nr + dr, nc + dc
    while 0 <= nr < 8 and 0 <= nc < 8:
        if board[nr][nc] == '.':
            return False
        if board[nr][nc] == color:
            return True
        nr, nc = nr + dr, nc + dc
    
    return False


def apply_move(board, color, move):
    """Apply a move to the board and return the new board."""
    r = int(move[1]) - 1
    c = ord(move[0]) - ord('a')
    
    # Create a copy of the board
    new_board = [list(row) for row in board]
    
    # Place the disc
    new_board[r][c] = color
    
    # Flip opponent discs
    opponent = 'W' if color == 'B' else 'B'
    for dr, dc in [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]:
        flipped = flip_discs(new_board, r, c, color, opponent, dr, dc)
        if flipped:
            # Update the board with flipped discs
            for (fr, fc) in flipped:
                new_board[fr][fc] = color
    
    return [''.join(row) for row in new_board]


def flip_discs(board, r, c, color, opponent, dr, dc):
    """Flip discs in a given direction and return list of flipped positions."""
    flipped = []
    nr, nc = r + dr, c + dc
    
    # Find opponent discs
    while 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == opponent:
        flipped.append((nr, nc))
        nr, nc = nr + dr, nc + dc
    
    # Check if we reached our own disc
    if 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == color and flipped:
        return flipped
    
    return []


def alpha_beta(board, depth, alpha, beta, is_maximizing):
    """Alpha-beta pruning algorithm."""
    if depth == 0:
        return evaluate_board(board, is_maximizing)
    
    color = 'B' if is_maximizing else 'W'
    legal_moves = get_legal_moves(board, color)
    
    if not legal_moves:
        # No legal moves, pass
        opponent = 'W' if color == 'B' else 'B'
        opponent_moves = get_legal_moves(board, opponent)
        if not opponent_moves:
            # Game over, evaluate final position
            return evaluate_board(board, is_maximizing)
        
        # Recurse with opponent's turn
        score = alpha_beta(board, depth - 1, alpha, beta, not is_maximizing)
        return -score if is_maximizing else score
    
    if is_maximizing:
        max_eval = -float('inf')
        for move in legal_moves:
            new_board = apply_move(board, color, move)
            eval_score = alpha_beta(new_board, depth - 1, alpha, beta, False)
            max_eval = max(max_eval, eval_score)
            alpha = max(alpha, eval_score)
            if beta <= alpha:
                break
        return max_eval
    else:
        min_eval = float('inf')
        for move in legal_moves:
            new_board = apply_move(board, color, move)
            eval_score = alpha_beta(new_board, depth - 1, alpha, beta, True)
            min_eval = min(min_eval, eval_score)
            beta = min(beta, eval_score)
            if beta <= alpha:
                break
        return min_eval


def evaluate_board(board, is_maximizing):
    """Evaluate board position with weighted criteria."""
    color = 'B' if is_maximizing else 'W'
    opponent = 'W' if color == 'B' else 'B'
    
    # Count discs
    color_count = sum(row.count(color) for row in board)
    opponent_count = sum(row.count(opponent) for row in board)
    disc_diff = color_count - opponent_count
    
    # Corner evaluation (very valuable)
    corners = [(0, 0), (0, 7), (7, 0), (7, 7)]
    corner_score = 0
    for r, c in corners:
        if board[r][c] == color:
            corner_score += 100
        elif board[r][c] == opponent:
            corner_score -= 100
    
    # Mobility (number of legal moves)
    mobility = len(get_legal_moves(board, color)) - len(get_legal_moves(board, opponent))
    
    # Stability (discs that won't be flipped)
    stability = evaluate_stability(board, color, opponent)
    
    # Edge control (discs on edges but not corners)
    edge_score = 0
    for r in range(8):
        for c in range(8):
            if (r == 0 or r == 7 or c == 0 or c == 7) and (r, c) not in corners:
                if board[r][c] == color:
                    edge_score += 5
                elif board[r][c] == opponent:
                    edge_score -= 5
    
    # Parity (disc advantage)
    parity = disc_diff * 10
    
    # Total evaluation
    score = (corner_score * 1.5 + 
             mobility * 20 + 
             stability * 5 + 
             edge_score * 1.2 + 
             parity)
    
    return score


def evaluate_stability(board, color, opponent):
    """Evaluate stability of discs (how likely they are to stay)."""
    stability = 0
    
    for r in range(8):
        for c in range(8):
            if board[r][c] == color:
                stable = True
                # Check if disc can be flipped by opponent
                for dr, dc in [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == opponent:
                        # Check if there's a path to flip this disc
                        nnr, nnc = nr + dr, nc + dc
                        while 0 <= nnr < 8 and 0 <= nnc < 8:
                            if board[nnr][nnc] == '.':
                                break
                            if board[nnr][nnc] == color:
                                stable = False
                                break
                            nnr, nnc = nnr + dr, nnc + dc
                        if not stable:
                            break
                if stable:
                    stability += 1
            elif board[r][c] == opponent:
                stable = True
                for dr, dc in [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == color:
                        nnr, nnc = nr + dr, nc + dc
                        while 0 <= nnr < 8 and 0 <= nnc < 8:
                            if board[nnr][nnc] == '.':
                                break
                            if board[nnr][nnc] == opponent:
                                stable = False
                                break
                            nnr, nnc = nnr + dr, nnc + dc
                        if not stable:
                            break
                if stable:
                    stability -= 1
    
    return stability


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
