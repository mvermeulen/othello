"""Othello player: starter template.

Implements the HTTP side of Player Protocol v1 (see PLAYER_SPEC.md) using
only the Python standard library. You job is to implement ``choose_move``.

Run locally:   PORT=8080 python player.py
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "othello-alpha-beta"
PLAYER_VERSION = "2.0"
AUTHOR_MODEL = "laguna-xs-2.1:latest-ctx96k"

# Positional evaluation weights (from Othello experts)
POSITION_WEIGHTS = [
    [100, -20,  10,   5,   5,  10, -20, 100],
    [-20, -40,  -2,  -2,  -2,  -2, -40, -20],
    [ 10,  -2,   7,   4,   4,   7,  -2,  10],
    [  5,  -2,   4,   0,   0,   4,  -2,   5],
    [  5,  -2,   4,   0,   0,   4,  -2,   5],
    [ 10,  -2,   7,   4,   4,   7,  -2,  10],
    [-20, -40,  -2,  -2,  -2,  -2, -40, -20],
    [100, -20,  10,   5,   5,  10, -20, 100]
]

# Corner squares
CORNERS = [(0, 0), (0, 7), (7, 0), (7, 7)]


def format_move(col, row):
    """Convert (col, row) tuple to move string like 'a1'."""
    return chr(ord('a') + col) + str(row + 1)


def get_legal_moves(board, color):
    """Get all legal moves for the given color."""
    opponent = 'W' if color == 'B' else 'B'
    moves = []
    
    for row in range(8):
        for col in range(8):
            if board[row][col] != '.':
                continue
            # Check all 8 directions
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    if dr == 0 and dc == 0:
                        continue
                    # Look in this direction for opponent discs
                    r, c = row + dr, col + dc
                    found_opponent = False
                    while 0 <= r < 8 and 0 <= c < 8:
                        if board[r][c] == opponent:
                            found_opponent = True
                            r += dr
                            c += dc
                        elif board[r][c] == color:
                            if found_opponent:
                                moves.append((col, row))
                            break
                        else:
                            break
    
    return moves


def make_move(board, col, row, color):
    """Make a move and return the new board state."""
    opponent = 'W' if color == 'B' else 'B'
    new_board = [list(board[r]) for r in range(8)]
    new_board[row][col] = color
    
    # Flip discs in all directions
    for dr in [-1, 0, 1]:
        for dc in [-1, 0, 1]:
            if dr == 0 and dc == 0:
                continue
            r, c = row + dr, col + dc
            to_flip = []
            while 0 <= r < 8 and 0 <= c < 8:
                if board[r][c] == opponent:
                    to_flip.append((r, c))
                    r += dr
                    c += dc
                elif board[r][c] == color:
                    break
                else:
                    break
            for fr, fc in to_flip:
                new_board[fr][fc] = color
    
    return tuple(''.join(row) for row in new_board)


def count_discs(board, color):
    """Count the number of discs of the given color."""
    return sum(row.count(color) for row in board)


def score_move(board, col, row, color):
    """Score a potential move for ordering purposes."""
    # Prefer corner moves
    if (row, col) in CORNERS:
        return -1000 + POSITION_WEIGHTS[row][col]
    # Prefer edge moves adjacent to corners (but not too close to edges)
    adjacent_to_corner = any(abs(row - c[0]) <= 1 and abs(col - c[1]) <= 1 for c in CORNERS)
    if adjacent_to_corner:
        return -500 + POSITION_WEIGHTS[row][col]
    # Center moves are good
    return POSITION_WEIGHTS[row][col]


def evaluate(board, color):
    """Evaluate the board position for the given color."""
    my_discs = count_discs(board, color)
    opp_color = 'W' if color == 'B' else 'B'
    opp_discs = count_discs(board, opp_color)
    
    # Positional evaluation
    position_score = 0
    for row in range(8):
        for col in range(8):
            if board[row][col] == color:
                position_score += POSITION_WEIGHTS[row][col]
            elif board[row][col] == opp_color:
                position_score -= POSITION_WEIGHTS[row][col]
    
    # Mobility
    my_moves = len(get_legal_moves(board, color))
    opp_moves = len(get_legal_moves(board, opp_color))
    
    # Combine scores
    disc_diff = my_discs - opp_discs
    mobility_diff = my_moves - opp_moves
    
    return position_score + disc_diff * 10 + mobility_diff * 5


def minimax(board, color, depth, alpha, beta, maximizing, start_time, time_limit, moves_cache, tt):
    """Minimax with alpha-beta pruning and transposition table."""
    # Time check - be aggressive
    elapsed = time.time() - start_time
    if elapsed >= time_limit - 0.005:
        return evaluate(board, color) if maximizing else -evaluate(board, color)
    
    # Check transposition table
    board_str = str(board)
    if board_str in tt:
        entry = tt[board_str]
        if entry['depth'] >= depth:
            return entry['score']
    
    if depth == 0:
        result = evaluate(board, color)
        tt[board_str] = {'score': result, 'depth': depth}
        return result
    
    legal = moves_cache.get(board_str)
    if legal is None:
        legal = get_legal_moves(board, color)
        moves_cache[board_str] = legal
    
    if not legal:
        # No moves - pass
        result = -evaluate(board, color)
        tt[board_str] = {'score': result, 'depth': depth}
        return result
    
    if maximizing:
        max_eval = float('-inf')
        # Sort moves for better pruning - good moves first
        if len(legal) > 1:
            legal = sorted(legal, key=lambda m: score_move(board, m[0], m[1], color))
        
        for col, row in legal:
            elapsed = time.time() - start_time
            if elapsed >= time_limit - 0.005:
                break
            new_board = make_move(board, col, row, color)
            opp_color = 'W' if color == 'B' else 'B'
            eval_score = minimax(new_board, opp_color, depth - 1, alpha, beta, False, start_time, time_limit, moves_cache, tt)
            max_eval = max(max_eval, eval_score)
            alpha = max(alpha, eval_score)
            if beta <= alpha:
                break
        
        tt[board_str] = {'score': max_eval, 'depth': depth}
        return max_eval
    else:
        min_eval = float('inf')
        # Sort moves for better pruning - good moves first (minimax is negated)
        if len(legal) > 1:
            legal = sorted(legal, key=lambda m: score_move(board, m[0], m[1], color))
        
        for col, row in legal:
            elapsed = time.time() - start_time
            if elapsed >= time_limit - 0.005:
                break
            new_board = make_move(board, col, row, color)
            opp_color = 'W' if color == 'B' else 'B'
            eval_score = minimax(new_board, opp_color, depth - 1, alpha, beta, True, start_time, time_limit, moves_cache, tt)
            min_eval = min(min_eval, eval_score)
            beta = min(beta, eval_score)
            if beta <= alpha:
                break
        
        tt[board_str] = {'score': min_eval, 'depth': depth}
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
    # Use local transposition table for thread safety
    tt = {}
    moves_cache = {}
    
    start_time = time.time()
    time_limit = request.get("time_per_move_ms", 4000) / 1000.0 - 0.05
    
    # Convert board to tuple for hashing
    board_tuple = tuple(board)
    
    # Get legal moves
    legal_moves = get_legal_moves(board, to_move)
    
    if len(legal_moves) == 1:
        return format_move(legal_moves[0][0], legal_moves[0][1])
    
    # Iterative deepening with move caching
    best_move = None
    best_score = float('-inf')
    
    # Start with small depths and go up
    for depth in range(2, 10):  # Reduced max depth for speed
        elapsed = time.time() - start_time
        if elapsed >= time_limit - 0.02:
            break
        
        current_best = None
        current_score = float('-inf')
        
        for col, row in legal_moves:
            elapsed = time.time() - start_time
            if elapsed >= time_limit - 0.01:
                break
            
            new_board = make_move(board, col, row, to_move)
            opp_color = 'W' if to_move == 'B' else 'B'
            score = minimax(new_board, opp_color, depth - 1, float('-inf'), float('inf'), False, start_time, time_limit, moves_cache, tt)
            
            if current_best is None or score > current_score:
                current_best = (col, row)
                current_score = score
        
        if current_best is not None and current_score > best_score:
            best_move = current_best
            best_score = current_score
    
    # If no move found, pick arbitrarily
    if best_move is None:
        best_move = legal_moves[0]
    
    return format_move(best_move[0], best_move[1])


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