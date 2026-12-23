"""Othello player: starter template.

Implements the HTTP side of Player Protocol v1 (see PLAYER_SPEC.md) using
only the Python standard library. Your job is to implement ``choose_move``.

Run locally:   PORT=8080 python player.py
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "GemmaOthello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "gemma4:12b-ctx256k"


def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3".

    board:   list of 8 strings of 8 characters ('B', 'W' or '.');
              board[0] is rank 1, and board[r][c] is square "abcdefgh"[c] + str(r + 1).
    to_move: "B" or "W", the colour you are playing in this request.
    request: the full JSON request (history, move_number, time_per_move_ms, ...).
             "legal_moves" MAY be present but is NOT guaranteed; do not rely on it.

    You are only called when you have at least one legal move.
    """
    board_2d = [list(row) for row in board]

    # Time limit check: we have 5 seconds. Let's try a depth of 5.
    # Given the branching factor of Othello (approx 10-15), depth 5 is ~15^5 = 759375 states.
    # With alpha-beta, it should be much faster.
    depth = 5
    score, move = minimax(board_2d, depth, -float('inf'), float('inf'), to_move, depth)

    if move:
        return "abcdefgh"[move[1]] + str(move[0] + 1)
    else:
        # Fallback to first legal move if minimax fails to find a move (shouldn't happen)
        legal_moves = get_all_legal_moves(board_2d, to_move)
        if not legal_moves:
            return "pass" # Should not happen based on spec
        r, c = legal_moves[0]
        return "abcdefgh"[c] + str(r + 1)


def is_legal(board_2d, r, c, to_move):
    opponent = "W" if to_move == "B" else "B"
    directions = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]

    for dr, dc in directions:
        curr_r, curr_c = r + dr, c + dc
        line = []
        while 0 <= curr_r < 8 and 0 <= curr_c < 8 and board_2d[curr_r][curr_c] == opponent:
            line.append((curr_r, curr_c))
            curr_r += dr
            curr_c += dc
        
        if line and 0 <= curr_r < 8 and 0 <= curr_c < 8 and board_2d[curr_r][curr_c] == to_move:
            return True
    return False


def apply_move(board_2d, r, c, to_move):
    """Returns a new board with the move applied."""
    new_board = [row[:] for row in board_2d]
    new_board[r][c] = to_move
    opponent = "W" if to_move == "B" else "B"
    
    directions = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]

    for dr, dc in directions:
        curr_r, curr_c = r + dr, c + dc
        line = []
        while 0 <= curr_r < 8 and 0 <= curr_c < 8 and new_board[curr_r][curr_c] == opponent:
            line.append((curr_r, curr_c))
            curr_r += dr
            curr_c += dc
        
        if line and 0 <= curr_r < 8 and 0 <= curr_c < 8 and new_board[curr_r][curr_c] == to_move:
            for lr, lc in line:
                new_board[lr][lc] = to_move
                
    return new_board


def evaluate(board_2d):
    """Evaluation function."""
    score = 0
    # Corner weights
    corners = [(0, 0), (0, 7), (7, 0), (7, 7)]
    # Squares adjacent to corners are also somewhat valuable
    near_corners = [(1, 1), (1, 6), (6, 1), (6, 6)]
    
    # Count discs
    black_count = 0
    white_count = 0
    for r in range(8):
        for c in range(8):
            if board_2d[r][c] == "B":
                black_count += 1
            elif board_2d[r][c] == "W":
                white_count += 1
                
    # Score = (Black Discs - White Discs)
    score = black_count - white_count
    
    # Add weight for corners
    for r, c in corners:
        if board_2d[r][c] == "B":
            score += 10
        elif board_2d[r][c] == "W":
            score -= 10
            
    # Add weight for near corners
    for r, c in near_corners:
        if board_2d[r][c] == "B":
            score += 3
        elif board_2d[r][c] == "W":
            score -= 3

    # Mobility
    b_moves = get_all_legal_moves(board_2d, "B")
    w_moves = get_all_legal_moves(board_2d, "W")
    score += (len(b_moves) - len(w_moves)) * 0.5
    
    return score


def minimax(board_2d, depth, alpha, beta, to_move, max_depth):
    if depth == 0 or is_terminal(board_2d):
        return evaluate(board_2d), None

    best_move = None
    if to_move == "B":
        max_eval = -float('inf')
        legal_moves = get_all_legal_moves(board_2d, "B")
        for r, c in legal_moves:
            new_board = apply_move(board_2d, r, c, "B")
            eval_score, _ = minimax(new_board, depth - 1, alpha, beta, "W", max_depth)
            if eval_score > max_eval:
                max_eval = eval_score
                best_move = (r, c)
            alpha = max(alpha, eval_score)
            if beta <= alpha:
                break
        return max_eval, best_move
    else:
        min_eval = float('inf')
        legal_moves = get_all_legal_moves(board_2d, "W")
        for r, c in legal_moves:
            new_board = apply_move(board_2d, r, c, "W")
            eval_score, _ = minimax(new_board, depth - 1, alpha, beta, "B", max_depth)
            if eval_score < min_eval:
                min_eval = eval_score
                best_move = (r, c)
            beta = min(beta, eval_score)
            if beta <= alpha:
                break
        return min_eval, best_move

def get_all_legal_moves(board_2d, to_move):
    moves = []
    for r in range(8):
        for c in range(8):
            if board_2d[r][c] == ".":
                if is_legal(board_2d, r, c, to_move):
                    moves.append((r, c))
    return moves

def is_terminal(board_2d):
    # Game is over if no legal moves for either player
    b_moves = get_all_legal_moves(board_2d, "B")
    w_moves = get_all_legal_moves(board_2d, "W")
    return not b_moves and not w_moves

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
