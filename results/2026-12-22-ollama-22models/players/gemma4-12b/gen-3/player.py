"""Othello player: starter template.

Implements the HTTP side of Player Protocol v1 (see PLAYER_SPEC.md) using
only the Python standard library. Your job is to implement ``choose_move``.

Run locally:   PORT=8080 python player.py
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "gemma-othello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "gemma4:12b-ctx256k"


def get_legal_moves(board, to_move):
    """Returns a list of legal moves as [row, col] pairs."""
    legal_moves = []
    rows = 8
    cols = 8
    directions = [
        (0, 1), (0, -1), (1, 0), (-1, 0),
        (1, 1), (1, -1), (-1, 1), (-1, -1)
    ]

    for r in range(rows):
        for c in range(cols):
            if board[r][c] == ".":
                for dr, dc in directions:
                    r_next, c_next = r + dr, c + dc
                    if 0 <= r_next < rows and 0 <= c_next < cols:
                        if board[r_next][c_next] == ("W" if to_move == "B" else "B"):
                            # Found an opponent disc. Continue in this direction.
                            r_curr, c_curr = r_next, c_next
                            while 0 <= r_curr < rows and 0 <= c_curr < cols and board[r_curr][c_curr] == ("W" if to_move == "B" else "B"):
                                r_curr += dr
                                c_curr += dc
                            
                            if 0 <= r_curr < rows and 0 <= c_curr < cols and board[r_curr][c_curr] == to_move:
                                # Found a friendly disc. Move is legal.
                                legal_moves.append((r, c))
                                break
    return legal_moves


def apply_move(board, move, to_move):
    """Returns a new board after applying the move."""
    r, c = move
    new_board = [list(row) for row in board]
    new_board[r][c] = to_move
    
    directions = [
        (0, 1), (0, -1), (1, 0), (-1, 0),
        (1, 1), (1, -1), (-1, 1), (-1, -1)
    ]
    
    opponent = "W" if to_move == "B" else "B"
    
    for dr, dc in directions:
        r_next, c_next = r + dr, c + dc
        if 0 <= r_next < 8 and 0 <= c_next < 8 and new_board[r_next][c_next] == opponent:
            r_curr, c_curr = r_next, c_next
            path = []
            while 0 <= r_curr < 8 and 0 <= c_curr < 8 and new_board[r_curr][c_curr] == opponent:
                path.append((r_curr, c_curr))
                r_curr += dr
                c_curr += dc
            
            if 0 <= r_curr < 8 and 0 <= c_curr < 8 and new_board[r_curr][c_curr] == to_move:
                for pr, pc in path:
                    new_board[pr][pc] = to_move
                    
    return ["".join(row) for row in new_board]


def evaluate(board):
    """Evaluate the current board position."""
    score = 0
    corners = [(0, 0), (0, 7), (7, 0), (7, 7)]
    near_corners = [(1, 1), (1, 6), (6, 1), (6, 6)]
    
    # Disc count and position-based score
    for r in range(8):
        for c in range(8):
            disc = board[r][c]
            if disc == "B":
                score += 1
                if (r, c) in corners:
                    score += 100
                elif (r, c) in near_corners:
                    score += 10
            elif disc == "W":
                score -= 1
                if (r, c) in corners:
                    score -= 100
                elif (r, c) in near_corners:
                    score -= 10
                    
    # Mobility
    b_moves = len(get_legal_moves(board, "B"))
    w_moves = len(get_legal_moves(board, "W"))
    score += (b_moves - w_moves) * 10
    
    return score


def minimax(board, depth, alpha, beta, to_move, current_player):
    """Alpha-beta pruning minimax search."""
    if depth == 0:
        return evaluate(board), None
    
    legal_moves = get_legal_moves(board, to_move)
    if not legal_moves:
        # This should not happen as per the spec, but just in case.
        return evaluate(board), None
    
    best_move = None
    if to_move == current_player:
        max_eval = -float('inf')
        for move in legal_moves:
            new_board = apply_move(board, move, to_move)
            eval_score, _ = minimax(new_board, depth - 1, alpha, beta, "W" if to_move == "B" else "B", current_player)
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
            eval_score, _ = minimax(new_board, depth - 1, alpha, beta, "B" if to_move == "W" else "W", current_player)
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
        return "pass"
    
    # Choose depth based on time. For now, use a fixed depth.
    # A depth of 4 or 5 might be feasible within 5 seconds.
    depth = 5
    
    _, best_move = minimax(board, depth, -float('inf'), float('inf'), to_move, to_move)
    
    if best_move is None:
        # Fallback to first move if minimax fails for some reason.
        best_move = legal_moves[0]
        
    r, c = best_move
    return f"{chr(ord('a') + c)}{r + 1}"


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
