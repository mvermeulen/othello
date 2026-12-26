"""Othello player: starter template.

Implements the HTTP side of Player Protocol v1 (see PLAYER_SPEC.md) using
only the Python standard library. Your job is to implement ``choose_move``.

Run locally:   PORT=8080 python player.py
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import time, math

PLAYER_NAME = "othello-gpt20b"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "gpt-oss:20b-ctx128k"  # the model that wrote this player


def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3".

    board:   list of 8 strings of 8 characters ('B', 'W' or '.');
             board[0] is rank 1, and board[r][c] is square "abcdefgh"[c] + str(r + 1).
    to_move: "B" or "W", the colour you are playing in this request.
    request: the full JSON request (history, move_number, time_per_move_ms, ...).
             "legal_moves" MAY be present but is NOT guaranteed; do not rely on it.

    You are only called when you have at least one legal move.
    """
    # Implement the Othello move selection

    # Time limit for this move, in milliseconds
    time_limit_ms = request.get("time_per_move_ms", 5000)
    start_time = time.time() * 1000
    # Helper functions

    # Directions: 8 adjacent directions
    DIRECTIONS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    # Convert board to mutable list of lists for manipulation
    def board_to_lists(b):
        return [list(row) for row in b]
    def lists_to_board(b_lists):
        return ["".join(row) for row in b_lists]
    # Convert (row,col) to square name
    def coords_to_square(r, c):
        return chr(ord('a') + c) + str(r + 1)
    # Get legal moves for color
    def get_legal_moves(b, color):
        opp = 'W' if color == 'B' else 'B'
        moves = []
        for r in range(8):
            for c in range(8):
                if b[r][c] != '.':
                    continue
                for dr, dc in DIRECTIONS:
                    nr, nc = r + dr, c + dc
                    has_opp = False
                    while 0 <= nr < 8 and 0 <= nc < 8:
                        if b[nr][nc] == opp:
                            has_opp = True
                        elif b[nr][nc] == color:
                            if has_opp:
                                moves.append((r, c))
                            break
                        else:
                            break
                        nr += dr
                        nc += dc
        return moves
    # Apply a move and return new board
    def apply_move(b, move, color):
        r, c = move
        b2 = board_to_lists(b)
        b2[r][c] = color
        opp = 'W' if color == 'B' else 'B'
        for dr, dc in DIRECTIONS:
            flips = []
            nr, nc = r + dr, c + dc
            while 0 <= nr < 8 and 0 <= nc < 8:
                if b2[nr][nc] == opp:
                    flips.append((nr, nc))
                elif b2[nr][nc] == color:
                    for fr, fc in flips:
                        b2[fr][fc] = color
                    break
                else:
                    break
                nr += dr
                nc += dc
        return lists_to_board(b2)
    # Evaluation function
    def evaluate(b, color):
        opp = 'W' if color == 'B' else 'B'
        score = 0
        corners = [(0,0),(0,7),(7,0),(7,7)]
        edge_set = set([(0,i) for i in range(8)] + [(7,i) for i in range(8)] + [(i,0) for i in range(8)] + [(i,7) for i in range(8)])
        edge_set -= set(corners)
        for r,c in corners:
            if b[r][c] == color:
                score += 25
            elif b[r][c] == opp:
                score -= 25
        for r,c in edge_set:
            if b[r][c] == color:
                score += 5
            elif b[r][c] == opp:
                score -= 5
        # Center squares 3-6 (0-indexed 2-5)
        for r in range(2,6):
            for c in range(2,6):
                if b[r][c] == color:
                    score += 1
                elif b[r][c] == opp:
                    score -= 1
        my_disc = sum(row.count(color) for row in b)
        opp_disc = sum(row.count(opp) for row in b)
        score += (my_disc - opp_disc)
        my_moves = len(get_legal_moves(b, color))
        opp_moves = len(get_legal_moves(b, opp))
        score += 0.5 * (my_moves - opp_moves)
        return score
    # Minimax with alpha-beta
    class TimeoutError(Exception):
        pass
    def time_exceeded():
        return (time.time() * 1000 - start_time) > time_limit_ms
    def minimax(b, depth, alpha, beta, maximizing, original_color):
        if time_exceeded():
            raise TimeoutError()
        if depth == 0:
            return evaluate(b, original_color)
        cur_color = original_color if maximizing else ('W' if original_color == 'B' else 'B')
        moves = get_legal_moves(b, cur_color)
        if not moves:
            return evaluate(b, original_color)
        if maximizing:
            value = -math.inf
            for move in moves:
                val = minimax(apply_move(b, move, cur_color), depth-1, alpha, beta, False, original_color)
                if val > value:
                    value = val
                if value > alpha:
                    alpha = value
                if beta <= alpha:
                    break
            return value
        else:
            value = math.inf
            for move in moves:
                val = minimax(apply_move(b, move, cur_color), depth-1, alpha, beta, True, original_color)
                if val < value:
                    value = val
                if value < beta:
                    beta = value
                if beta <= alpha:
                    break
            return value
    # Simple move selection: evaluate each legal move with a static heuristic
    legal = get_legal_moves(board, to_move)
    if not legal:
        return "pass"
    best_move = legal[0]
    best_score = -float("inf")
    for move in legal:
        new_board = apply_move(board, move, to_move)
        score = evaluate(new_board, to_move)
        if score > best_score:
            best_score = score
            best_move = move
    return coords_to_square(*best_move)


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
