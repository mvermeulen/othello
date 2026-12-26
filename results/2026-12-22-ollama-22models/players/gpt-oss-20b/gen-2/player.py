"""Othello player: starter template.

Implements the HTTP side of Player Protocol v1 (see PLAYER_SPEC.md) using
only the Python standard library. Your job is to implement ``choose_move``.

Run locally:   PORT=8080 python player.py
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "othello-gpt"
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
    # convert board strings to mutable list of list of chars
    board_state = [list(row) for row in board]

    # helper constants
    ROWS, COLS = 8, 8
    DIRECTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1),
                  (-1, -1), (-1, 1), (1, -1), (1, 1)]

    def opponent(colour):
        return "W" if colour == "B" else "B"

    def in_bounds(r, c):
        return 0 <= r < ROWS and 0 <= c < COLS

    def legal_moves(state, colour):
        opp = opponent(colour)
        moves = []
        for r in range(ROWS):
            for c in range(COLS):
                if state[r][c] != '.':
                    continue
                for dr, dc in DIRECTIONS:
                    nr, nc = r + dr, c + dc
                    if not in_bounds(nr, nc) or state[nr][nc] != opp:
                        continue
                    nr += dr
                    nc += dc
                    while in_bounds(nr, nc):
                        if state[nr][nc] == '.':
                            break
                        if state[nr][nc] == colour:
                            moves.append((r, c))
                            break
                        nr += dr
                        nc += dc
        return moves

    def apply_move(state, colour, move):
        # returns new state
        r, c = move
        new_state = [row[:] for row in state]
        new_state[r][c] = colour
        opp = opponent(colour)
        for dr, dc in DIRECTIONS:
            nr, nc = r + dr, c + dc
            if not in_bounds(nr, nc) or new_state[nr][nc] != opp:
                continue
            path = []
            while in_bounds(nr, nc) and new_state[nr][nc] == opp:
                path.append((nr, nc))
                nr += dr
                nc += dc
            if in_bounds(nr, nc) and new_state[nr][nc] == colour:
                for pr, pc in path:
                    new_state[pr][pc] = colour
        return new_state

    def board_to_score(state, colour):
        # simple evaluation: corners, mobility, disc count
        opp = opponent(colour)
        corners = [(0, 0), (0, 7), (7, 0), (7, 7)]
        colour_corners = sum(1 for r, c in corners if state[r][c] == colour)
        opp_corners = sum(1 for r, c in corners if state[r][c] == opp)
        colour_moves = len(legal_moves(state, colour))
        opp_moves = len(legal_moves(state, opp))
        colour_disc = sum(row.count(colour) for row in state)
        opp_disc = sum(row.count(opp) for row in state)
        return (
            100 * (colour_corners - opp_corners)
            + 10 * (colour_moves - opp_moves)
            + 1 * (colour_disc - opp_disc)
        )

    def minimax(state, depth, alpha, beta, maximizing, current, original):
        opp = opponent(current)
        moves = legal_moves(state, current)
        if depth == 0 or (not moves and not legal_moves(state, opp)):
            return board_to_score(state, original)
        if maximizing:
            max_val = -float("inf")
            if not moves:
                return minimax(state, depth - 1, alpha, beta, not maximizing, opp, original)
            for mv in moves:
                val = minimax(apply_move(state, current, mv), depth - 1, alpha, beta, False, opp, original)
                if val > max_val:
                    max_val = val
                alpha = max(alpha, val)
                if beta <= alpha:
                    break
            return max_val
        else:
            min_val = float("inf")
            if not moves:
                return minimax(state, depth - 1, alpha, beta, not maximizing, opp, original)
            for mv in moves:
                val = minimax(apply_move(state, current, mv), depth - 1, alpha, beta, True, opp, original)
                if val < min_val:
                    min_val = val
                beta = min(beta, val)
                if beta <= alpha:
                    break
            return min_val

    # main logic
    legal = legal_moves(board_state, to_move)
    if not legal:
        raise ValueError("No legal moves available")
    if len(legal) == 1:
        r, c = legal[0]
        return f"{chr(ord('a') + c)}{r + 1}"

    best_score = -float("inf")
    best_move = None
    for mv in legal:
        val = minimax(apply_move(board_state, to_move, mv), 3, -float("inf"), float("inf"), False, opponent(to_move), to_move)
        if val > best_score:
            best_score = val
            best_move = mv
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
