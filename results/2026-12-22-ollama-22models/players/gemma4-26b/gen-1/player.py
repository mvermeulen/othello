"""Othello player: starter template.

Implements the HTTP side of Player Protocol v1 (see PLAYER_SPEC.md) using
only the Python standard library. Your job is to implement ``choose_move``.

Run locally:   PORT=8080 python player.py
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "Gemma's Othello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "gemma4:26b-ctx256k"


def coord_to_pos(coord):
    col = ord(coord[0]) - ord('a')
    row = int(coord[1:]) - 1
    return row, col


def pos_to_coord(row, col):
    return chr(ord('a') + col) + str(row + 1)


def get_legal_moves(board, to_move):
    opponent = 'W' if to_move == 'B' else 'B'
    moves = []
    for r in range(8):
        for c in range(8):
            if board[r][c] != '.':
                continue

            # Check all 8 directions
            can_move = False
            for dr, dc in [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]:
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
                moves.append((r, c))
    return moves


def make_move(board, row, col, to_move):
    new_board = [list(r) for r in board]
    opponent = 'W' if to_move == 'B' else 'B'
    new_board[row][col] = to_move

    for dr, dc in [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]:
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
        # This should not happen based on the spec
        return "pass"

    # For now, just pick the first legal move.
    r, c = legal_moves[0]
    return pos_to_coord(r, c)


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
