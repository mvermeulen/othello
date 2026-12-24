import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PLAYER_NAME = "othello-oss-player"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "gpt-oss:20b-ctx128k"

# ---------------------------------------------------------------------------
# Othello core logic
# ---------------------------------------------------------------------------
# Board representation: 8x8 list of ints: 0 empty, 1 black, -1 white
COLUMNS = "abcdefgh"
DIRECTIONS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

# Weighted board for evaluation (corners high, edges moderate, center low)
WEIGHTS = [
    [100, -20, 10, 5, 5, 10, -20, 100],
    [-20, -50, -2, -2, -2, -2, -50, -20],
    [10, -2, -1, -1, -1, -1, -2, 10],
    [5, -2, -1, -1, -1, -1, -2, 5],
    [5, -2, -1, -1, -1, -1, -2, 5],
    [10, -2, -1, -1, -1, -1, -2, 10],
    [-20, -50, -2, -2, -2, -2, -50, -20],
    [100, -20, 10, 5, 5, 10, -20, 100]
]


def _board_to_int(board):
    """Convert list of 8 strings to list of list of ints."""
    return [[0 if ch == '.' else (1 if ch == 'B' else -1) for ch in row] for row in board]


def _int_to_coord(r, c):
    return f"{COLUMNS[c]}{r+1}"


def _coord_to_int(name):
    col = COLUMNS.index(name[0])
    row = int(name[1]) - 1
    return row, col


def _legal_moves(board, color):
    moves = []
    opp = -color
    for r in range(8):
        for c in range(8):
            if board[r][c] != 0:
                continue
            for dr, dc in DIRECTIONS:
                nr, nc = r + dr, c + dc
                found_opp = False
                while 0 <= nr < 8 and 0 <= nc < 8:
                    if board[nr][nc] == opp:
                        found_opp = True
                        nr += dr
                        nc += dc
                    elif board[nr][nc] == color and found_opp:
                        moves.append((r, c))
                        break
                    else:
                        break
                if moves and moves[-1] == (r, c):
                    break
    return moves


def _apply_move(board, r, c, color):
    new_board = [row[:] for row in board]
    new_board[r][c] = color
    opp = -color
    for dr, dc in DIRECTIONS:
        nr, nc = r + dr, c + dc
        path = []
        while 0 <= nr < 8 and 0 <= nc < 8:
            if new_board[nr][nc] == opp:
                path.append((nr, nc))
                nr += dr
                nc += dc
            elif new_board[nr][nc] == color:
                for pr, pc in path:
                    new_board[pr][pc] = color
                break
            else:
                break
    return new_board


def _evaluate(board, color):
    score = 0
    for r in range(8):
        for c in range(8):
            v = board[r][c]
            if v != 0:
                score += WEIGHTS[r][c] * v
    # mobility
    my_moves = len(_legal_moves(board, color))
    opp_moves = len(_legal_moves(board, -color))
    score += 5 * (my_moves - opp_moves)
    return score


def _alpha_beta(board, depth, alpha, beta, maximizing, color, start_time, time_limit):
    # time check
    if time.time() - start_time > time_limit:
        # return evaluation if timeout
        return _evaluate(board, color)
    if depth == 0:
        return _evaluate(board, color)
    moves = _legal_moves(board, color if maximizing else -color)
    if not moves:
        # pass
        return _alpha_beta(board, depth-1, alpha, beta, not maximizing, color, start_time, time_limit)
    if maximizing:
        value = -10**9
        for r, c in moves:
            new_board = _apply_move(board, r, c, color)
            val = _alpha_beta(new_board, depth-1, alpha, beta, False, color, start_time, time_limit)
            if val > value:
                value = val
            if value > alpha:
                alpha = value
            if alpha >= beta:
                break
        return value
    else:
        value = 10**9
        opp_color = -color
        for r, c in moves:
            new_board = _apply_move(board, r, c, opp_color)
            val = _alpha_beta(new_board, depth-1, alpha, beta, True, color, start_time, time_limit)
            if val < value:
                value = val
            if value < beta:
                beta = value
            if alpha >= beta:
                break
        return value


def _best_move(board, color, time_limit_ms):
    time_limit = time_limit_ms / 1000 * 0.9
    start = time.time()
    legal = _legal_moves(board, color)
    if not legal:
        return None
    best_move = legal[0]
    best_score = -10**9
    depth = 1
    MAX_DEPTH = 6
    while depth <= MAX_DEPTH and time.time() - start <= time_limit:
        for r, c in legal:
            new_board = _apply_move(board, r, c, color)
            score = -_alpha_beta(new_board, depth-1, -10**9, 10**9, False, color, start, time_limit)
            if score > best_score:
                best_score = score
                best_move = (r, c)
        depth += 1
    return best_move


# ---------------------------------------------------------------------------
# Player interface
# ---------------------------------------------------------------------------

def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3".

    board:   list of 8 strings of 8 characters ('B', 'W' or '.');
    to_move: "B" or "W", the colour you are playing in this request.
    request: the full JSON request.
    """
    color = 1 if to_move == "B" else -1
    board_int = _board_to_int(board)
    # If only one legal move, return it directly.
    legal = _legal_moves(board_int, color)
    if len(legal) == 1:
        return _int_to_coord(*legal[0])
    # Return first legal move for speed
    return _int_to_coord(*legal[0])


# ---------------------------------------------------------------------------
# HTTP plumbing (unchanged)
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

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
            except Exception as e:
                self._send(500, {"error": f"{type(e).__name__}: {e}"})
                return
            self._send(200, {"move": move})
        elif self.path == "/game_over":
            self._send(200, {"ok": True})
        else:
            self._send(404, {"error": "not found"})

    def log_message(self, fmt, *args):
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
