"""Othello player: alpha-beta search with positional evaluation.

Implements the HTTP side of Player Protocol v1 (see PLAYER_SPEC.md) using
only the Python standard library. Full Othello rules implemented from scratch.
"""

import json
import os
import sys
sys.setrecursionlimit(10000)
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "qwen-othello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "qwen3.6:35b-ctx256k"

# ---------------------------------------------------------------------------
# Othello rules (full implementation)
# ---------------------------------------------------------------------------

EMPTY = '.'
B, W = 'B', 'W'
OPPOSITE = {B: W, W: B}
DIRS = [(-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0), (1, 1)]

# Positional weight table – rewards corners, punishes squares adjacent to corners
WEIGHTS = [
    [120, -20,  20,   5,   5,  20, -20, 120],
    [-20, -40,  -5,  -5,  -5,  -5, -40, -20],
    [ 20,   -5,  15,   3,   3,  15,  -5,  20],
    [  5,   -5,   3,   3,   3,   3,  -5,   5],
    [  5,   -5,   3,   3,   3,   3,  -5,   5],
    [ 20,   -5,  15,   3,   3,  15,  -5,  20],
    [-20, -40,  -5,  -5,  -5,  -5, -40, -20],
    [120, -20,  20,   5,   5,  20, -20, 120],
]

CORNERS = [(0, 0), (0, 7), (7, 0), (7, 7)]


def flip_count(board, r, c, colour):
    """Return the number of discs flipped by placing `colour` at (r, c)."""
    opp = OPPOSITE[colour]
    total = 0
    for dr, dc in DIRS:
        nr, nc = r + dr, c + dc
        line = []
        while 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == opp:
            line.append((nr, nc))
            nr += dr
            nc += dc
        if line and 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == colour:
            total += len(line)
    return total


def make_moves(board, r, c, colour):
    """Place `colour` at (r, c), flip discs, return the new board as list of lists."""
    opp = OPPOSITE[colour]
    nb = [list(row) for row in board]
    nb[r][c] = colour
    for dr, dc in DIRS:
        nr, nc = r + dr, c + dc
        line = []
        while 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == opp:
            line.append((nr, nc))
            nr += dr
            nc += dc
        if line and 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == colour:
            for fr, fc in line:
                nb[fr][fc] = colour
    return nb


def find_discs(board, colour):
    """Return list of (r, c) where `colour` has a disc."""
    result = []
    for r in range(8):
        for c in range(8):
            if board[r][c] == colour:
                result.append((r, c))
    return result


def count_discs(board, colour):
    """Count discs of `colour`."""
    n = 0
    for r in range(8):
        for c in range(8):
            if board[r][c] == colour:
                n += 1
    return n


def legal_moves_for_player(board, colour):
    """Return list of (r, c) that are legal moves for `colour`."""
    moves = []
    for r in range(8):
        for c in range(8):
            if board[r][c] == EMPTY and flip_count(board, r, c, colour) > 0:
                moves.append((r, c))
    return moves


def count_mobility(board, my_colour):
    """Count total legal moves across both players – proxy for mobility advantage."""
    opp = OPPOSITE[my_colour]
    my_legal = len(legal_moves_for_player(board, my_colour))
    opp_legal = len(legal_moves_for_player(board, opp))
    # Only return when it's actually our turn (caller knows)
    return my_legal - opp_legal


def evaluate_board(board, my_colour):
    """Evaluate board from perspective of `my_colour`. Higher is better."""
    opponent = OPPOSITE[my_colour]

    # --- Phase-dependent evaluation ---
    my_count = count_discs(board, my_colour)
    opp_count = count_discs(board, opponent)
    total_played = my_count + opp_count

    score = 0.0

    if total_played < 24:
        # Opening / early middlegame: corner acquisition and near-corner penalties
        for r in range(8):
            for c in range(8):
                score += WEIGHTS[r][c] * (1 if board[r][c] == my_colour else -1)

        # Mobility bonus (slightly heavier in opening)
        mobility = count_mobility(board, my_colour)
        score += mobility * 3.0

    elif total_played > 56:
        # Endgame: pure disc difference wins
        score = (my_count - opp_count) * 100
    else:
        # Late middlegame: transition – weights + disc count
        for r in range(8):
            for c in range(8):
                score += WEIGHTS[r][c] * (1 if board[r][c] == my_colour else -1)

        mobility = count_mobility(board, my_colour)
        score += mobility * 2.0

        # Small disc-count bonus to steer toward endgame advantage
        score += (my_count - opp_count) * 5.0

    return score


def get_corner_status(board):
    """Return dict of corner ownership: how many corners each colour owns, and their status."""
    status = {B: [], W: [], '.': []}
    for cr, cc in CORNERS:
        status[board[cr][cc]].append((cr, cc))
    return status


def near_corner_penalty(board, colour):
    """Penalty for opponent having discs adjacent to corners they don't own."""
    opp = OPPOSITE[colour]
    penalty = 0
    corner_neighbors = [
        [(1, 1)],                          # a1 → b2
        [(1, 6)],                          # h1 → g2
        [(6, 1)],                          # a8 → b7
        [(6, 6)],                          # h8 → g7
    ]
    my_corners = sum(1 for cr, cc in CORNERS if board[cr][cc] == colour)

    for i, (cr, cc) in enumerate(CORNERS):
        if board[cr][cc] != opp:
            # We or empty own this corner – penalty if opponent is adjacent
            for nr, nc in corner_neighbors[i]:
                if board[nr][nc] == opp:
                    # How many of our corners do we have? More = bigger penalty
                    penalty += 20 * my_corners
        elif board[cr][cc] == opp:
            # Opponent owns the corner – big penalty for losing it
            penalty -= 50

    return penalty


def evaluate_board_v3(board, my_colour):
    """Improved evaluation using corner and near-corner analysis."""
    opponent = OPPOSITE[my_colour]
    my_count = count_discs(board, my_colour)
    opp_count = count_discs(board, opponent)
    total_played = my_count + opp_count

    score = 0.0

    # Corner ownership
    corners_owned = sum(1 for cr, cc in CORNERS if board[cr][cc] == my_colour)
    corners_lost = sum(1 for cr, cc in CORNERS if board[cr][cc] == opponent)

    score += (corners_owned - corners_lost) * 200.0

    # Near-corner penalty
    score += near_corner_penalty(board, my_colour)

    # Mobility
    mobility = count_mobility(board, my_colour)
    score += mobility * 4.0

    if total_played < 20:
        # Opening: use positional weights
        for r in range(8):
            for c in range(8):
                score += WEIGHTS[r][c] * (1 if board[r][c] == my_colour else -1)
    elif total_played > 60:
        # Endgame: pure disc difference, with corner bonus
        score += (my_count - opp_count) * 35.0
    else:
        # Transition: position + mobility
        for r in range(8):
            for c in range(8):
                score += WEIGHTS[r][c] * (1 if board[r][c] == my_colour else -1)

    return score


def order_moves(board, colour, moves):
    """Order moves for better alpha-beta pruning: most flips first."""
    scored = []
    for r, c in moves:
        f = flip_count(board, r, c, colour)
        # Bonus for corners, bonus for not giving opponent a corner
        bonus = 0
        if (r, c) in CORNERS:
            bonus += 100
        scored.append((f * 10 + bonus, (r, c)))
    return sorted(scored, key=lambda x: -x[0])


def alpha_beta(board, depth, alpha, beta, maximising, my_colour):
    """Alpha-beta search. Returns score from perspective of `my_colour`."""
    current = my_colour if maximising else OPPOSITE[my_colour]
    opp = OPPOSITE[current]

    # Check terminal: no moves for either player → game over
    my_moves = legal_moves_for_player(board, current)
    if not my_moves:
        opp_moves = legal_moves_for_player(board, opp)
        if not opp_moves:
            my_discs = count_discs(board, my_colour)
            opp_discs = count_discs(board, OPPOSITE[my_colour])
            diff = my_discs - opp_discs
            return diff * 35.0 if maximising else -diff * 35.0
        # Pass: recurse with opponent's turn, but still decrement depth
        # to prevent unbounded recursion from alternating passes.
        if depth <= 0:
            return evaluate_board_v3(board, my_colour)
        return alpha_beta(board, depth - 1, -beta, -alpha, False, my_colour)

    # Leaf node
    if depth == 0:
        val = evaluate_board_v3(board, my_colour)
        return val

    ordered = order_moves(board, current, my_moves)

    if maximising:
        best = float('-inf')
        for _, (r, c) in ordered:
            nb = make_moves(board, r, c, current)
            val = alpha_beta(nb, depth - 1, alpha, beta, False, my_colour)
            best = max(best, val)
            alpha = max(alpha, val)
            if beta <= alpha:
                break
        return best
    else:
        best = float('inf')
        for _, (r, c) in ordered:
            nb = make_moves(board, r, c, current)
            val = alpha_beta(nb, depth - 1, alpha, beta, True, my_colour)
            best = min(best, val)
            beta = min(beta, val)
            if beta <= alpha:
                break
        return best


def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3"."""

    # Determine time limit in seconds
    time_limit = request.get("time_per_move_ms", 5000) / 1000.0
    deadline = time.monotonic() + min(time_limit * 0.85, 4.0)  # leave safety margin

    my_colour = to_move
    opp = OPPOSITE[my_colour]

    legal = legal_moves_for_player(board, my_colour)
    if not legal:
        raise ValueError("No legal moves but asked to move")

    total_played = sum(row.count(B) + row.count(W) for row in board)

    # Depth selection based on game phase and time available
    remaining_squares = 64 - total_played
    if remaining_squares > 30:
        depth = 4   # Opening – faster search, more positions matter
    elif remaining_squares > 15:
        depth = 6   # Middle game
    else:
        depth = 8   # Endgame – deeper is better

    # Use iterative deepening for time management
    best_move = legal[0]  # fallback
    best_val = None

    my_start_time = time.monotonic()

    for current_depth in range(1, depth + 1):
        if time.monotonic() > deadline:
            break

        ordered = order_moves(board, my_colour, legal)
        current_best_val = float('-inf')
        chosen = None

        # Alpha-beta at this depth
        for _, (r, c) in ordered:
            nb = make_moves(board, r, c, my_colour)
            val = alpha_beta(nb, current_depth - 1, float('-inf'), float('inf'), False, my_colour)

            if val > current_best_val:
                current_best_val = val
                chosen = (r, c)

            # Time check mid-search
            if time.monotonic() > deadline:
                break

        best_val = current_best_val
        if chosen is not None:
            best_move = chosen
        else:
            break  # nothing searched, keep previous best

    r, c = best_move
    return f"{'abcdefgh'[c]}{r + 1}"


# ---------------------------------------------------------------------------
# HTTP plumbing (you normally do not need to change anything below)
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
