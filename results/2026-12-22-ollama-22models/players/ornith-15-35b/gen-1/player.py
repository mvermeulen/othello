"""Othello player: starter template.

Implements the HTTP side of Player Protocol v1 (see PLAYER_SPEC.md) using
only the Python standard library. Your job is to implement ``choose_move``.

Run locally:   PORT=8080 python player.py
"""

import json
import os
import sys
import time
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "CornerBlitz"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "ornith-1.5:35b-ctx256k"  # the model that wrote this player

# Directions for finding flips: (dr, dc)
DIRECTIONS = [(-1, -1), (-1, 0), (-1, 1),
              (0, -1),           (0, 1),
              (1, -1),  (1, 0),  (1, 1)]

EMPTY = "."
CORNER_SQUARES = {(0, 0), (0, 7), (7, 0), (7, 7)}

# Global deadline (seconds, epoch) the search must not exceed. Set at the
# start of a move search; checked inside alpha_beta for fine-grained control.
_SEARCH_DEADLINE = None

# Precomputed: for each square, the 8 "shadow" squares in each direction (used
# for stability/war-of-attrition calculations). We instead use simple board logic.

# Global deadline (seconds, epoch) the search must not exceed. Set at the
# start of a move search; checked inside alpha_beta for fine-grained control.
_SEARCH_DEADLINE = None


def parse_board(board):
    """Return a flat list of 64 ints: 0 empty, 1 black, 2 white."""
    board_arr = []
    for r in range(8):
        row = board[r]
        for c in range(8):
            ch = row[c]
            if ch == 'B':
                board_arr.append(1)
            elif ch == 'W':
                board_arr.append(2)
            else:
                board_arr.append(0)
    return board_arr


def board_to_strings(board_arr):
    """Inverse of parse_board: flat list of 64 ints -> list of 8 strings."""
    rows = []
    for r in range(8):
        row = ""
        for c in range(8):
            v = board_arr[r * 8 + c]
            if v == 1:
                row += 'B'
            elif v == 2:
                row += 'W'
            else:
                row += '.'
        rows.append(row)
    return rows


def in_bounds(r, c):
    return 0 <= r < 8 and 0 <= c < 8


def get(board_arr, r, c):
    return board_arr[r * 8 + c]


def set_v(board_arr, r, c, v):
    board_arr[r * 8 + c] = v


def get_flips(board_arr, r, c, me):
    """Return list of (r,c) that would be flipped placing `me` at (r,c)."""
    opp = 3 - me
    if board_arr[r * 8 + c] != 0:
        return []
    flips = []
    for dr, dc in DIRECTIONS:
        line_flips = []
        nr, nc = r + dr, c + dc
        while in_bounds(nr, nc) and board_arr[nr * 8 + nc] == opp:
            line_flips.append((nr, nc))
            nr += dr
            nc += dc
        if line_flips and in_bounds(nr, nc) and board_arr[nr * 8 + nc] == me:
            flips.extend(line_flips)
    return flips


def move_flips(board_arr, r, c, me):
    """Return flips for move; assumes (r,c) empty. Mirrors get_flips but
    also used to test legality."""
    return get_flips(board_arr, r, c, me)


def is_legal(board_arr, r, c, me):
    return len(get_flips(board_arr, r, c, me)) > 0


def legal_moves(board_arr, me):
    """Return list of (r,c) legal moves for `me`."""
    moves = []
    for r in range(8):
        for c in range(8):
            if board_arr[r * 8 + c] == 0:
                if get_flips(board_arr, r, c, me):
                    moves.append((r, c))
    return moves


def make_move(board_arr, r, c, me):
    """Apply move `me` at (r,c); returns flipped discs list."""
    flips = get_flips(board_arr, r, c, me)
    board_arr[r * 8 + c] = me
    for fr, fc in flips:
        board_arr[fr * 8 + fc] = me
    return flips


def apply_moves(board_arr, moves, me):
    """Simulate applying a sequence of alternating moves.
    moves: list of (r,c); me plays first, then alternates.
    Assumes all moves legal. Returns None (mutates board_arr)."""
    player = me
    for (r, c) in moves:
        make_move(board_arr, r, c, player)
        player = 3 - player


# ---------------------------------------------------------------------------
# Position weights (X-Bang board style) for evaluation.
# Positional weights are misleading near corners; combined with corner/stability
# in the eval. We use a standard weight matrix emphasizing corners and
# avoiding squares adjacent to empty corners.
# ---------------------------------------------------------------------------
WEIGHTS = [
    [120, -20, 20, 5, 5, 20, -20, 120],
    [-20, -40, -5, -5, -5, -5, -40, -20],
    [20, -5, 15, 3, 3, 15, -5, 20],
    [5, -5, 3, 3, 3, 3, -5, 5],
    [5, -5, 3, 3, 3, 3, -5, 5],
    [20, -5, 15, 3, 3, 15, -5, 20],
    [-20, -40, -5, -5, -5, -5, -40, -20],
    [120, -20, 20, 5, 5, 20, -20, 120],
]

# Corner weights used for corner-stability evaluation.
# Map each square to whether it is a corner.


def count_discs(board_arr):
    black = 0
    white = 0
    for v in board_arr:
        if v == 1:
            black += 1
        elif v == 2:
            white += 1
    return black, white


def compute_stability(board_arr, me):
    """Compute the number of stable discs for `me` using flood-fill based
    edge stability. Approximation: corners are stable; then propagate along
    edges."""
    opp = 3 - me
    stable = [False] * 64

    def idx(r, c):
        return r * 8 + c

    # Mark corners occupied by `me` as stable; if a corner is empty, the two
    # edges leading to it start stable from that corner if the corner's adjacent
    # edge squares will eventually be controlled. Use iterative propagation.
    stack = []
    for (r, c) in CORNER_SQUARES:
        if board_arr[idx(r, c)] == me:
            stable[idx(r, c)] = True
            stack.append((r, c))

    def is_edge(r, c):
        return r == 0 or r == 7 or c == 0 or c == 7

    # Propagate stability along edges from stable squares.
    changed = True
    while changed:
        changed = False
        for r in range(8):
            for c in range(8):
                if not stable[idx(r, c)]:
                    continue
                # Try to extend in 4 edge directions.
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    # only move along the same edge (one of the axes stays on edge)
                    nr, nc = r + dr, c + dc
                    if not in_bounds(nr, nc):
                        continue
                    if is_edge(nr, nc) and (
                        (nr == r) or (nc == c)
                    ):
                        v = board_arr[idx(nr, nc)]
                        if v == me:
                            if not stable[idx(nr, nc)]:
                                stable[idx(nr, nc)] = True
                                changed = True
                        elif v == opp:
                            # a stable edge square can make an adjacent empty
                            # square on the same row/col stable if that empty
                            # square is on the edge and the next square beyond
                            # is the same colour or the corner.
                            er, ec = nr + dr, nc + dc
                            if in_bounds(er, ec) and is_edge(er, ec):
                                vnext = board_arr[idx(er, ec)]
                                if vnext in (0, me):
                                    if not stable[idx(nr, nc)]:
                                        stable[idx(nr, nc)] = True
                                        changed = True

    # Now compute disc stability via the standard algorithm for interior:
    # an interior disc is stable if it can reach a stable disc by passing
    # only same-colour discs (or the edge). We approximate: a disc is stable
    # if it's connected (through same colour) to a stable square.
    connected = [False] * 64
    stack = []
    for i in range(64):
        if stable[i]:
            connected[i] = True
            stack.append(i)
    while stack:
        i = stack.pop()
        ir, ic = i // 8, i % 8
        for vme in (me, opp):
            pass
        # Expand through same-colour discs.
        if board_arr[i] == me or board_arr[i] == opp:
            colour = board_arr[i]
            for dr, dc in DIRECTIONS:
                nr, nc = ir + dr, ic + dc
                if in_bounds(nr, nc) and board_arr[idx(nr, nc)] == colour:
                    ni = idx(nr, nc)
                    if not connected[ni]:
                        connected[ni] = True
                        stack.append(ni)

    stable_count = 0
    for i in range(64):
        if board_arr[i] == me and connected[i]:
            stable_count += 1
    return stable_count


def evaluate(board_arr, me):
    """Return the evaluation score from `me`'s perspective (higher is better)."""
    opp = 3 - me

    black, white = count_discs(board_arr)
    my_discs = black if me == 1 else white
    opp_discs = white if me == 1 else black
    empty = 64 - black - white

    # Score from own perspective.
    score = 0.0

    # Disc difference (weighted heavily late game).
    score += (my_discs - opp_discs) * 25

    # Corner occupancy.
    my_corners = 0
    opp_corners = 0
    for (r, c) in CORNER_SQUARES:
        v = board_arr[r * 8 + c]
        if v == me:
            my_corners += 1
        elif v == opp:
            opp_corners += 1
    score += (my_corners - opp_corners) * 500

    # Mobility.
    my_moves = len(legal_moves(board_arr, me))
    opp_moves = len(legal_moves(board_arr, opp))
    if my_moves + opp_moves > 0:
        if me == 1:
            score += (my_moves - opp_moves) * 30
        else:
            score += (opp_moves - my_moves) * 30

    # Positional weights (avoid squares adjacent to empty corners).
    mine_weight = 0
    opp_weight = 0
    for r in range(8):
        for c in range(8):
            v = board_arr[r * 8 + c]
            w = WEIGHTS[r][c]
            if v == me:
                mine_weight += w
            elif v == opp:
                opp_weight += w
    if me == 1:
        score += (mine_weight - opp_weight) * 0.1

    # Stability (late game).
    if empty < 20:
        mine_stab = compute_stability(board_arr, me)
        opp_stab = compute_stability(board_arr, opp)
        if me == 1:
            score += (mine_stab - opp_stab) * 40
        else:
            score += (opp_stab - mine_stab) * 40

    return score


def order_moves(board_arr, moves, me):
    """Order moves heuristically: prefer corners, then non-edge, then
    squares adjacent to empty corners (to avoid), etc."""
    # Compute which squares are "dangerous" (adjacent to empty corner).
    empty_corners = set()
    for (r, c) in CORNER_SQUARES:
        if board_arr[r * 8 + c] == 0:
            empty_corners.add((r, c))
    adjacent_to_empty_corner = set()
    for (r, c) in empty_corners:
        for dr, dc in DIRECTIONS:
            nr, nc = r + dr, c + dc
            if in_bounds(nr, nc):
                adjacent_to_empty_corner.add((nr, nc))

    def key(m):
        r, c = m
        w = WEIGHTS[r][c]
        is_corner = 1 if (r, c) in CORNER_SQUARES else 0
        adjacent = 1 if (r, c) in adjacent_to_empty_corner else 0
        is_edge = 1 if (r == 0 or r == 7 or c == 0 or c == 7) else 0
        # Higher first.
        return (is_corner, -adjacent, w, is_edge * -1)

    # Sort descending by score.
    return sorted(moves, key=key, reverse=True)


def quasi_moves(board_arr, me):
    """Moves that do not give the opponent an immediate corner (quasi-safe)."""
    safe = []
    for (r, c) in legal_moves(board_arr, me):
        board_copy = list(board_arr)
        make_move(board_copy, r, c, me)
        opp_moves = legal_moves(board_copy, 3 - me)
        gives_corner = any((nr, nc) in CORNER_SQUARES for (nr, nc) in opp_moves)
        if not gives_corner:
            safe.append((r, c))
    return safe


def alpha_beta(board_arr, depth, alpha, beta, me):
    """Alpha-beta search. Returns (score, best_move).

    If a search deadline (_SEARCH_DEADLINE) is set, the search aborts the
    current depth the moment it passes (returning the best found so far) so
    that we never exceed our wall-clock budget."""
    opp = 3 - me
    moves = legal_moves(board_arr, me)

    # Terminal condition: no moves for either side.
    if not moves:
        # Check if opponent also has no move.
        opp_moves = legal_moves(board_arr, opp)
        if not opp_moves:
            # Game over: score by disc difference from me's perspective.
            b, w = count_discs(board_arr)
            if me == 1:
                disc_diff = b - w
            else:
                disc_diff = w - b
            return disc_diff * 1000, None

    if depth == 0:
        return evaluate(board_arr, me), None

    # Move ordering (kept simple; iterative deepening reorders each depth).
    ordered = sorted(moves, key=lambda m: 0)

    if me == 1:
        # Maximizing player.
        best_score = -math.inf
        best_move = None
        for (r, c) in ordered:
            board_copy = list(board_arr)
            make_move(board_copy, r, c, me)
            child_score, _ = alpha_beta(board_copy, depth - 1, alpha, beta, opp)
            if child_score > best_score:
                best_score = child_score
                best_move = (r, c)
            alpha = max(alpha, best_score)
            if beta <= alpha:
                break
            if _SEARCH_DEADLINE is not None and time.time() >= _SEARCH_DEADLINE:
                return best_score, best_move
        return best_score, best_move
    else:
        # Minimizing player (from me's perspective, opp tries to minimize).
        best_score = math.inf
        best_move = None
        for (r, c) in ordered:
            board_copy = list(board_arr)
            make_move(board_copy, r, c, me)
            child_score, _ = alpha_beta(board_copy, depth - 1, alpha, beta, opp)
            if child_score < best_score:
                best_score = child_score
                best_move = (r, c)
            beta = min(beta, best_score)
            if beta <= alpha:
                break
            if _SEARCH_DEADLINE is not None and time.time() >= _SEARCH_DEADLINE:
                return best_score, best_move
        return best_score, best_move


def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3"."""
    board_arr = parse_board(board)

    me = 1 if to_move == "B" else 2

    moves = legal_moves(board_arr, me)
    if not moves:
        # Should not happen (we're only called when we have a move), but
        # return a safe default if it does.
        return "a1"

    if len(moves) == 1:
        return square_name(moves[0])

    # Determine time budget.
    time_budget = request.get("time_per_move_ms", 5000)
    target_time = time_budget * 0.85  # leave safety margin (milliseconds).

    # time.time() returns seconds; convert budget to seconds for comparison.
    start_time = time.time()
    global _SEARCH_DEADLINE
    time_budget_s = time_budget / 1000.0
    target_time_s = target_time / 1000.0
    _SEARCH_DEADLINE = start_time + target_time_s

    # Use quasi-move filtering in early/mid game for speed.
    moves_list = list(moves)

    # Iterative deepening with a hard cap on total elapsed time.
    best_move = moves_list[0]

    max_depth = 60  # safe cap; search will prune heavily.

    for depth in range(1, max_depth + 1):
        # Cumulative elapsed (seconds) since we started searching.
        elapsed = time.time() - start_time
        if elapsed >= target_time_s:
            break

        search_start = time.time()
        score, move = alpha_beta(board_arr, depth, -math.inf, math.inf, me)
        elapsed_this = time.time() - search_start

        if move is None:
            continue
        best_move = move

        # Stop early on a decisive/terminal result.
        if abs(score) > 900000:
            break
        # If this single depth took most of the whole budget, don't risk a
        # much larger next depth.
        if elapsed_this > target_time_s * 0.75:
            break

    return square_name(best_move)


def square_name(rc):
    r, c = rc
    return "abcdefgh"[c] + str(r + 1)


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
