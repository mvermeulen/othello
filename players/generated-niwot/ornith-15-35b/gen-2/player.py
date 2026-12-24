"""Othello player: starter template.

Implements the HTTP side of Player Protocol v1 (see PLAYER_SPEC.md) using
only the Python standard library. My job is to implement ``choose_move``.

Strategy: bitboard representation with iterative-deepening alpha-beta search
and a heuristic evaluation (corners, mobility, frontier/stability, positional
weights, and a game-phase-weighted disc count).

Run locally:   PORT=8080 python player.py
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "DiscDominator"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "ornith-1.5:35b-ctx256k"  # the model that wrote this player

# ---------------------------------------------------------------------------
# Bitboard constants
# ---------------------------------------------------------------------------
FULL = (1 << 64) - 1
FILE_A = 0x0101010101010101
FILE_H = 0x8080808080808080
CORNER_MASK = 0x8100000000000081  # a1(0), h1(7), a8(56), h8(63)

# The 8 unit-step shift functions (each file-masked to avoid wrap-around).
# Index i == r*8 + c where board[r][c] is square "abcdefgh"[c] + str(r+1).
def _make_shifts():
    A = FILE_A
    H = FILE_H
    return [
        lambda x: x >> 1,               # LEFT
        lambda x: (x & ~H) << 1,        # RIGHT
        lambda x: x >> 8,               # UP
        lambda x: x << 8,               # DOWN
        lambda x: (x & ~A) >> 9,        # UP-LEFT
        lambda x: (x & ~H) << 9,        # DOWN-RIGHT
        lambda x: (x & ~H) >> 7,        # UP-RIGHT
        lambda x: (x & ~A) << 7,        # DOWN-LEFT
    ]

SHIFTS = _make_shifts()

# Positional (weight) matrix, indexed by square i = r*8 + c (row 0 == rank 1).
_BASE_W = [
    [120, -20, 20, 5, 5, 20, -20, 120],
    [-20, -40, -5, -5, -5, -5, -40, -20],
    [20, -5, 15, 5, 5, 15, -5, 20],
    [5, -5, 5, 5, 5, 5, -5, 5],
    [5, -5, 5, 5, 5, 5, -5, 5],
    [20, -5, 15, 5, 5, 15, -5, 20],
    [-20, -40, -5, -5, -5, -5, -40, -20],
    [120, -20, 20, 5, 5, 20, -20, 120],
]
WEIGHT = [v for row in _BASE_W for v in row]

INF = 1 << 29


class SearchTimeout(Exception):
    pass


# ---------------------------------------------------------------------------
# Core bitboard operations
# ---------------------------------------------------------------------------
def popcount(x):
    return x.bit_count()


def legal_moves(my, opp):
    """Return a bitmask of legal squares for the player owning ``my`` discs."""
    if my == 0:
        return 0
    empty = ~(my | opp) & FULL
    moves = 0
    for b in SHIFTS:
        front = b(my) & opp
        res = front
        while front:
            front = b(front) & opp
            res |= front
        moves |= b(res) & empty
    return moves


def gen_list(my, opp):
    """Return a list of legal square indices for the player owning ``my``."""
    m = legal_moves(my, opp)
    res = []
    while m:
        lsb = m & -m
        res.append(lsb.bit_length() - 1)
        m ^= lsb
    return res


def do_move(my, opp, sq):
    """Place a ``my`` disc on ``sq``; return (new_my, new_opp) bitboards."""
    bit = 1 << sq
    flipped = 0
    for s in SHIFTS:
        p = s(bit) & FULL
        chain = 0
        found = False
        while p:
            if p & opp:
                chain |= p
                found = True
                p = s(p) & FULL
            elif p & my:
                if found:
                    flipped |= chain
                break
            else:
                break
    return my | bit | flipped, opp & ~flipped


def parse_board(board, to_move):
    """Convert the JSON board array into (my, opp) bitboards."""
    my = 0
    opp = 0
    oc = "W" if to_move == "B" else "B"
    for r in range(8):
        row = board[r]
        base = r << 3
        for c in range(8):
            ch = row[c]
            if ch == to_move:
                my |= 1 << (base + c)
            elif ch == oc:
                opp |= 1 << (base + c)
    return my, opp


def sq_name(sq):
    r, c = divmod(sq, 8)
    return chr(97 + c) + str(r + 1)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(my, opp, me_mob=None):
    """Evaluate from the perspective of the side owning ``my`` discs."""
    my_cnt = my.bit_count()
    opp_cnt = opp.bit_count()
    empty = ~(my | opp) & FULL
    filled = 64 - my_cnt - opp_cnt

    corner_diff = (my & CORNER_MASK).bit_count() - (opp & CORNER_MASK).bit_count()

    if me_mob is None:
        me_mob = popcount(legal_moves(my, opp))
        opp_mob = popcount(legal_moves(opp, my))
    else:
        opp_mob = popcount(legal_moves(opp, my))
    mobility_diff = me_mob - opp_mob

    adj = 0
    for s in SHIFTS:
        adj |= s(empty)
    frontier = adj & (my | opp)
    frontier_diff = (frontier & opp).bit_count() - (frontier & my).bit_count()

    my_pos = 0
    mm = my
    while mm:
        lsb = mm & -mm
        my_pos += WEIGHT[lsb.bit_length() - 1]
        mm ^= lsb
    opp_pos = 0
    mm = opp
    while mm:
        lsb = mm & -mm
        opp_pos += WEIGHT[lsb.bit_length() - 1]
        mm ^= lsb
    positional_diff = my_pos - opp_pos

    disc_diff = my_cnt - opp_cnt

    if filled <= 4:
        # Opening: positional + corner + mobility dominate.
        score = 60 * corner_diff + 40 * mobility_diff + 25 * frontier_diff + 12 * positional_diff
    elif filled >= 53:
        # Endgame: disc difference and corners dominate.
        score = 100 * corner_diff + 100 * disc_diff + 20 * mobility_diff + 15 * frontier_diff
    else:
        score = 60 * corner_diff + 15 * mobility_diff + 15 * frontier_diff + 6 * positional_diff + 4 * disc_diff
    return score


# ---------------------------------------------------------------------------
# Search (negamax with alpha-beta, iterative deepening)
# ---------------------------------------------------------------------------
def alpha_beta(my, opp, depth, alpha, beta, deadline):
    mlist = gen_list(my, opp)
    if not mlist:
        # Side to move has no move: pass if opponent can move, else terminal.
        if not gen_list(opp, my):
            return evaluate(my, opp)
        return -alpha_beta(opp, my, depth - 1, -beta, -alpha, deadline)

    empty = ~(my | opp) & FULL
    if empty == 0 or depth == 0:
        return evaluate(my, opp, me_mob=len(mlist))

    mlist.sort(key=lambda s: WEIGHT[s], reverse=True)

    best = -INF
    for sq in mlist:
        nmy, nopp = do_move(my, opp, sq)
        val = -alpha_beta(nopp, nmy, depth - 1, -beta, -alpha, deadline)
        if val > best:
            best = val
            if best > alpha:
                alpha = best
                if alpha >= beta:
                    break
        if time.monotonic() > deadline:
            raise SearchTimeout()
    return best


def choose_move(board, to_move, request):
    """Return the move to play, as a square name such as "d3"."""
    budget = request.get("time_per_move_ms", 5000) or 5000
    my, opp = parse_board(board, to_move)

    moves = legal_moves(my, opp)
    if moves == 0:
        # Should never happen (master only asks when we have a move); safety.
        return "a1"
    if popcount(moves) == 1:
        return sq_name((moves & -moves).bit_length() - 1)

    start = time.monotonic()
    deadline = start + max(0.05, min(budget / 1000.0 * 0.9, 4.0))

    moves_list = gen_list(my, opp)
    if not moves_list:
        # No legal move available; nothing to choose (should not be asked).
        return "a1"

    # Guaranteed-legal move we can always fall back to (first legal square).
    best_move = moves_list[0]

    try:
        for depth in range(1, 61):
            alpha = -INF
            beta = INF
            best_val = -INF
            local_best = None
            timed_out = False
            for sq in moves_list:
                nmy, nopp = do_move(my, opp, sq)
                try:
                    val = -alpha_beta(nopp, nmy, depth - 1, -beta, -alpha, deadline)
                except SearchTimeout:
                    timed_out = True
                    break
                if val > best_val:
                    best_val = val
                    local_best = sq
                    if best_val > alpha:
                        alpha = best_val
                        if alpha >= beta:
                            break
            if local_best is None:
                break  # timed out before completing even one move
            best_move = local_best
            if time.monotonic() >= deadline:
                break
    except SearchTimeout:
        pass

    # Absolute safety net: recompute a legal move if the search produced an
    # illegal one (should not happen).
    if best_move not in moves_list:
        best_move = moves_list[0]
    return sq_name(best_move)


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
            self._send(200, {"move": move,
                             "debug": {"player": PLAYER_NAME}})
        elif self.path == "/game_over":
            self._send(200, {"ok": True})
        else:
            self._send(404, {"error": "not found"})

    def log_message(self, fmt, *args):  # keep stdout quiet
        pass


def main():
    sys.setrecursionlimit(10000)
    port = int(os.environ.get("PORT", "8080"))
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"{PLAYER_NAME} listening on port {port}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
