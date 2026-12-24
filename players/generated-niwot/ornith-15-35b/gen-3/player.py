"""Othello player: HTTP server + alpha-beta search (standard library only).

Implements Player Protocol v1 (see PLAYER_SPEC.md) using only the Python
standard library. The board is stored as two 64-bit integers (bitboards);
moves are generated and applied with bit tricks. Search is negamax with
alpha-beta pruning, a transposition table and iterative deepening bounded by a
time budget.
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "Ornith"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "ornith-1.5:35b-ctx256k"  # the model that wrote this player

# ---------------------------------------------------------------------------
# Bitboard constants.
#
# Square (row r, col c) maps to bit index r*8 + c, so a1 == bit 0, h8 == bit
# 63, board[0] == row 0 == rank 1.  Orientation is arbitrary as long as the
# board <-> bitboard conversion is consistent.
# ---------------------------------------------------------------------------
FULL = (1 << 64) - 1
FILE_A = 0x0101010101010101  # column a (leftmost)
FILE_H = 0x8080808080808080  # column h (rightmost)

# The 8 directions as (index delta, file-block mask). Up/down shifts never wrap
# rows; a shift that decreases the column blocks the a-file, one that increases
# it blocks the h-file.
#   +/-8 up/down, +/-1 east/west, +/-9 down-right/up-left, +/-7 down-left/up-right
SHIFTS = [
    (8, 0), (-8, 0),
    (1, FILE_H), (-1, FILE_A),
    (9, FILE_H), (-9, FILE_A),
    (7, FILE_A), (-7, FILE_H),
]
_MASK = {s: m for (s, m) in SHIFTS}


def _shift(bit, s):
    """Shift a mask by index delta s, blocking row wrap."""
    m = _MASK[s]
    if s > 0:
        return ((bit & ~m) << s) & FULL
    return (bit & ~m) >> (-s)


# Positional weight table (higher == better square, from each side's view).
WEIGHT = [
    100, -20, 10, 5, 5, 10, -20, 100,
    -20, -50, -2, -2, -2, -2, -50, -20,
    10, -2, -1, -1, -1, -1, -2, 10,
    5, -2, -1, -1, -1, -1, -2, 5,
    5, -2, -1, -1, -1, -1, -2, 5,
    10, -2, -1, -1, -1, -1, -2, 10,
    -20, -50, -2, -2, -2, -2, -50, -20,
    100, -20, 10, 5, 5, 10, -20, 100,
]
_WEIGHT_BIT = [WEIGHT[i // 8 * 8 + (i % 8)] for i in range(64)]

CORNERS = (1 << 0) | (1 << 7) | (1 << 56) | (1 << 63)


def opponent(color):
    """Return the other colour."""
    return "W" if color == "B" else "B"


def _popcount(x):
    return bin(x).count("1")


# ---------------------------------------------------------------------------
# Board <-> bitboard conversion.
# ---------------------------------------------------------------------------
def board_to_bb(board):
    bb_b = bb_w = 0
    for r in range(8):
        row = board[r]
        for c in range(8):
            ch = row[c]
            if ch == ".":
                continue
            bit = 1 << (r * 8 + c)
            if ch == "B":
                bb_b |= bit
            else:
                bb_w |= bit
    return bb_b, bb_w


def _bb_of(board, color):
    """Bitboard for one colour from a board (list of 8 strings)."""
    bb = 0
    for r in range(8):
        row = board[r]
        for c in range(8):
            ch = row[c]
            if ch == color:
                bb |= 1 << (r * 8 + c)
    return bb


def index_to_square(idx):
    return "abcdefgh"[idx % 8] + str(idx // 8 + 1)


def move_bit_to_square(bit):
    return index_to_square(bit.bit_length() - 1)


# ---------------------------------------------------------------------------
# Rules.
# ---------------------------------------------------------------------------
def legal_moves_bb(my, opp):
    """Bitboard of legal moves for colour 'my' vs 'opp'."""
    empty = ~(my | opp) & FULL
    moves = 0
    e = opp
    while e:
        p = e & -e
        e ^= p
        for (s, _m) in SHIFTS:
            nxt = _shift(p, s)
            while nxt and (nxt & opp):
                nxt = _shift(nxt, s)
            if nxt and (nxt & my):
                mv = _shift(p, -s)  # empty square upwind of the enemy stone
                if mv and (mv & empty):
                    moves |= mv
    return moves


def compute_flips(my, opp, move):
    flips = 0
    for (s, _m) in SHIFTS:
        line = _shift(move, s)
        while line and (line & opp):
            flips |= line
            line = _shift(line, s)
        if line and (line & my):
            pass  # bracketed in this direction -> these stones flip
    return flips


def apply_move(my, opp, move):
    flips = compute_flips(my, opp, move)
    return (my | move | flips) & FULL, (opp & ~flips) & FULL


def neighbors8(mask):
    out = 0
    for (s, _m) in SHIFTS:
        out |= _shift(mask, s)
    return out


# ---------------------------------------------------------------------------
# Evaluation.
# ---------------------------------------------------------------------------
def stable_count(my, opp):
    """Stable-disc lower bound for each colour (correct, corner-driven).

    A disc is stable if it is a corner, or 4-connected to a same-colour disc
    that is already stable. Propagation starts from the four corners, so a
    claimed stable disc is genuinely un-flippable.
    """
    empty = ~(my | opp) & FULL

    my_work = my & CORNERS
    my_stable = my_work
    while my_work:
        nb = neighbors8(my_work) & ~opp & ~empty & ~my_stable
        my_stable |= nb
        my_work = nb

    opp_work = opp & CORNERS
    opp_stable = opp_work
    while opp_work:
        nb = neighbors8(opp_work) & ~my & ~empty & ~opp_stable
        opp_stable |= nb
        opp_work = nb
    return my_stable, opp_stable


def evaluate(my, opp):
    """Score from the perspective of the side to move ('my')."""
    my_discs = _popcount(my)
    opp_discs = _popcount(opp)
    total = my_discs + opp_discs

    my_moves = _popcount(legal_moves_bb(my, opp))
    opp_moves = _popcount(legal_moves_bb(opp, my))

    my_stable, opp_stable = stable_count(my, opp)

    empty = ~(my | opp)
    my_frontier = _popcount(neighbors8(my) & empty)
    opp_frontier = _popcount(neighbors8(opp) & empty)

    pos_my = pos_opp = 0
    m = my
    while m:
        b = m & -m
        pos_my += _WEIGHT_BIT[b.bit_length() - 1]
        m ^= b
    m = opp
    while m:
        b = m & -m
        pos_opp += _WEIGHT_BIT[b.bit_length() - 1]
        m ^= b

    score = (
        100 * (my_stable - opp_stable)
        + 20 * (my_moves - opp_moves)
        + 15 * (pos_my - pos_opp)
        - 12 * (my_frontier - opp_frontier)
        + 4 * (my_discs - opp_discs)
    )
    # Endgame: weight disc difference strongly as the board fills up.
    if total >= 60:
        score += 100 * (my_discs - opp_discs)
    return score


# ---------------------------------------------------------------------------
# Search: negamax + alpha-beta, transposition table and iterative deepening
# bounded by a time budget.
# ---------------------------------------------------------------------------
class Searcher:
    def __init__(self, to_move):
        self.to_move = to_move
        self.deadline = 0.0
        self.over_time = False
        self.nodes = 0
        self.tt = {}

    def _ordered(self, moves_bit, hint=0):
        lst = []
        while moves_bit:
            b = moves_bit & -moves_bit
            lst.append((_WEIGHT_BIT[b.bit_length() - 1], b))
            moves_bit ^= b
        lst.sort(key=lambda t: t[0], reverse=True)
        # Move a transposition-table first-search hint to the front.
        if hint:
            for i in range(len(lst)):
                if lst[i][1] == hint:
                    lst.insert(0, lst.pop(i))
                    break
        return lst

    def search(self, my, opp, depth, alpha, beta):
        self.nodes += 1
        if self.nodes & 0x3FFFF == 0 and time.monotonic() > self.deadline:
            self.over_time = True

        moves = legal_moves_bb(my, opp)
        if moves == 0:
            if not legal_moves_bb(opp, my):
                return evaluate(my, opp)  # game over
            # Pass: switch turn, same board, one fewer ply.
            return -self.search(opp, my, max(depth - 1, 0), -beta, -alpha)

        if self.over_time or depth <= 0:
            return evaluate(my, opp)

        key = my ^ (opp << 1) ^ (1 if self.to_move == "B" else 0)
        entry = self.tt.get(key)
        move_hint = 0
        if entry is not None:
            _, ttm, _, tte, ttc = entry
            move_hint = ttm
            if ttc == "exact":
                return tte
            if ttc == "lower" and tte >= beta:
                return tte
            if ttc == "upper" and tte <= alpha:
                return tte

        best_score = -(1 << 62)
        alpha0 = alpha
        best_move = moves & -moves  # guaranteed legal fallback

        for _w, mv in self._ordered(moves, move_hint):
            if self.over_time:
                break
            new_my, new_opp = apply_move(my, opp, mv)
            score = -self.search(new_my, new_opp, depth - 1, -beta, -alpha)
            if self.over_time:
                break
            if score > best_score:
                best_score = score
                best_move = mv
            if best_score > alpha:
                alpha = best_score
            if alpha >= beta:
                break

        if best_move == 0:
            best_move = moves & -moves  # safety net

        flag = "exact"
        if best_score <= alpha0:
            flag = "upper"
        elif best_score >= beta:
            flag = "lower"
        self.tt[key] = (depth, best_move, alpha0, beta, flag)
        return best_score


def choose_move(board, to_move, request):
    bb_my, bb_opp = board_to_bb(board)
    if to_move == "W":
        bb_my, bb_opp = bb_opp, bb_my

    time_ms = request.get("time_per_move_ms", 5000)
    budget = max(0.20, min(time_ms / 1000.0 * 0.82, 3.8))
    deadline = time.monotonic() + budget

    legal = legal_moves_bb(bb_my, bb_opp)
    if legal == 0:
        # We are only asked when we have a move; never crash on a bad request.
        return index_to_square((legal & -legal).bit_length() - 1)

    searcher = Searcher(to_move)
    searcher.deadline = deadline
    searcher.over_time = False

    best_move = None
    best_move_bit = 0
    best_score = -(1 << 62)
    alpha = -(1 << 62)

    for depth in range(1, 64):
        local_alpha = -(1 << 62)
        for _w, mv in searcher._ordered(legal):
            new_my, new_opp = apply_move(bb_my, bb_opp, mv)
            score = -searcher.search(new_my, new_opp, depth - 1,
                                     -(1 << 62), -local_alpha)
            if searcher.over_time:
                break
            if score > local_alpha:
                local_alpha = score
                best_move_bit = mv
                best_move = move_bit_to_square(mv)
                best_score = score
            if score > alpha:
                alpha = score
        if searcher.over_time:
            break
        if abs(best_score) > 19000:  # essentially decided
            break

    if best_move is None:
        best_move = index_to_square((legal & -legal).bit_length() - 1)
    return best_move


# ---------------------------------------------------------------------------
# HTTP plumbing (you normally do not need to change anything below).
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
