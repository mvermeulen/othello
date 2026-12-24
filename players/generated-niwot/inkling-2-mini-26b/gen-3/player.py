"""Othello player.

Implements Othello rules itself (legal move generation, flipping, passing) and
choose_move via alpha-beta search with iterative deepening and a time budget.

Standard library only.
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "inkling-2-mini-othello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "inkling-2-mini:latest-ctx256k"

BLACK = 0
WHITE = 1
FULL = (1 << 64) - 1

# (dr, dc) directions
DIRS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

# Precomputed outward cell lines: for square idx = r*8+c and direction d,
# the cells along the direction (nearest first) as integer indices.
DIR_LINES = [[] for _ in range(64)]
for _r in range(8):
    for _c in range(8):
        for _d, (_dr, _dc) in enumerate(DIRS):
            _cells = []
            _rr, _cc = _r + _dr, _c + _dc
            while 0 <= _rr < 8 and 0 <= _cc < 8:
                _cells.append(_rr * 8 + _cc)
                _rr += _dr
                _cc += _dc
            DIR_LINES[_r * 8 + _c].append(tuple(_cells))

# Classic positional weights (rank 1 top).
WEIGHTS = (
    (120, -20, 20, 5, 5, 20, -20, 120),
    (-20, -40, -4, -4, -4, -4, -40, -20),
    (20, -4, 7, -3, -3, 7, -4, 20),
    (5, -4, -3, -2, -2, -3, -4, 5),
    (5, -4, -3, -2, -2, -3, -4, 5),
    (20, -4, 7, -3, -3, 7, -4, 20),
    (-20, -40, -4, -4, -4, -4, -40, -20),
    (120, -20, 20, 5, 5, 20, -20, 120),
)
W_FLAT = [WEIGHTS[r][c] for r in range(8) for c in range(8)]

MOBILITY_WEIGHT = 4.0
DISC_WEIGHT_BASE = 0.5
DISC_WEIGHT_RAMP = 0.12

EMPTY = 0
OPP = (1, 0)  # index 0 -> black, 1 -> white

_SQUARE_NAMES = {}
name = "abcdefgh"
for _r in range(8):
    for _c in range(8):
        _SQUARE_NAMES[_r * 8 + _c] = (name[_c] + str(_r + 1))

NAME_TO_IDX = {}
for _r in range(8):
    for _c in range(8):
        NAME_TO_IDX[name[_c] + str(_r + 1)] = _r * 8 + _c


class _TimeUp(Exception):
    pass


def _other(color):
    return 1 if color == 0 else 0


def _parse_board(board):
    black = 0
    white = 0
    for r in range(8):
        row = board[r]
        for c in range(8):
            ch = row[c]
            if ch == 'B':
                black |= 1 << (r * 8 + c)
            elif ch == 'W':
                white |= 1 << (r * 8 + c)
    return black, white


def _line_flips(me_mask, opp_mask, idx, d):
    line = 0
    for cidx in DIR_LINES[idx][d]:
        bit = 1 << cidx
        if opp_mask & bit:
            line |= bit
        elif me_mask & bit:
            return line
        else:
            return 0
    return 0


def _flips_mask(me_mask, opp_mask, idx):
    flips = 0
    for d in range(8):
        flips |= _line_flips(me_mask, opp_mask, idx, d)
    return flips


def _legal_moves_mask(black, white, color):
    """Return (moves_mask, flips_dict) where flips_dict maps square idx -> flip mask."""
    if color == 0:
        me = black
        opp = white
    else:
        me = white
        opp = black
    empty = FULL & ~black & ~white
    moves = 0
    flips_dict = {}
    e = empty
    while e:
        lsb = e & -e
        idx = lsb.bit_length() - 1
        e ^= lsb
        f = _flips_mask(me, opp, idx)
        if f:
            moves |= lsb
            flips_dict[idx] = f
    return moves, flips_dict


def _disc_diff(black, white, me):
    bd = black.bit_count()
    wd = white.bit_count()
    return bd - wd if me == 0 else wd - bd


def _evaluate(black, white, me):
    if me == 0:
        my = black
        op = white
    else:
        my = white
        op = black
    # positional weights
    score = 0
    m = my
    while m:
        lsb = m & -m
        idx = lsb.bit_length() - 1
        score += W_FLAT[idx]
        m ^= lsb
    m = op
    while m:
        lsb = m & -m
        idx = lsb.bit_length() - 1
        score -= W_FLAT[idx]
        m ^= lsb
    # disc count
    disc_diff = my.bit_count() - op.bit_count()
    empties = (FULL & ~my & ~op).bit_count()
    disc_w = DISC_WEIGHT_BASE + DISC_WEIGHT_RAMP * max(0, 32 - empties)
    score += disc_diff * disc_w
    # mobility
    my_moves, _ = _legal_moves_mask(black, white, me)
    op_moves, _ = _legal_moves_mask(black, white, 1 if me == 0 else 0)
    score += (my_moves.bit_count() - op_moves.bit_count()) * MOBILITY_WEIGHT
    return score


def _order_moves(legal_mask, flips_dict):
    moves = []
    e = legal_mask
    while e:
        lsb = e & -e
        idx = lsb.bit_length() - 1
        e ^= lsb
        moves.append((idx, flips_dict[idx].bit_count()))
    moves.sort(key=lambda x: -x[1])
    return [idx for idx, _ in moves]


def _search(black, white, turn, me, depth, alpha, beta, deadline, nodes, memo):
    nodes[0] += 1
    if nodes[0] & 0xFF == 0 and time.time() > deadline:
        raise _TimeUp()

    key = None
    if memo is not None:
        key = (black, white, turn)
        entry = memo.get(key)
        if entry is not None:
            d, v = entry
            if d >= depth:
                return v

    me_turn_mask = black if turn == 0 else white
    opp_turn_mask = white if turn == 0 else black

    moves, flips_dict = _legal_moves_mask(black, white, turn)
    if not moves:
        # current player passes; check if opponent also has no moves
        opp_turn = 1 if turn == 0 else 0
        opp_moves, _ = _legal_moves_mask(black, white, opp_turn)
        if not opp_moves:
            return _disc_diff(black, white, me)
        # pass costs one ply
        v = _search(black, white, opp_turn, me, depth - 1, alpha, beta, deadline, nodes, memo)
        if memo is not None:
            memo[key] = (depth, v)
        return v

    if depth == 0:
        return _evaluate(black, white, me)

    ordered = _order_moves(moves, flips_dict)

    if turn == me:
        best = -float('inf')
        best_v = None
        for idx in ordered:
            f = flips_dict[idx]
            bit = 1 << idx
            if turn == 0:
                nblack = black | bit | f
                nwhite = white & ~f
            else:
                nwhite = white | bit | f
                nblack = black & ~f
            v = _search(nblack, nwhite, 1 if turn == 0 else 0, me, depth - 1, alpha, beta, deadline, nodes, memo)
            if v > best:
                best = v
            if v > alpha:
                alpha = v
            if alpha >= beta:
                break
        best_v = best
    else:
        best = float('inf')
        for idx in ordered:
            f = flips_dict[idx]
            bit = 1 << idx
            if turn == 0:
                nblack = black | bit | f
                nwhite = white & ~f
            else:
                nwhite = white | bit | f
                nblack = black & ~f
            v = _search(nblack, nwhite, 1 if turn == 0 else 0, me, depth - 1, alpha, beta, deadline, nodes, memo)
            if v < best:
                best = v
            if v < beta:
                beta = v
            if alpha >= beta:
                break
        best_v = best

    if memo is not None:
        memo[key] = (depth, best_v)
    return best_v


def _root_search(black, white, me, depth, deadline, nodes, memo):
    moves, flips_dict = _legal_moves_mask(black, white, me)
    if not moves:
        return None, None
    ordered = _order_moves(moves, flips_dict)
    best_move = ordered[0]
    best_value = -float('inf')
    alpha = -float('inf')
    opp = 1 if me == 0 else 0
    for idx in ordered:
        f = flips_dict[idx]
        bit = 1 << idx
        if me == 0:
            nblack = black | bit | f
            nwhite = white & ~f
        else:
            nwhite = white | bit | f
            nblack = black & ~f
        v = _search(nblack, nwhite, opp, me, depth - 1, alpha, float('inf'), deadline, nodes, memo)
        if v > best_value:
            best_value = v
            best_move = idx
        if best_value > alpha:
            alpha = best_value
    return best_move, best_value


def choose_move(board, to_move, request):
    t0 = time.time()
    try:
        me = 0 if to_move == 'B' else 1
    except Exception:
        me = 0
    request = request or {}
    try:
        budget_ms = int(request.get('time_per_move_ms', 5000) or 5000)
    except Exception:
        budget_ms = 5000
    budget = max(0.35, (budget_ms - 700) / 1000.0)
    deadline = t0 + budget

    try:
        black, white = _parse_board(board)
    except Exception:
        # very defensive fallback; shouldn't happen
        moves_empty_square_name(board)
        return "d3"

    empty_mask = FULL & ~black & ~white
    if not empty_mask:
        # no empty squares; game over (should not happen)
        return _SQUARE_NAMES[0]

    empties = empty_mask.bit_count()
    # Whole-game-to-terminal search for very short endgames
    max_depth = min(20, empties) if empties <= 8 else 12

    nodes = [0]
    memo = {}

    moves, flips_dict = _legal_moves_mask(black, white, me)
    if not moves:
        # should not happen (game master only calls when we can move)
        # return the first empty square as a last resort
        lsb = empty_mask & -empty_mask
        idx = lsb.bit_length() - 1
        return _SQUARE_NAMES[idx]

    ordered = _order_moves(moves, flips_dict)
    best_move = ordered[0]

    for depth in range(1, max_depth + 1):
        if time.time() > deadline:
            break
        nodes[0] = 0
        try:
            best_move_depth, _ = _root_search(black, white, me, depth, deadline, nodes, memo)
            if best_move_depth is not None:
                best_move = best_move_depth
        except _TimeUp:
            break
        except Exception:
            break

    return _SQUARE_NAMES[best_move]


def moves_empty_square_name(board):
    for r in range(8):
        for c in range(8):
            if board[r][c] == '.':
                return "abcdefgh"[c] + str(r + 1)
    return "d3"


def legal_moves(board, color):
    """Helper used by the spec's checks: list of square names that are legal."""
    black, white = _parse_board(board)
    me = 0 if color == 'B' else 1
    moves, _ = _legal_moves_mask(black, white, me)
    out = []
    e = moves
    while e:
        lsb = e & -e
        idx = lsb.bit_length() - 1
        e ^= lsb
        out.append(_SQUARE_NAMES[idx])
    return out


# ---------------------------------------------------------------------------
# HTTP plumbing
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
