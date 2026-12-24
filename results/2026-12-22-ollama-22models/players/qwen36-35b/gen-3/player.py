"""Othello player: alpha-beta search with strong evaluation.

Standard library only, Python 3.12+.
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAYER_NAME = "QwenOthello"
PLAYER_VERSION = "1.0"
AUTHOR_MODEL = "qwen3.6:35b-ctx256k"

D8 = ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1))
CORNERS_IDX = (0, 7, 56, 63)

# Classic positional weights
W = [
    120,-20, 20,  5,  5, 20,-20,120,
    -20,-40, -5, -5, -5, -5,-40,-20,
     20, -5, 15,  3,  3, 15, -5, 20,
      5, -5,  3,  3,  3,  3, -5,  5,
      5, -5,  3,  3,  3,  3, -5,  5,
     20, -5, 15,  3,  3, 15, -5, 20,
    -20,-40, -5, -5, -5, -5,-40,-20,
    120,-20, 20,  5,  5, 20,-20,120,
]

# X-squares (adjacent to corners) — dangerous penalty
X_SQUARES = set()
for cr, cc in ((0,0),(0,7),(7,0),(7,7)):
    for dr, dc in D8:
        nr, nc = cr+dr, cc+dc
        if 0 <= nr < 8 and 0 <= nc < 8:
            X_SQUARES.add(nr*8+nc)


def _parse(board):
    b = [0]*64
    for r in range(8):
        base = r*8; row = board[r]
        for c in range(8):
            ch = row[c]
            if ch == 'B': b[base+c] = 1
            elif ch == 'W': b[base+c] = 2
    return b


def _count_discs(b, val):
    s = 0
    for i in range(64):
        if b[i] == val: s += 1
    return s


def _rough_mobility(b, color, opp):
    """Quick mobility estimate by counting bordering empty squares.
    Much faster than full legal move gen."""
    count = 0
    for sq in range(64):
        if b[sq] == color:
            r2, c2 = divmod(sq, 8)
            for d in range(8):
                nr = r2 + D8[d][0]
                nc = c2 + D8[d][1]
                if 0 <= nr < 8 and 0 <= nc < 8 and b[nr*8+nc] == 0:
                    count += 1
    return count


def _evaluate(b, color, opp):
    ps = mc = tc = 0
    my_c = his_c = 0
    for i in range(64):
        v = b[i]
        if v == color:   ps += W[i]; mc += 1
        elif v == opp:   ps -= W[i]; tc += 1
        if i in CORNERS_IDX:
            if v == color: my_c += 1
            elif v == opp: his_c += 1

    total = mc + tc
    if total > 58:
        return (mc - tc) * 70 + ps * 0.2
    elif total < 6:
        return ps * 1.5 + (my_c - his_c) * 40
    else:
        return ps + (my_c - his_c) * 40


def _gen_moves(b, color, opp):
    moves = []
    for r in range(8):
        for c in range(8):
            sq = r*8+c
            if b[sq]: continue
            has_adj_opp = False
            for d in range(8):
                nr = r + D8[d][0]
                nc = c + D8[d][1]
                if 0 <= nr < 8 and 0 <= nc < 8 and b[nr*8+nc] == opp:
                    has_adj_opp = True; break
            if not has_adj_opp: continue

            fl_all = []
            for d in range(8):
                dr, dc = D8[d]
                cr, cc = r+dr, c+dc
                found_line = False
                while 0 <= cr < 8 and 0 <= cc < 8:
                    if b[cr*8+cc] != opp: break
                    found_line = True; cr += dr; cc += dc
                if found_line and 0 <= cr < 8 and 0 <= cc < 8 and b[cr*8+cc] == color:
                    cr2, cc2 = r+dr, c+dc
                    while b[cr2*8+cc2] == opp:
                        fl_all.append(cr2*8+cc2); cr2 += dr; cc2 += dc

            if fl_all:
                sc = W[sq]*2 + len(fl_all)*3
                if sq in CORNERS_IDX: sc += 500
                moves.append((sq, fl_all, sc))
    return moves


def choose_move(board, to_move, request):
    b = _parse(board)
    color_val = 1 if to_move == 'B' else 2
    opp_val   = 2 if to_move == 'B' else 1

    budget = (request.get("time_per_move_ms", 5000) - 200) / 1000.0
    t0 = time.time()

    legal = _gen_moves(b, color_val, opp_val)
    if not legal:
        return "pass"

    legal_sorted = sorted(legal, key=lambda x: x[2], reverse=True)

    my_cnt = _count_discs(b, color_val)
    his_cnt = _count_discs(b, opp_val)
    total_discs = my_cnt + his_cnt

    if total_discs < 10:
        max_depth = 7
    elif total_discs < 20:
        max_depth = 5
    else:
        max_depth = 4

    best_sq = legal[0][0]

    def _ab(depth, alpha, beta, cur):
        if depth <= 0:
            return _evaluate(b, color_val, opp_val)

        mvs = []
        opp_v = 3 - cur

        for r in range(8):
            for c in range(8):
                sq = r*8+c
                if b[sq]: continue
                has_adj_opp = False
                for d in range(8):
                    nr = r + D8[d][0]
                    nc = c + D8[d][1]
                    if 0 <= nr < 8 and 0 <= nc < 8 and b[nr*8+nc] == opp_v:
                        has_adj_opp = True; break
                if not has_adj_opp: continue

                fl_all = []
                for d in range(8):
                    dr, dc = D8[d]
                    cr, cc = r+dr, c+dc
                    found_line = False
                    while 0 <= cr < 8 and 0 <= cc < 8:
                        if b[cr*8+cc] != opp_v: break
                        found_line = True; cr += dr; cc += dc
                    if found_line and 0 <= cr < 8 and 0 <= cc < 8 and b[cr*8+cc] == cur:
                        cr2, cc2 = r+dr, c+dc
                        while b[cr2*8+cc2] == opp_v:
                            fl_all.append(cr2*8+cc2); cr2 += dr; cc2 += dc

                if fl_all:
                    mvs.append((sq, fl_all))

        if not mvs:
            can_opp = False
            for sq in range(64):
                if b[sq]: continue
                r2, c2 = divmod(sq, 8)
                for d in range(8):
                    nr = r2 + D8[d][0]
                    nc = c2 + D8[d][1]
                    if 0 <= nr < 8 and 0 <= nc < 8 and b[nr*8+nc] == cur:
                        cr, cc = nr + D8[d][0], nc + D8[d][1]
                        found_line = False
                        while 0 <= cr < 8 and 0 <= cc < 8:
                            if b[cr*8+cc] != cur: break
                            found_line = True; cr += D8[d][0]; cc += D8[d][1]
                        if found_line and 0 <= cr < 8 and 0 <= cc < 8 and b[cr*8+cc] == opp_v:
                            can_opp = True; break
                if can_opp: break
            if not can_opp:
                return _evaluate(b, color_val, opp_val)
            return _ab(depth-1, beta, alpha, 3-cur)

        mvs.sort(key=lambda x: W[x[0]], reverse=True)

        if cur == color_val:
            best = float('-inf')
            for sq, fl in mvs:
                b[sq] = cur
                for fi in fl: b[fi] = cur
                val = _ab(depth-1, alpha, beta, 3-cur)
                for fi in fl: b[fi] = opp_v
                b[sq] = 0
                if val > best: best = val
                alpha = max(alpha, val)
                if alpha >= beta: break
            return best
        else:
            best = float('inf')
            for sq, fl in mvs:
                b[sq] = cur
                for fi in fl: b[fi] = cur
                val = _ab(depth-1, alpha, beta, color_val)
                for fi in fl: b[fi] = opp_v
                b[sq] = 0
                if val < best: best = val
                beta = min(beta, val)
                if alpha >= beta: break
            return best

    alpha_global = float('-inf')

    for depth in range(1, max_depth + 1):
        t_left = budget - (time.time() - t0)
        if t_left < 0.15: break

        alpha = float('-inf'); beta = float('inf')
        best_for_depth = legal_sorted[0][0]

        for sq, fl, sc in legal_sorted:
            b[sq] = color_val
            for fi in fl: b[fi] = color_val

            val = _ab(depth, alpha, beta, opp_val)

            for fi in fl: b[fi] = 3 - color_val
            b[sq] = 0

            if val > alpha:
                best_for_depth = sq
            alpha = max(alpha, val)

        best_sq = best_for_depth
        alpha_global = max(alpha_global, alpha)

    return "abcdefgh"[best_sq % 8] + str(best_sq // 8 + 1)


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
