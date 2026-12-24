"""Antigravity reference Othello player.

A strong, pure-Python bitboard engine designed for the Othello LLM Arena:
  * Kogge-Stone parallel bitboard move generation and trimmed-ray flip lookup
  * Phase-dependent evaluation combining precomputed 3^8 edge patterns and
    3^8 main-diagonal patterns, corner threats, provable disc stability,
    concave & safe mobility, frontier discs, potential mobility, interior
    weights, and late-midgame parity
  * Iterative-deepening Principal Variation Search (PVS) with aspiration
    windows, conservative ProbCut on zero-window nodes, transposition table,
    killer/history/mobility move ordering
  * Exact endgame solver (WLD zero-window + exact disc-difference) with
    specialized 1..4-empty solvers, provable stability cutoffs, and
    fastest-first + parity move ordering
  * Strict, predictive wall-clock time management so it respects any per-move
    time limit across different hardware speeds with zero external dependencies
"""

from __future__ import annotations

import math
import time
from typing import Any

from ..engine import Position, square_name
from .base import LocalPlayer

# ---------------------------------------------------------------------------
# Bitboard constants & precomputed tables
# ---------------------------------------------------------------------------
FULL = 0xFFFFFFFFFFFFFFFF
FILE_A = 0x0101010101010101
FILE_H = 0x8080808080808080
NOT_A = FULL ^ FILE_A
NOT_H = FULL ^ FILE_H
NOT_AH = 0x7E7E7E7E7E7E7E7E

RANK_1 = 0x00000000000000FF
RANK_8 = 0xFF00000000000000
BORDER_TB = RANK_1 | RANK_8
BORDER_LR = FILE_A | FILE_H
BORDER_ALL = BORDER_TB | BORDER_LR

CORNERS = 0x8100000000000081  # a1 (0), h1 (7), a8 (56), h8 (63)
COL_MAGIC = 0x0102040810204080
DIAG_MAIN = 0x8040201008040201  # a1, b2, ..., h8
DIAG_ANTI = 0x0102040810204080  # a8, b7, ..., h1

# Corner info: (corner_bit, x_bit, c1_bit, c2_bit)
CORNER_INFO = (
    (1 << 0, 1 << 9, 1 << 1, 1 << 8),      # a1: X=b2, C=b1, a2
    (1 << 7, 1 << 14, 1 << 6, 1 << 15),    # h1: X=g2, C=g1, h2
    (1 << 56, 1 << 49, 1 << 48, 1 << 57),  # a8: X=b7, C=a7, b8
    (1 << 63, 1 << 54, 1 << 55, 1 << 62),  # h8: X=g7, C=h7, g8
)

# Dangerous C/X mask indexed by 4-bit corner-occupancy mask.
DANGEROUS_CX: tuple[int, ...] = tuple(
    sum(
        (x_bit | c1_bit | c2_bit)
        for i, (_, x_bit, c1_bit, c2_bit) in enumerate(CORNER_INFO)
        if not ((occ >> i) & 1)
    )
    for occ in range(16)
)

# 8-neighbor bitmask per square (for fast isolated-hole detection in endgame).
_neighbors: list[int] = []
for _sq in range(64):
    _r, _c = divmod(_sq, 8)
    _nb = 0
    for _dr in (-1, 0, 1):
        for _dc in (-1, 0, 1):
            if _dr == 0 and _dc == 0:
                continue
            _rr, _cc = _r + _dr, _c + _dc
            if 0 <= _rr < 8 and 0 <= _cc < 8:
                _nb |= 1 << (_rr * 8 + _cc)
    _neighbors.append(_nb)
NEIGHBORS: tuple[int, ...] = tuple(_neighbors)

# Quadrant bitmask containing each square (for odd-quadrant parity ordering).
QUADRANTS: tuple[int, ...] = (
    0x000000000F0F0F0F,  # top-left
    0x00000000F0F0F0F0,  # top-right
    0x0F0F0F0F00000000,  # bottom-left
    0xF0F0F0F000000000,  # bottom-right
)
SQ_QUADRANT: tuple[int, ...] = tuple(
    QUADRANTS[(2 if sq >= 32 else 0) + (1 if (sq & 7) >= 4 else 0)] for sq in range(64)
)

# Precomputed trimmed rays (length >= 2) for fast ray-trick flip calculation.
# Each entry is (full_ray_mask, adjacent_neighbor_bit, anchor_mask_without_neighbor).
_pos_rays: list[tuple[tuple[int, int, int], ...]] = []
_neg_rays: list[tuple[tuple[int, int, int], ...]] = []
for _sq in range(64):
    _r, _c = divmod(_sq, 8)
    _p = []
    for _dr, _dc in ((0, 1), (1, 0), (1, -1), (1, 1)):
        _mask = 0
        _cnt = 0
        _rr, _cc = _r + _dr, _c + _dc
        while 0 <= _rr < 8 and 0 <= _cc < 8:
            _mask |= 1 << (_rr * 8 + _cc)
            _cnt += 1
            _rr += _dr
            _cc += _dc
        if _cnt >= 2:
            _nbr = 1 << ((_r + _dr) * 8 + (_c + _dc))
            _p.append((_mask, _nbr, _mask ^ _nbr))
    _pos_rays.append(tuple(_p))

    _n = []
    for _dr, _dc in ((0, -1), (-1, 0), (-1, 1), (-1, -1)):
        _mask = 0
        _cnt = 0
        _rr, _cc = _r + _dr, _c + _dc
        while 0 <= _rr < 8 and 0 <= _cc < 8:
            _mask |= 1 << (_rr * 8 + _cc)
            _cnt += 1
            _rr += _dr
            _cc += _dc
        if _cnt >= 2:
            _nbr = 1 << ((_r + _dr) * 8 + (_c + _dc))
            _n.append((_mask, _nbr, _mask ^ _nbr))
    _neg_rays.append(tuple(_n))

POS_RAYS: tuple[tuple[tuple[int, int, int], ...], ...] = tuple(_pos_rays)
NEG_RAYS: tuple[tuple[tuple[int, int, int], ...], ...] = tuple(_neg_rays)

# Base-3 encoding table for 8-bit masks -> 0..6560 (bit i contributes 3**i).
BASE3: tuple[int, ...] = tuple(
    sum(3**i for i in range(8) if (b >> i) & 1) for b in range(256)
)


def _score_edge_for_player(cells: tuple[int, ...], p: int) -> int:
    """Analytical score of an 8-square edge from player ``p``'s perspective."""
    opp = 3 - p
    score = 0

    # 1. Edge stability: full edge or contiguous run anchored on own corner.
    if 0 not in cells:
        score += 24 * sum(1 for x in cells if x == p)
    else:
        if cells[0] == p:
            i = 1
            while i < 7 and cells[i] == p:
                score += 26
                i += 1
        if cells[7] == p:
            i = 6
            while i > 0 and cells[i] == p:
                score += 26
                i -= 1

    # 2. C-squares when adjacent corner is empty.
    both_empty = cells[0] == 0 and cells[7] == 0
    if both_empty and cells[1] == p and cells[2] == p and cells[3] == p and cells[4] == p and cells[5] == p and cells[6] == p:
        # Balanced 6-disc edge (.PPPPPP.): solid structure
        score += 36
    else:
        if cells[0] == 0 and cells[1] == p:
            if cells[2] == opp:
                score -= 74
            elif both_empty and cells[2] == p and cells[3] == p and cells[4] == p and cells[5] == p and cells[6] == 0:
                score -= 50  # 5-disc wing
            elif cells[2] == 0:
                score -= 64  # isolated C-square
            else:
                score -= 42  # unbalanced edge block

        if cells[7] == 0 and cells[6] == p:
            if cells[5] == opp:
                score -= 74
            elif both_empty and cells[5] == p and cells[4] == p and cells[3] == p and cells[2] == p and cells[1] == 0:
                score -= 50
            elif cells[5] == 0:
                score -= 64
            else:
                score -= 42

    # 3. A-squares (2, 5) and B-squares (3, 4)
    if cells[2] == p:
        score += 14 if cells[0] == 0 else 8
    if cells[5] == p:
        score += 14 if cells[7] == 0 else 8
    if cells[3] == p:
        score += 7
    if cells[4] == p:
        score += 7

    # Balanced 4-disc center edge (..PPPP..)
    if both_empty and cells[1] == 0 and cells[6] == 0 and cells[2] == p and cells[3] == p and cells[4] == p and cells[5] == p:
        score += 22

    # 4. Wedges: 1 or 2 discs of p strictly bracketed by opp inside the edge.
    for i in range(1, 7):
        if cells[i] == p and cells[i - 1] == opp:
            if i + 1 < 8 and cells[i + 1] == opp:
                score += 35
            elif i + 2 < 8 and cells[i + 1] == p and cells[i + 2] == opp:
                score += 24

    return score


def _score_diag_for_player(cells: tuple[int, ...], p: int) -> int:
    """Analytical score of an 8-square main diagonal (corner, X, c3..f6, X, corner).

    Captures context-aware X-square safety: owning an X-square next to an empty
    corner is catastrophic if the opponent anchors the diagonal, dangerous if
    isolated, and far less risky when ``p`` controls the full diagonal.
    """
    opp = 3 - p
    score = 0

    # Left end: corner=0, X=1, ray=2..7
    if cells[0] == p:
        if cells[1] == p:
            score += 24
            if cells[2] == p:
                score += 10
    elif cells[0] == 0:
        if cells[1] == p:
            # Scan along diagonal from index 2 to see if opp brackets it!
            i = 2
            while i < 8 and cells[i] == p:
                i += 1
            if i < 8 and cells[i] == opp:
                # Opponent immediately threatens to flip our X-square and take corner 0!
                score -= 130
            elif i == 2:
                # Isolated X-square (index 2 empty)
                score -= 92
            elif i < 8:
                # Run of p ends in empty square
                score -= 68
            else:
                # Entire diagonal 1..7 controlled by p!
                score -= 22
    else:
        # Opponent owns corner 0: X-square is no longer giving away the corner
        if cells[1] == p:
            score -= 6

    # Right end: corner=7, X=6, ray=5..0
    if cells[7] == p:
        if cells[6] == p:
            score += 24
            if cells[5] == p:
                score += 10
    elif cells[7] == 0:
        if cells[6] == p:
            i = 5
            while i >= 0 and cells[i] == p:
                i -= 1
            if i >= 0 and cells[i] == opp:
                score -= 130
            elif i == 5:
                score -= 92
            elif i >= 0:
                score -= 68
            else:
                score -= 22
    else:
        if cells[6] == p:
            score -= 6

    return score


def _build_pattern_tables() -> tuple[tuple[int, ...], tuple[int, ...]]:
    edge_t = [0] * 6561
    diag_t = [0] * 6561
    for idx in range(6561):
        x = idx
        cells = [0] * 8
        for i in range(8):
            cells[i] = x % 3
            x //= 3
        ct = tuple(cells)
        edge_t[idx] = _score_edge_for_player(ct, 1) - _score_edge_for_player(ct, 2)
        diag_t[idx] = _score_diag_for_player(ct, 1) - _score_diag_for_player(ct, 2)
    return tuple(edge_t), tuple(diag_t)


EDGE_EVAL, DIAG_EVAL = _build_pattern_tables()

# Interior positional weights (rows 1..6, cols 1..6; edges & X-squares handled via tables).
_INT_R1 = (0, 0, -4, -3, -3, -4, 0, 0)
_INT_R2 = (0, -4, 4, 2, 2, 4, -4, 0)
_INT_R3 = (0, -3, 2, 5, 5, 2, -3, 0)

ROW_W1: tuple[int, ...] = tuple(sum(_INT_R1[c] for c in range(8) if (b >> c) & 1) for b in range(256))
ROW_W2: tuple[int, ...] = tuple(sum(_INT_R2[c] for c in range(8) if (b >> c) & 1) for b in range(256))
ROW_W3: tuple[int, ...] = tuple(sum(_INT_R3[c] for c in range(8) if (b >> c) & 1) for b in range(256))

# Concave mobility curve: low mobility (0..3) is punished sharply; marginal value tapers.
MOB_CURVE: tuple[int, ...] = tuple(
    -75 if m == 0 else int(round(36.0 * math.sqrt(m) - 20.0)) for m in range(65)
)

# Static move-ordering priority table.
MOVE_PRIORITY: tuple[int, ...] = (
    120, -40, 22, 12, 12, 22, -40, 120,
    -40, -60, -4, -2, -2, -4, -60, -40,
     22,  -4, 14,  6,  6, 14,  -4,  22,
     12,  -2,  6,  4,  4,  6,  -2,  12,
     12,  -2,  6,  4,  4,  6,  -2,  12,
     22,  -4, 14,  6,  6, 14,  -4,  22,
    -40, -60, -4, -2, -2, -4, -60, -40,
    120, -40, 22, 12, 12, 22, -40, 120,
)


# Stage-dependent feature multipliers indexed by `empties` (0..64).
# Tuple: (w_mob, w_safe, w_front, w_pot, w_edge, w_diag, w_corner, w_stab, w_int, w_disc, w_par)
def _build_stage_weights() -> tuple[tuple[int, ...], ...]:
    table = []
    for empties in range(65):
        if empties >= 40:
            w_mob = 14
            w_safe = 18
            w_front = 14
            w_pot = 10
            w_edge = 7
            w_diag = 5
            w_corner = 270
            w_stab = 35
            w_int = 8
            w_disc = -5
            w_par = 0
        elif empties >= 20:
            t = (40 - empties) / 20.0
            w_mob = int(round(14 - 2 * t))
            w_safe = int(round(18 - 4 * t))
            w_front = int(round(14 - 5 * t))
            w_pot = int(round(10 - 3 * t))
            w_edge = int(round(7 + 4 * t))
            w_diag = int(round(5 - 1 * t))
            w_corner = int(round(270 + 60 * t))
            w_stab = int(round(35 + 32 * t))
            w_int = int(round(8 - 3 * t))
            w_disc = int(round(-5 + 7 * t))
            w_par = int(round(28 * max(0.0, (28 - empties) / 8.0)))
        else:
            t = (20 - empties) / 20.0
            w_mob = int(round(12 - 7 * t))
            w_safe = int(round(14 - 10 * t))
            w_front = int(round(9 - 6 * t))
            w_pot = int(round(7 - 5 * t))
            w_edge = int(round(11 + 2 * t))
            w_diag = int(round(4 - 2 * t))
            w_corner = int(round(330 - 40 * t))
            w_stab = int(round(67 + 40 * t))
            w_int = int(round(5 - 4 * t))
            w_disc = int(round(2 + 24 * t))
            w_par = int(round(42 + 40 * t))
        table.append((w_mob, w_safe, w_front, w_pot, w_edge, w_diag, w_corner, w_stab, w_int, w_disc, w_par))
    return tuple(table)


STAGE_WEIGHTS: tuple[tuple[int, ...], ...] = _build_stage_weights()

# Score & table constants
WIN_SCORE = 100_000
INF = 1_000_000
TT_EXACT = 0
TT_LOWER = 1
TT_UPPER = 2
MAX_TT_SIZE = 260_000
MAX_ENDGAME_TT_SIZE = 300_000


class _SearchTimeout(Exception):
    """Raised internally to unwind search cleanly when the time limit expires."""


# ---------------------------------------------------------------------------
# Fast bitboard primitives
# ---------------------------------------------------------------------------
def legal_moves_bb(own: int, opp: int, _FULL: int = FULL, _NOT_AH: int = NOT_AH) -> int:
    """Kogge-Stone parallel bitboard legal-move generator."""
    empty = _FULL ^ (own | opp)
    m = opp & _NOT_AH

    # East (+1)
    t = m & (own << 1)
    t |= m & (t << 1)
    m2 = m & (m << 1)
    t |= m2 & (t << 2)
    t |= m2 & (t << 2)
    moves = t << 1

    # West (-1)
    t = m & (own >> 1)
    t |= m & (t >> 1)
    m2 = m & (m >> 1)
    t |= m2 & (t >> 2)
    t |= m2 & (t >> 2)
    moves |= t >> 1

    # South (+8)
    t = opp & (own << 8)
    t |= opp & (t << 8)
    m2 = opp & (opp << 8)
    t |= m2 & (t << 16)
    t |= m2 & (t << 16)
    moves |= t << 8

    # North (-8)
    t = opp & (own >> 8)
    t |= opp & (t >> 8)
    m2 = opp & (opp >> 8)
    t |= m2 & (t >> 16)
    t |= m2 & (t >> 16)
    moves |= t >> 8

    # South-West (+7)
    t = m & (own << 7)
    t |= m & (t << 7)
    m2 = m & (m << 7)
    t |= m2 & (t << 14)
    t |= m2 & (t << 14)
    moves |= t << 7

    # North-East (-7)
    t = m & (own >> 7)
    t |= m & (t >> 7)
    m2 = m & (m >> 7)
    t |= m2 & (t >> 14)
    t |= m2 & (t >> 14)
    moves |= t >> 7

    # South-East (+9)
    t = m & (own << 9)
    t |= m & (t << 9)
    m2 = m & (m << 9)
    t |= m2 & (t << 18)
    t |= m2 & (t << 18)
    moves |= t << 9

    # North-West (-9)
    t = m & (own >> 9)
    t |= m & (t >> 9)
    m2 = m & (m >> 9)
    t |= m2 & (t >> 18)
    t |= m2 & (t >> 18)
    moves |= t >> 9

    return moves & empty


def flips_bb(own: int, opp: int, sq: int) -> int:
    """Fast trimmed-ray bitboard flip calculation for playing ``own`` at ``sq``."""
    not_opp = ~opp
    flipped = 0
    for ray, nbr, anchor_mask in POS_RAYS[sq]:
        if (nbr & opp) and (anchor_mask & own):
            b = ray & not_opp
            lsb = b & -b
            if lsb & own:
                flipped |= ray & (lsb - 1)
    for ray, nbr, anchor_mask in NEG_RAYS[sq]:
        if (nbr & opp) and (anchor_mask & own):
            b = ray & not_opp
            msb = 1 << (b.bit_length() - 1)
            if msb & own:
                flipped |= ray & -(msb << 1)
    return flipped


def _stable_count(p: int, all_occ: int) -> int:
    """Count provably stable discs of ``p`` propagated from corners & full edges."""
    s = p & CORNERS
    if (all_occ & RANK_1) == RANK_1:
        s |= p & RANK_1
    if (all_occ & RANK_8) == RANK_8:
        s |= p & RANK_8
    if (all_occ & FILE_A) == FILE_A:
        s |= p & FILE_A
    if (all_occ & FILE_H) == FILE_H:
        s |= p & FILE_H
    if not s:
        return 0
    while True:
        h = BORDER_LR | ((s << 1) & NOT_A) | ((s >> 1) & NOT_H)
        v = BORDER_TB | ((s << 8) & FULL) | (s >> 8)
        d1 = BORDER_ALL | ((s << 9) & NOT_A) | ((s >> 9) & NOT_H)
        d2 = BORDER_ALL | ((s << 7) & NOT_H) | ((s >> 7) & NOT_A)
        nxt = s | (p & h & v & d1 & d2)
        if nxt == s:
            return s.bit_count()
        s = nxt


# ---------------------------------------------------------------------------
# Static evaluation function
# ---------------------------------------------------------------------------
def evaluate(own: int, opp: int, own_moves: int) -> int:
    """Evaluate position from ``own``'s perspective (``own_moves`` precomputed)."""
    opp_moves = legal_moves_bb(opp, own)
    if not own_moves and not opp_moves:
        diff = own.bit_count() - opp.bit_count()
        if diff > 0:
            return WIN_SCORE + diff * 100
        if diff < 0:
            return -WIN_SCORE + diff * 100
        return 0

    all_occ = own | opp
    empty = FULL ^ all_occ
    empties = empty.bit_count()
    w_mob, w_safe, w_front, w_pot, w_edge, w_diag, w_corner, w_stab, w_int, w_disc, w_par = STAGE_WEIGHTS[empties]

    # 1. Corners + immediate corner threats + corner occupancy mask (fast-skipped if no corner involved)
    corner_score = 0
    c_occ_idx = 0
    if (all_occ | own_moves | opp_moves) & CORNERS:
        if own & 1:
            corner_score += w_corner; c_occ_idx |= 1
        elif opp & 1:
            corner_score -= w_corner; c_occ_idx |= 1
        else:
            if own_moves & 1: corner_score += w_corner >> 2
            if opp_moves & 1: corner_score -= (w_corner * 3) >> 4

        if own & 128:
            corner_score += w_corner; c_occ_idx |= 2
        elif opp & 128:
            corner_score -= w_corner; c_occ_idx |= 2
        else:
            if own_moves & 128: corner_score += w_corner >> 2
            if opp_moves & 128: corner_score -= (w_corner * 3) >> 4

        if own & 0x0100000000000000:
            corner_score += w_corner; c_occ_idx |= 4
        elif opp & 0x0100000000000000:
            corner_score -= w_corner; c_occ_idx |= 4
        else:
            if own_moves & 0x0100000000000000: corner_score += w_corner >> 2
            if opp_moves & 0x0100000000000000: corner_score -= (w_corner * 3) >> 4

        if own & 0x8000000000000000:
            corner_score += w_corner; c_occ_idx |= 8
        elif opp & 0x8000000000000000:
            corner_score -= w_corner; c_occ_idx |= 8
        else:
            if own_moves & 0x8000000000000000: corner_score += w_corner >> 2
            if opp_moves & 0x8000000000000000: corner_score -= (w_corner * 3) >> 4

    # 2. Concave mobility + safe mobility (excluding dangerous C/X squares)
    mob_score = w_mob * (MOB_CURVE[own_moves.bit_count()] - MOB_CURVE[opp_moves.bit_count()])
    danger = DANGEROUS_CX[c_occ_idx]
    mob_score += w_safe * ((own_moves & ~danger).bit_count() - (opp_moves & ~danger).bit_count())

    # 3. Frontier discs + potential mobility (empty squares adjacent to opponent discs)
    e_dil = empty | ((empty << 1) & NOT_A) | ((empty >> 1) & NOT_H)
    empty_adj = e_dil | ((e_dil << 8) & FULL) | (e_dil >> 8)
    front_score = w_front * ((opp & empty_adj).bit_count() - (own & empty_adj).bit_count())

    if w_pot:
        p_dil = opp | ((opp << 1) & NOT_A) | ((opp >> 1) & NOT_H)
        opp_adj = p_dil | ((p_dil << 8) & FULL) | (p_dil >> 8)
        o_dil = own | ((own << 1) & NOT_A) | ((own >> 1) & NOT_H)
        own_adj = o_dil | ((o_dil << 8) & FULL) | (o_dil >> 8)
        pot_score = w_pot * ((empty & opp_adj).bit_count() - (empty & own_adj).bit_count())
    else:
        pot_score = 0

    # 4. Precomputed 3^8 edge patterns (4 edges) + 3^8 main diagonal patterns (2 diagonals)
    b3 = BASE3
    ev = EDGE_EVAL
    edge_raw = (
        ev[b3[own & 0xFF] + (b3[opp & 0xFF] << 1)]
        + ev[b3[own >> 56] + (b3[opp >> 56] << 1)]
        + ev[b3[(((own & FILE_A) * COL_MAGIC) >> 56) & 0xFF] + (b3[(((opp & FILE_A) * COL_MAGIC) >> 56) & 0xFF] << 1)]
        + ev[b3[((((own >> 7) & FILE_A) * COL_MAGIC) >> 56) & 0xFF] + (b3[((((opp >> 7) & FILE_A) * COL_MAGIC) >> 56) & 0xFF] << 1)]
    )
    edge_score = (w_edge * edge_raw) >> 2

    dv = DIAG_EVAL
    diag_raw = (
        dv[b3[(((own & DIAG_MAIN) * FILE_A) >> 56) & 0xFF] + (b3[(((opp & DIAG_MAIN) * FILE_A) >> 56) & 0xFF] << 1)]
        + dv[b3[(((own & DIAG_ANTI) * FILE_A) >> 56) & 0xFF] + (b3[(((opp & DIAG_ANTI) * FILE_A) >> 56) & 0xFF] << 1)]
    )
    diag_score = (w_diag * diag_raw) >> 2

    # 5. Provable stability (fast-skipped when no corner or full edge exists)
    stab_score = 0
    if c_occ_idx or (all_occ & RANK_1) == RANK_1 or (all_occ & RANK_8) == RANK_8 or (all_occ & FILE_A) == FILE_A or (all_occ & FILE_H) == FILE_H:
        stab_score = w_stab * (_stable_count(own, all_occ) - _stable_count(opp, all_occ))

    # 6. Interior positional weights
    int_diff = (
        ROW_W1[(own >> 8) & 0xFF] + ROW_W1[(own >> 48) & 0xFF]
        + ROW_W2[(own >> 16) & 0xFF] + ROW_W2[(own >> 40) & 0xFF]
        + ROW_W3[(own >> 24) & 0xFF] + ROW_W3[(own >> 32) & 0xFF]
        - ROW_W1[(opp >> 8) & 0xFF] - ROW_W1[(opp >> 48) & 0xFF]
        - ROW_W2[(opp >> 16) & 0xFF] - ROW_W2[(opp >> 40) & 0xFF]
        - ROW_W3[(opp >> 24) & 0xFF] - ROW_W3[(opp >> 32) & 0xFF]
    )
    int_score = w_int * int_diff

    # 7. Disc count
    disc_score = w_disc * (own.bit_count() - opp.bit_count()) if w_disc else 0

    # 8. Parity in late midgame
    par_score = (w_par if (empties & 1) else -w_par) if w_par else 0

    return corner_score + mob_score + front_score + pot_score + edge_score + diag_score + stab_score + int_score + disc_score + par_score


# ---------------------------------------------------------------------------
# Search engine (Midgame PVS + ProbCut + Exact Endgame Solver)
# ---------------------------------------------------------------------------
class _SearchEngine:
    """Per-move search state (fresh per call so AntigravityPlayer is stateless)."""

    __slots__ = (
        "deadline",
        "nodes",
        "tt",
        "endgame_tt",
        "killers",
        "history",
        "probcut_margin",
    )

    def __init__(self, deadline: float, probcut_margin: int = 580):
        self.deadline = deadline
        self.nodes = 0
        self.tt: dict[tuple[int, int], tuple[int, int, int, int]] = {}
        self.endgame_tt: dict[tuple[int, int], tuple[int, int, int]] = {}
        self.killers: list[list[int]] = [[-1, -1] for _ in range(64)]
        self.history: list[int] = [0] * 64
        self.probcut_margin = probcut_margin

    # ---- Exact Endgame Solver (returns exact disc diff in [-64, +64]) ----
    def _endgame_last1(self, own: int, opp: int, sq: int) -> int:
        self.nodes += 1
        flips = flips_bb(own, opp, sq)
        if flips:
            return 2 * (own.bit_count() + flips.bit_count() + 1) - 64
        opp_flips = flips_bb(opp, own, sq)
        if opp_flips:
            return 2 * (own.bit_count() - opp_flips.bit_count()) - 64
        return own.bit_count() - opp.bit_count()

    def _endgame_last2(self, own: int, opp: int, sq1: int, sq2: int, alpha: int, beta: int, passed: bool) -> int:
        self.nodes += 1
        best = -65
        moved = False

        f1 = flips_bb(own, opp, sq1)
        if f1:
            moved = True
            score = -self._endgame_last1(opp ^ f1, own | f1 | (1 << sq1), sq2)
            if score >= beta:
                return score
            best = score
            if score > alpha:
                alpha = score

        f2 = flips_bb(own, opp, sq2)
        if f2:
            moved = True
            score = -self._endgame_last1(opp ^ f2, own | f2 | (1 << sq2), sq1)
            if score > best:
                best = score
            return best

        if moved:
            return best
        if passed:
            return own.bit_count() - opp.bit_count()
        return -self._endgame_last2(opp, own, sq1, sq2, -beta, -alpha, True)

    def _endgame_last3(self, own: int, opp: int, sq1: int, sq2: int, sq3: int, alpha: int, beta: int, passed: bool) -> int:
        self.nodes += 1
        best = -65
        moved = False

        f1 = flips_bb(own, opp, sq1)
        if f1:
            moved = True
            score = -self._endgame_last2(opp ^ f1, own | f1 | (1 << sq1), sq2, sq3, -beta, -alpha, False)
            if score >= beta:
                return score
            best = score
            if score > alpha:
                alpha = score

        f2 = flips_bb(own, opp, sq2)
        if f2:
            moved = True
            score = -self._endgame_last2(opp ^ f2, own | f2 | (1 << sq2), sq1, sq3, -beta, -alpha, False)
            if score >= beta:
                return score
            if score > best:
                best = score
                if score > alpha:
                    alpha = score

        f3 = flips_bb(own, opp, sq3)
        if f3:
            moved = True
            score = -self._endgame_last2(opp ^ f3, own | f3 | (1 << sq3), sq1, sq2, -beta, -alpha, False)
            if score > best:
                best = score
            return best

        if moved:
            return best
        if passed:
            return own.bit_count() - opp.bit_count()
        return -self._endgame_last3(opp, own, sq1, sq2, sq3, -beta, -alpha, True)

    def _endgame_last4(
        self, own: int, opp: int, sq1: int, sq2: int, sq3: int, sq4: int, alpha: int, beta: int, passed: bool
    ) -> int:
        self.nodes += 1
        if (self.nodes & 255) == 0 and time.perf_counter() >= self.deadline:
            raise _SearchTimeout
        best = -65
        moved = False

        f1 = flips_bb(own, opp, sq1)
        if f1:
            moved = True
            score = -self._endgame_last3(opp ^ f1, own | f1 | (1 << sq1), sq2, sq3, sq4, -beta, -alpha, False)
            if score >= beta:
                return score
            best = score
            if score > alpha:
                alpha = score

        f2 = flips_bb(own, opp, sq2)
        if f2:
            moved = True
            score = -self._endgame_last3(opp ^ f2, own | f2 | (1 << sq2), sq1, sq3, sq4, -beta, -alpha, False)
            if score >= beta:
                return score
            if score > best:
                best = score
                if score > alpha:
                    alpha = score

        f3 = flips_bb(own, opp, sq3)
        if f3:
            moved = True
            score = -self._endgame_last3(opp ^ f3, own | f3 | (1 << sq3), sq1, sq2, sq4, -beta, -alpha, False)
            if score >= beta:
                return score
            if score > best:
                best = score
                if score > alpha:
                    alpha = score

        f4 = flips_bb(own, opp, sq4)
        if f4:
            moved = True
            score = -self._endgame_last3(opp ^ f4, own | f4 | (1 << sq4), sq1, sq2, sq3, -beta, -alpha, False)
            if score > best:
                best = score
            return best

        if moved:
            return best
        if passed:
            return own.bit_count() - opp.bit_count()
        return -self._endgame_last4(opp, own, sq1, sq2, sq3, sq4, -beta, -alpha, True)

    def _endgame_search(self, own: int, opp: int, empties: int, alpha: int, beta: int, passed: bool) -> int:
        """Exact alpha-beta endgame solver returning final disc diff (own - opp)."""
        self.nodes += 1
        if (self.nodes & 255) == 0 and time.perf_counter() >= self.deadline:
            raise _SearchTimeout

        if empties == 0:
            return own.bit_count() - opp.bit_count()

        if empties <= 4:
            empty_bb = FULL ^ (own | opp)
            b1 = empty_bb & -empty_bb
            sq1 = b1.bit_length() - 1
            if empties == 1:
                return self._endgame_last1(own, opp, sq1)
            empty_bb ^= b1
            b2 = empty_bb & -empty_bb
            sq2 = b2.bit_length() - 1
            if empties == 2:
                return self._endgame_last2(own, opp, sq1, sq2, alpha, beta, passed)
            empty_bb ^= b2
            b3 = empty_bb & -empty_bb
            sq3 = b3.bit_length() - 1
            if empties == 3:
                return self._endgame_last3(own, opp, sq1, sq2, sq3, alpha, beta, passed)
            sq4 = (empty_bb ^ b3).bit_length() - 1
            return self._endgame_last4(own, opp, sq1, sq2, sq3, sq4, alpha, beta, passed)

        # Exact provable stability cutoffs (zero-cost guarded by raw disc count & corners)
        all_occ = own | opp
        if all_occ & CORNERS:
            if 64 - (opp.bit_count() << 1) <= alpha:
                ub = 64 - (_stable_count(opp, all_occ) << 1)
                if ub <= alpha:
                    return ub
            if (own.bit_count() << 1) - 64 >= beta:
                lb = (_stable_count(own, all_occ) << 1) - 64
                if lb >= beta:
                    return lb

        # Probe endgame TT
        use_tt = empties >= 5
        tt_move = -1
        orig_alpha = alpha
        key = (own, opp)
        if use_tt:
            entry = self.endgame_tt.get(key)
            if entry is not None:
                flag, val, tt_move = entry
                if flag == TT_EXACT:
                    return val
                if flag == TT_LOWER:
                    if val >= beta:
                        return val
                    if val > alpha:
                        alpha = val
                else:
                    if val <= alpha:
                        return val
                    if val < beta:
                        beta = val

        moves = legal_moves_bb(own, opp)
        if not moves:
            if passed:
                return own.bit_count() - opp.bit_count()
            return -self._endgame_search(opp, own, empties, -beta, -alpha, True)

        best_score = -65
        best_move = -1

        # 1. Try TT move first
        if tt_move >= 0 and ((moves >> tt_move) & 1):
            flips = flips_bb(own, opp, tt_move)
            score = -self._endgame_search(
                opp ^ flips, own | flips | (1 << tt_move), empties - 1, -beta, -alpha, False
            )
            if score >= beta:
                if use_tt and len(self.endgame_tt) < MAX_ENDGAME_TT_SIZE:
                    self.endgame_tt[key] = (TT_LOWER, score, tt_move)
                return score
            best_score = score
            best_move = tt_move
            if score > alpha:
                alpha = score
            moves ^= 1 << tt_move
            if not moves:
                if use_tt and len(self.endgame_tt) < MAX_ENDGAME_TT_SIZE:
                    flag = TT_EXACT if best_score > orig_alpha else TT_UPPER
                    self.endgame_tt[key] = (flag, best_score, best_move)
                return best_score

        # 2. Order remaining moves: Fastest-First + local parity for empties >= 6
        if empties >= 6 and (moves & (moves - 1)):
            empty_bb = FULL ^ all_occ
            scored: list[tuple[int, int, int, int]] = []
            m_iter = moves
            while m_iter:
                lsb = m_iter & -m_iter
                sq = lsb.bit_length() - 1
                m_iter ^= lsb
                flips = flips_bb(own, opp, sq)
                n_own = opp ^ flips
                n_opp = own | flips | lsb
                opp_mob = legal_moves_bb(n_own, n_opp).bit_count()
                # Parity bonuses: isolated 1-empty hole or odd-empty quadrant
                par_bonus = 0
                if (empty_bb & NEIGHBORS[sq]) == 0:
                    par_bonus = 220
                elif (empty_bb & SQ_QUADRANT[sq]).bit_count() & 1:
                    par_bonus = 90
                order_key = (opp_mob << 8) - MOVE_PRIORITY[sq] - par_bonus
                scored.append((order_key, sq, n_own, n_opp))
            scored.sort()

            first = best_move < 0
            for _, sq, n_own, n_opp in scored:
                if first:
                    score = -self._endgame_search(n_own, n_opp, empties - 1, -beta, -alpha, False)
                    first = False
                else:
                    score = -self._endgame_search(n_own, n_opp, empties - 1, -alpha - 1, -alpha, False)
                    if alpha < score < beta:
                        score = -self._endgame_search(n_own, n_opp, empties - 1, -beta, -alpha, False)
                if score > best_score:
                    best_score = score
                    best_move = sq
                    if score > alpha:
                        alpha = score
                        if alpha >= beta:
                            break
        else:
            # Shallow endgame (empties == 5): try corners & isolated holes first
            empty_bb = FULL ^ all_occ
            prio_m = moves & CORNERS
            if prio_m:
                ordered_masks = (prio_m, moves ^ prio_m)
            else:
                ordered_masks = (moves,)
            for mask in ordered_masks:
                while mask:
                    lsb = mask & -mask
                    sq = lsb.bit_length() - 1
                    mask ^= lsb
                    flips = flips_bb(own, opp, sq)
                    score = -self._endgame_search(
                        opp ^ flips, own | flips | lsb, empties - 1, -beta, -alpha, False
                    )
                    if score > best_score:
                        best_score = score
                        best_move = sq
                        if score > alpha:
                            alpha = score
                            if alpha >= beta:
                                break
                if alpha >= beta:
                    break

        if use_tt and len(self.endgame_tt) < MAX_ENDGAME_TT_SIZE:
            if best_score <= orig_alpha:
                flag = TT_UPPER
            elif best_score >= beta:
                flag = TT_LOWER
            else:
                flag = TT_EXACT
            self.endgame_tt[key] = (flag, best_score, best_move)
        return best_score

    def solve_endgame_root(
        self, own: int, opp: int, moves: int, empties: int, alpha: int, beta: int, prefer_move: int = -1
    ) -> tuple[int, int]:
        """Root exact endgame search returning (best_move, exact_score)."""
        empty_bb = FULL ^ (own | opp)
        scored: list[tuple[int, int, int, int]] = []
        m_iter = moves
        while m_iter:
            lsb = m_iter & -m_iter
            sq = lsb.bit_length() - 1
            m_iter ^= lsb
            flips = flips_bb(own, opp, sq)
            n_own = opp ^ flips
            n_opp = own | flips | lsb
            opp_mob = legal_moves_bb(n_own, n_opp).bit_count()
            par_bonus = 220 if (empty_bb & NEIGHBORS[sq]) == 0 else (90 if (empty_bb & SQ_QUADRANT[sq]).bit_count() & 1 else 0)
            order_key = -10_000 if sq == prefer_move else (opp_mob << 8) - MOVE_PRIORITY[sq] - par_bonus
            scored.append((order_key, sq, n_own, n_opp))
        scored.sort()

        best_move = scored[0][1]
        best_score = -65
        for idx, (_, sq, n_own, n_opp) in enumerate(scored):
            if idx == 0:
                score = -self._endgame_search(n_own, n_opp, empties - 1, -beta, -alpha, False)
            else:
                score = -self._endgame_search(n_own, n_opp, empties - 1, -alpha - 1, -alpha, False)
                if alpha < score < beta:
                    score = -self._endgame_search(n_own, n_opp, empties - 1, -beta, -alpha, False)
            if score > best_score:
                best_score = score
                best_move = sq
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        break
        return best_move, best_score

    # ---- Midgame PVS + Conservative ProbCut ----
    def _pvs(
        self, own: int, opp: int, depth: int, alpha: int, beta: int, ply: int, passed: bool, allow_pc: bool = True
    ) -> int:
        self.nodes += 1
        if (self.nodes & 255) == 0 and time.perf_counter() >= self.deadline:
            raise _SearchTimeout

        orig_alpha = alpha
        key = (own, opp)
        tt_move = -1
        entry = self.tt.get(key)
        if entry is not None:
            t_depth, t_flag, t_score, tt_move = entry
            if t_depth >= depth:
                if t_flag == TT_EXACT:
                    return t_score
                if t_flag == TT_LOWER:
                    if t_score >= beta:
                        return t_score
                    if t_score > alpha:
                        alpha = t_score
                else:
                    if t_score <= alpha:
                        return t_score
                    if t_score < beta:
                        beta = t_score

        moves = legal_moves_bb(own, opp)
        if not moves:
            if passed:
                diff = own.bit_count() - opp.bit_count()
                if diff > 0:
                    return WIN_SCORE + diff * 100
                if diff < 0:
                    return -WIN_SCORE + diff * 100
                return 0
            return -self._pvs(opp, own, depth, -beta, -alpha, ply + 1, True, allow_pc)

        if depth == 0:
            return evaluate(own, opp, moves)

        # Single-sided Multi-ProbCut on zero-window (non-PV) midgame nodes
        if (
            allow_pc
            and self.probcut_margin > 0
            and depth >= 4
            and beta == alpha + 1
            and abs(beta) < WIN_SCORE // 2
            and (64 - (own | opp).bit_count()) > 16
        ):
            pc_beta = beta + self.probcut_margin
            if depth == 4:
                if evaluate(own, opp, moves) >= pc_beta:
                    return beta
            else:
                if self._pvs(own, opp, depth - 4, pc_beta - 1, pc_beta, ply, passed, False) >= pc_beta:
                    return beta

        best_score = -INF
        best_move = -1

        # 1. Try TT move first
        if tt_move >= 0 and ((moves >> tt_move) & 1):
            flips = flips_bb(own, opp, tt_move)
            score = -self._pvs(opp ^ flips, own | flips | (1 << tt_move), depth - 1, -beta, -alpha, ply + 1, False)
            best_score = score
            best_move = tt_move
            if score > alpha:
                alpha = score
                if alpha >= beta:
                    if len(self.tt) < MAX_TT_SIZE:
                        self.tt[key] = (depth, TT_LOWER, score, tt_move)
                    return score
            moves ^= 1 << tt_move
            if not moves:
                if len(self.tt) < MAX_TT_SIZE:
                    flag = TT_EXACT if best_score > orig_alpha else TT_UPPER
                    self.tt[key] = (depth, flag, best_score, best_move)
                return best_score

        # 2. Order remaining moves
        k1, k2 = self.killers[ply] if ply < 64 else (-1, -1)
        hist = self.history
        prio = MOVE_PRIORITY

        if depth >= 4 and (moves & (moves - 1)):
            ordered_children: list[tuple[int, int, int, int]] = []
            m_iter = moves
            while m_iter:
                lsb = m_iter & -m_iter
                sq = lsb.bit_length() - 1
                m_iter ^= lsb
                flips = flips_bb(own, opp, sq)
                n_own = opp ^ flips
                n_opp = own | flips | lsb
                opp_mob = legal_moves_bb(n_own, n_opp).bit_count()
                s = prio[sq] - (opp_mob << 4)
                if sq == k1:
                    s += 400
                elif sq == k2:
                    s += 250
                s += hist[sq] >> 3
                ordered_children.append((-s, sq, n_own, n_opp))
            ordered_children.sort()

            first = best_move < 0
            for _, sq, n_own, n_opp in ordered_children:
                if first:
                    score = -self._pvs(n_own, n_opp, depth - 1, -beta, -alpha, ply + 1, False)
                    first = False
                else:
                    score = -self._pvs(n_own, n_opp, depth - 1, -alpha - 1, -alpha, ply + 1, False)
                    if alpha < score < beta:
                        score = -self._pvs(n_own, n_opp, depth - 1, -beta, -alpha, ply + 1, False)
                if score > best_score:
                    best_score = score
                    best_move = sq
                    if score > alpha:
                        alpha = score
                        if alpha >= beta:
                            if ply < 64 and sq != k1:
                                self.killers[ply][1] = k1
                                self.killers[ply][0] = sq
                            hist[sq] += depth * depth
                            break
        else:
            ordered_sq: list[tuple[int, int]] = []
            m_iter = moves
            while m_iter:
                lsb = m_iter & -m_iter
                sq = lsb.bit_length() - 1
                m_iter ^= lsb
                s = prio[sq] + (hist[sq] >> 4)
                if sq == k1:
                    s += 500
                elif sq == k2:
                    s += 300
                ordered_sq.append((-s, sq))
            if len(ordered_sq) > 1:
                ordered_sq.sort()

            first = best_move < 0
            for _, sq in ordered_sq:
                flips = flips_bb(own, opp, sq)
                n_own = opp ^ flips
                n_opp = own | flips | (1 << sq)
                if first:
                    score = -self._pvs(n_own, n_opp, depth - 1, -beta, -alpha, ply + 1, False)
                    first = False
                else:
                    score = -self._pvs(n_own, n_opp, depth - 1, -alpha - 1, -alpha, ply + 1, False)
                    if alpha < score < beta:
                        score = -self._pvs(n_own, n_opp, depth - 1, -beta, -alpha, ply + 1, False)
                if score > best_score:
                    best_score = score
                    best_move = sq
                    if score > alpha:
                        alpha = score
                        if alpha >= beta:
                            if ply < 64 and sq != k1:
                                self.killers[ply][1] = k1
                                self.killers[ply][0] = sq
                            hist[sq] += depth * depth
                            break

        if len(self.tt) < MAX_TT_SIZE:
            if best_score <= orig_alpha:
                flag = TT_UPPER
            elif best_score >= beta:
                flag = TT_LOWER
            else:
                flag = TT_EXACT
            self.tt[key] = (depth, flag, best_score, best_move)
        return best_score

    def search_root(
        self, own: int, opp: int, root_moves: list[tuple[int, int, int]], depth: int, alpha: int, beta: int
    ) -> tuple[int, int, list[tuple[int, int, int]]]:
        """Root PVS search returning (best_move, best_score, reordered_root_moves)."""
        best_move = root_moves[0][0]
        best_score = -INF
        scored_moves: list[tuple[int, int, int, int, int]] = []

        for idx, (sq, n_own, n_opp) in enumerate(root_moves):
            if idx == 0:
                score = -self._pvs(n_own, n_opp, depth - 1, -beta, -alpha, 1, False)
            else:
                score = -self._pvs(n_own, n_opp, depth - 1, -alpha - 1, -alpha, 1, False)
                if alpha < score < beta:
                    score = -self._pvs(n_own, n_opp, depth - 1, -beta, -alpha, 1, False)
            scored_moves.append((score, -idx, sq, n_own, n_opp))
            if score > best_score:
                best_score = score
                best_move = sq
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        for j in range(idx + 1, len(root_moves)):
                            rsq, r_own, r_opp = root_moves[j]
                            scored_moves.append((-INF - j, -j, rsq, r_own, r_opp))
                        break

        scored_moves.sort(reverse=True)
        next_order = [(sq, n_own, n_opp) for _, _, sq, n_own, n_opp in scored_moves]
        return best_move, best_score, next_order


# ---------------------------------------------------------------------------
# Public LocalPlayer implementation
# ---------------------------------------------------------------------------
class AntigravityPlayer(LocalPlayer):
    """Strong iterative-deepening bitboard player with exact endgame solver."""

    name = "antigravity"

    def __init__(
        self,
        name: str = "antigravity",
        default_time_ms: int = 80,
        max_soft_ms: int = 1200,
        endgame_wld_empties: int = 18,
        endgame_exact_empties: int = 15,
        probcut_margin: int = 330,
    ):
        self.name = name
        self.default_time_ms = default_time_ms
        self.max_soft_ms = max_soft_ms
        self.endgame_wld_empties = endgame_wld_empties
        self.endgame_exact_empties = endgame_exact_empties
        self.probcut_margin = probcut_margin

    def choose(self, position: Position, request: dict[str, Any]) -> str:
        t_start = time.perf_counter()
        own, opp = position.own, position.opp
        moves_mask = legal_moves_bb(own, opp)

        # Instant return on forced move (single legal move)
        if moves_mask & (moves_mask - 1) == 0:
            return square_name(moves_mask.bit_length() - 1)

        # Compute strict time budget from request["time_per_move_ms"]
        req_ms = request.get("time_per_move_ms")
        if req_ms is None:
            hard_s = self.default_time_ms / 1000.0
            soft_s = hard_s * 0.65
        else:
            limit_ms = float(req_ms)
            # Generous safety margin: 28% of limit (60 ms..1400 ms) so slower/busy hosts never time out
            margin_ms = max(60.0, min(1400.0, limit_ms * 0.28))
            hard_ms = max(25.0, limit_ms - margin_ms)
            soft_ms = min(hard_ms * 0.50, float(self.max_soft_ms))
            hard_s = hard_ms / 1000.0
            soft_s = soft_ms / 1000.0

        deadline = t_start + hard_s
        empties = 64 - (own | opp).bit_count()
        engine = _SearchEngine(deadline, probcut_margin=self.probcut_margin)

        # Build initial root move list sorted by static priority + mobility
        root_init: list[tuple[int, int, int, int]] = []
        m_iter = moves_mask
        while m_iter:
            lsb = m_iter & -m_iter
            sq = lsb.bit_length() - 1
            m_iter ^= lsb
            flips = flips_bb(own, opp, sq)
            n_own = opp ^ flips
            n_opp = own | flips | lsb
            opp_mob = legal_moves_bb(n_own, n_opp).bit_count()
            root_init.append((MOVE_PRIORITY[sq] - (opp_mob << 4), sq, n_own, n_opp))
        root_init.sort(reverse=True)
        root_moves = [(sq, n_own, n_opp) for _, sq, n_own, n_opp in root_init]
        best_move = root_moves[0][0]

        # Fast path: exact endgame solve directly when empties <= 13
        if empties <= 13:
            try:
                wld_move, wld_score = engine.solve_endgame_root(own, opp, moves_mask, empties, -1, 1, best_move)
                best_move = wld_move
                if time.perf_counter() - t_start < soft_s:
                    if wld_score > 0:
                        ex_move, _ = engine.solve_endgame_root(own, opp, moves_mask, empties, 0, 64, best_move)
                    elif wld_score < 0:
                        ex_move, _ = engine.solve_endgame_root(own, opp, moves_mask, empties, -64, 0, best_move)
                    else:
                        ex_move, _ = engine.solve_endgame_root(own, opp, moves_mask, empties, -1, 64, best_move)
                    best_move = ex_move
                return square_name(best_move)
            except _SearchTimeout:
                return square_name(best_move)

        # Iterative deepening midgame search with predictive branching-factor stop
        prev_score = 0
        stable_depths = 0
        last_iter_s = 0.0
        max_depth = min(empties, 24)
        pre_endgame_cap = 7 if empties <= self.endgame_wld_empties else max_depth

        for depth in range(1, pre_endgame_cap + 1):
            elapsed = time.perf_counter() - t_start
            if depth >= 4:
                # Allow extra budget if the best move just changed; exit early if rock-solid & decided
                eff_soft = soft_s
                if stable_depths == 0:
                    eff_soft = min(hard_s * 0.72, soft_s * 1.45)
                elif stable_depths >= 3 and depth >= 8 and abs(prev_score) >= 900:
                    eff_soft = soft_s * 0.50
                if elapsed >= eff_soft or elapsed + last_iter_s * 1.35 > hard_s * 0.85:
                    break

            iter_t0 = time.perf_counter()
            try:
                if depth >= 4 and abs(prev_score) < WIN_SCORE // 2:
                    window = 160
                    a, b = prev_score - window, prev_score + window
                    mv, sc, root_moves = engine.search_root(own, opp, root_moves, depth, a, b)
                    if sc >= b:
                        # Failed high: this move already beat prev_score + window, keep it as fallback
                        best_move = mv
                    if sc <= a or sc >= b:
                        mv, sc, root_moves = engine.search_root(own, opp, root_moves, depth, -INF, INF)
                else:
                    mv, sc, root_moves = engine.search_root(own, opp, root_moves, depth, -INF, INF)

                if mv == best_move:
                    stable_depths += 1
                else:
                    stable_depths = 0
                best_move = mv
                prev_score = sc
                last_iter_s = time.perf_counter() - iter_t0
                if abs(sc) >= WIN_SCORE:
                    break
            except _SearchTimeout:
                break

        # Exact endgame phase (empties 14..endgame_wld_empties)
        if empties <= self.endgame_wld_empties and time.perf_counter() < deadline - 0.15:
            try:
                wld_move, wld_score = engine.solve_endgame_root(own, opp, moves_mask, empties, -1, 1, best_move)
                best_move = wld_move
                if empties <= self.endgame_exact_empties and (time.perf_counter() - t_start) < soft_s * 1.15:
                    if wld_score > 0:
                        ex_move, _ = engine.solve_endgame_root(own, opp, moves_mask, empties, 0, 64, best_move)
                    elif wld_score < 0:
                        ex_move, _ = engine.solve_endgame_root(own, opp, moves_mask, empties, -64, 0, best_move)
                    else:
                        ex_move, _ = engine.solve_endgame_root(own, opp, moves_mask, empties, -1, 64, best_move)
                    best_move = ex_move
            except _SearchTimeout:
                pass

        return square_name(best_move)
