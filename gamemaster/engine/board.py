"""Othello rules engine: the single source of truth for the game master.

Pure and deterministic, with no I/O. The board is two 64-bit bitboards.

Square indexing: index = row * 8 + col, where col 0..7 is files a..h and
row 0..7 is ranks 1..8. So a1 = 0 (top-left), h1 = 7, a8 = 56, h8 = 63.
This matches the API encoding (DESIGN.md §3): ``rows[0]`` is rank 1.
"""

from __future__ import annotations

from dataclasses import dataclass

BLACK = "B"
WHITE = "W"
EMPTY = "."
PASS = "pass"

FULL = (1 << 64) - 1
FILE_A = 0x0101010101010101
FILE_H = FILE_A << 7
NOT_A = FULL & ~FILE_A
NOT_H = FULL & ~FILE_H

# (shift, mask applied after shifting to stop wrap-around between rows)
DIRECTIONS: tuple[tuple[int, int], ...] = (
    (+1, NOT_A),  # east
    (-1, NOT_H),  # west
    (+8, FULL),   # south (towards rank 8)
    (-8, FULL),   # north
    (+9, NOT_A),  # south-east
    (+7, NOT_H),  # south-west
    (-7, NOT_A),  # north-east
    (-9, NOT_H),  # north-west
)


class IllegalMove(ValueError):
    """Raised when a move is not legal in the current position."""


def opponent(color: str) -> str:
    if color == BLACK:
        return WHITE
    if color == WHITE:
        return BLACK
    raise ValueError(f"invalid color: {color!r}")


def _shift(bb: int, shift: int, mask: int) -> int:
    if shift > 0:
        return ((bb << shift) & FULL) & mask
    return (bb >> -shift) & mask


def square_name(index: int) -> str:
    if not 0 <= index < 64:
        raise ValueError(f"square index out of range: {index}")
    return "abcdefgh"[index % 8] + str(index // 8 + 1)


def parse_square(name: str) -> int:
    """Parse algebraic notation like ``"d3"`` (case-insensitive) to an index."""
    if not isinstance(name, str) or len(name) != 2:
        raise ValueError(f"invalid square: {name!r}")
    file, rank = name[0].lower(), name[1]
    if file not in "abcdefgh" or rank not in "12345678":
        raise ValueError(f"invalid square: {name!r}")
    return (int(rank) - 1) * 8 + "abcdefgh".index(file)


def bits(bb: int):
    """Yield the indices of the set bits of ``bb`` in ascending order."""
    while bb:
        low = bb & -bb
        yield low.bit_length() - 1
        bb ^= low


def legal_mask(own: int, opp: int) -> int:
    """Bitboard of the empty squares where ``own`` may play."""
    empty = FULL & ~(own | opp)
    moves = 0
    for shift, mask in DIRECTIONS:
        x = _shift(own, shift, mask) & opp
        for _ in range(5):
            x |= _shift(x, shift, mask) & opp
        moves |= _shift(x, shift, mask) & empty
    return moves


def flips_for(own: int, opp: int, index: int) -> int:
    """Bitboard of the discs flipped if ``own`` plays at ``index`` (0 if none)."""
    move = 1 << index
    if (own | opp) & move:
        return 0
    flipped = 0
    for shift, mask in DIRECTIONS:
        line = 0
        x = _shift(move, shift, mask)
        while x & opp:
            line |= x
            x = _shift(x, shift, mask)
        if x & own:
            flipped |= line
    return flipped


@dataclass(frozen=True, slots=True)
class Position:
    """An immutable game position: both bitboards plus the side to move."""

    black: int
    white: int
    to_move: str = BLACK

    # ---- construction -------------------------------------------------
    @classmethod
    def initial(cls) -> "Position":
        d4, e4, d5, e5 = (parse_square(s) for s in ("d4", "e4", "d5", "e5"))
        return cls(black=(1 << e4) | (1 << d5), white=(1 << d4) | (1 << e5), to_move=BLACK)

    @classmethod
    def from_rows(cls, rows: list[str], to_move: str) -> "Position":
        if len(rows) != 8 or any(not isinstance(r, str) or len(r) != 8 for r in rows):
            raise ValueError("board must be 8 strings of 8 characters")
        opponent(to_move)  # validates the color
        black = white = 0
        for r, row in enumerate(rows):
            for c, ch in enumerate(row):
                if ch == BLACK:
                    black |= 1 << (r * 8 + c)
                elif ch == WHITE:
                    white |= 1 << (r * 8 + c)
                elif ch != EMPTY:
                    raise ValueError(f"invalid board character: {ch!r}")
        return cls(black=black, white=white, to_move=to_move)

    def to_rows(self) -> list[str]:
        rows = []
        for r in range(8):
            row = []
            for c in range(8):
                bit = 1 << (r * 8 + c)
                row.append(BLACK if self.black & bit else WHITE if self.white & bit else EMPTY)
            rows.append("".join(row))
        return rows

    # ---- perspective helpers ------------------------------------------
    @property
    def own(self) -> int:
        return self.black if self.to_move == BLACK else self.white

    @property
    def opp(self) -> int:
        return self.white if self.to_move == BLACK else self.black

    # ---- rules --------------------------------------------------------
    def legal_mask(self) -> int:
        return legal_mask(self.own, self.opp)

    def legal_moves(self) -> list[int]:
        return list(bits(self.legal_mask()))

    def legal_move_names(self) -> list[str]:
        return [square_name(i) for i in self.legal_moves()]

    def is_legal(self, index: int) -> bool:
        return 0 <= index < 64 and bool(self.legal_mask() >> index & 1)

    def has_move(self) -> bool:
        return self.legal_mask() != 0

    def must_pass(self) -> bool:
        """True if the side to move has no move but the game is not over."""
        return not self.has_move() and legal_mask(self.opp, self.own) != 0

    def is_game_over(self) -> bool:
        return not self.has_move() and legal_mask(self.opp, self.own) == 0

    def play(self, index: int) -> "Position":
        """Return the position after the side to move plays ``index``."""
        flipped = flips_for(self.own, self.opp, index) if 0 <= index < 64 else 0
        if not flipped:
            raise IllegalMove(f"{square_name(index) if 0 <= index < 64 else index} is not legal")
        own = self.own | flipped | (1 << index)
        opp = self.opp & ~flipped
        if self.to_move == BLACK:
            return Position(black=own, white=opp, to_move=WHITE)
        return Position(black=opp, white=own, to_move=BLACK)

    def pass_turn(self) -> "Position":
        if self.has_move():
            raise IllegalMove("cannot pass when a legal move exists")
        return Position(black=self.black, white=self.white, to_move=opponent(self.to_move))

    def flips(self, index: int) -> list[int]:
        return list(bits(flips_for(self.own, self.opp, index)))

    # ---- scoring ------------------------------------------------------
    def count(self) -> dict[str, int]:
        return {BLACK: self.black.bit_count(), WHITE: self.white.bit_count()}

    def empties(self) -> int:
        return 64 - (self.black | self.white).bit_count()

    def winner(self) -> str | None:
        """Disc-count winner (``None`` for a draw). Meaningful once the game is over."""
        c = self.count()
        if c[BLACK] == c[WHITE]:
            return None
        return BLACK if c[BLACK] > c[WHITE] else WHITE

    # ---- display ------------------------------------------------------
    def ascii(self, highlight: int | None = None) -> str:
        legal = self.legal_mask()
        lines = ["   a b c d e f g h"]
        for r, row in enumerate(self.to_rows()):
            cells = []
            for c, ch in enumerate(row):
                i = r * 8 + c
                if i == highlight:
                    cells.append(ch.lower())
                elif ch == EMPTY and legal >> i & 1:
                    cells.append("*")
                else:
                    cells.append(ch)
            lines.append(f"{r + 1:>2} " + " ".join(cells))
        return "\n".join(lines)
