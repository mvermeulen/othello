import random

import pytest

from gamemaster.engine import BLACK, WHITE, IllegalMove, Position, parse_square, square_name

START_ROWS = [
    "........",
    "........",
    "........",
    "...WB...",
    "...BW...",
    "........",
    "........",
    "........",
]


# ---------------------------------------------------------------------------
# A deliberately naive reference implementation on an 8x8 list of lists, used
# to cross-check the bitboard engine.
# ---------------------------------------------------------------------------
DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def naive_flips(grid, r, c, me):
    if grid[r][c] != ".":
        return []
    them = WHITE if me == BLACK else BLACK
    out = []
    for dr, dc in DIRS:
        line = []
        rr, cc = r + dr, c + dc
        while 0 <= rr < 8 and 0 <= cc < 8 and grid[rr][cc] == them:
            line.append((rr, cc))
            rr, cc = rr + dr, cc + dc
        if line and 0 <= rr < 8 and 0 <= cc < 8 and grid[rr][cc] == me:
            out.extend(line)
    return out


def naive_moves(grid, me):
    return sorted(r * 8 + c for r in range(8) for c in range(8) if naive_flips(grid, r, c, me))


def perft(pos: Position, depth: int) -> int:
    """Leaf count; a forced pass counts as a move (standard Othello perft convention)."""
    if depth == 0:
        return 1
    if pos.is_game_over():
        return 1
    if pos.must_pass():
        return perft(pos.pass_turn(), depth - 1)
    return sum(perft(pos.play(m), depth - 1) for m in pos.legal_moves())


# ---------------------------------------------------------------------------


def test_square_names_roundtrip():
    assert parse_square("a1") == 0
    assert parse_square("h1") == 7
    assert parse_square("a8") == 56
    assert parse_square("H8") == 63
    assert all(parse_square(square_name(i)) == i for i in range(64))


@pytest.mark.parametrize("bad", ["", "a", "a9", "i1", "a0", "aa", "d33", None, 5, "pass"])
def test_parse_square_rejects_garbage(bad):
    with pytest.raises(ValueError):
        parse_square(bad)


def test_initial_position():
    pos = Position.initial()
    assert pos.to_rows() == START_ROWS
    assert pos.to_move == BLACK
    assert pos.count() == {BLACK: 2, WHITE: 2}
    assert pos.legal_move_names() == ["d3", "c4", "f5", "e6"]


def test_rows_roundtrip():
    pos = Position.from_rows(START_ROWS, BLACK)
    assert pos == Position.initial()


@pytest.mark.parametrize("rows", [START_ROWS[:7], START_ROWS[:7] + ["......."], START_ROWS[:7] + ["...x...."]])
def test_from_rows_rejects_bad_boards(rows):
    with pytest.raises(ValueError):
        Position.from_rows(rows, BLACK)


def test_play_flips_and_switches_side():
    pos = Position.initial().play(parse_square("d3"))
    assert pos.to_move == WHITE
    assert pos.to_rows()[2] == "...B...."
    assert pos.to_rows()[3] == "...BB..."
    assert pos.count() == {BLACK: 4, WHITE: 1}


def test_multi_direction_flip():
    # c3 is surrounded by white, with a black anchor beyond in all 8 directions.
    rows = [
        "B.B.B...",
        ".WWW....",
        "BW.WB...",
        ".WWW....",
        "B.B.B...",
        "........",
        "........",
        "........",
    ]
    pos = Position.from_rows(rows, BLACK)
    c3 = parse_square("c3")
    assert sorted(square_name(i) for i in pos.flips(c3)) == sorted(
        ["b2", "c2", "d2", "b3", "d3", "b4", "c4", "d4"]
    )
    after = pos.play(c3)
    assert after.to_rows()[1:4] == [".BBB....", "BBBBB...", ".BBB...."]


def test_no_wraparound_between_rows():
    # Black on h1, white on a2 (index 8). Black must not be able to play b2
    # "through" the row boundary.
    rows = [
        ".......B",
        "W.......",
        "........",
        "........",
        "........",
        "........",
        "........",
        "........",
    ]
    pos = Position.from_rows(rows, BLACK)
    assert pos.legal_moves() == []


def test_illegal_move_raises():
    pos = Position.initial()
    with pytest.raises(IllegalMove):
        pos.play(parse_square("a1"))
    with pytest.raises(IllegalMove):
        pos.play(parse_square("d4"))  # occupied
    with pytest.raises(IllegalMove):
        pos.pass_turn()  # cannot pass with moves available


def test_pass_and_game_over():
    # White has no move; black does (black can play a3 to flip a2).
    rows = ["B.......", "W.......", "........", "........", "........", "........", "........", "........"]
    pos = Position.from_rows(rows, WHITE)
    assert pos.must_pass()
    assert not pos.is_game_over()
    pos = pos.pass_turn()
    assert pos.to_move == BLACK
    assert pos.legal_move_names() == ["a3"]
    pos = pos.play(parse_square("a3"))
    assert pos.is_game_over()
    assert pos.winner() == BLACK
    assert pos.count() == {BLACK: 3, WHITE: 0}


def test_draw():
    rows = ["B......W"] + ["........"] * 7  # neither side can bracket anything
    pos = Position.from_rows(rows, BLACK)
    assert pos.is_game_over()
    assert pos.winner() is None


@pytest.mark.parametrize("depth,expected", [(1, 4), (2, 12), (3, 56), (4, 244), (5, 1396), (6, 8200), (7, 55092)])
def test_perft(depth, expected):
    assert perft(Position.initial(), depth) == expected


def test_matches_naive_reference_on_random_games():
    rng = random.Random(1234)
    for _ in range(200):
        pos = Position.initial()
        while not pos.is_game_over():
            grid = [list(r) for r in pos.to_rows()]
            assert pos.legal_moves() == naive_moves(grid, pos.to_move)
            if pos.must_pass():
                pos = pos.pass_turn()
                continue
            m = rng.choice(pos.legal_moves())
            expected = sorted(r * 8 + c for r, c in naive_flips(grid, m // 8, m % 8, pos.to_move))
            assert pos.flips(m) == expected
            before = pos.count()
            pos = pos.play(m)
            n = len(expected)
            mover = BLACK if pos.to_move == WHITE else WHITE
            other = pos.to_move
            assert pos.count()[mover] == before[mover] + n + 1
            assert pos.count()[other] == before[other] - n
