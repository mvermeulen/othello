import asyncio
import random

import pytest

from gamemaster.engine import Position, parse_square
from gamemaster.match import NORMAL, play_game
from gamemaster.players.baselines import BASELINES, MinimaxPlayer, RandomPlayer, make_baseline


def random_positions(n, seed=99):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        pos = Position.initial()
        for _ in range(rng.randrange(0, 50)):
            if pos.is_game_over():
                break
            pos = pos.pass_turn() if pos.must_pass() else pos.play(rng.choice(pos.legal_moves()))
        if pos.has_move():
            out.append(pos)
    return out


@pytest.mark.parametrize("name", [n for n in BASELINES if n != "minimax6"])
def test_baselines_always_play_legal_moves(name):
    player = make_baseline(name, seed=1)
    for pos in random_positions(40):
        req = {"board": pos.to_rows(), "to_move": pos.to_move}
        move = asyncio.run(player.move(req))["move"]
        assert pos.is_legal(parse_square(move)), (name, move)


def test_minimax_takes_available_corner():
    # Black to move can take a1 by flipping b2 (c3 anchor).
    rows = ["........", ".W......", "..B.....", "...W....", "....B...", "........", "........", "........"]
    pos = Position.from_rows(rows, "B")
    assert "a1" in pos.legal_move_names()
    move = MinimaxPlayer(depth=2).choose(pos, {})
    assert move == "a1"


def _score(a, b, games):
    """Points for ``a`` over ``games`` games, alternating colours."""
    pts = 0.0
    for g in range(games):
        pa, pb = a(g), b(g)
        black, white = (pa, pb) if g % 2 == 0 else (pb, pa)
        rec = asyncio.run(play_game(black, white))
        assert rec.termination == NORMAL
        a_color = "B" if g % 2 == 0 else "W"
        pts += 1.0 if rec.result == a_color else 0.5 if rec.result == "draw" else 0.0
    return pts


def test_minimax2_beats_random():
    pts = _score(lambda g: MinimaxPlayer(depth=2), lambda g: RandomPlayer(seed=g, name="rnd"), 10)
    assert pts >= 8, pts
