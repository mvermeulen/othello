import asyncio
import pickle
import random
import time

from gamemaster.engine import Position, parse_square
from gamemaster.engine.board import flips_for, legal_mask
from gamemaster.match import NORMAL, MatchConfig, play_game
from gamemaster.players.antigravity import (
    BASE3,
    DIAG_EVAL,
    EDGE_EVAL,
    AntigravityPlayer,
    _SearchEngine,
    flips_bb,
    legal_moves_bb,
)
from gamemaster.players.baselines import BASELINES, MinimaxPlayer, PositionalPlayer, make_baseline


def _random_positions(n: int, seed: int = 101, min_plies: int = 2, max_plies: int = 52) -> list[Position]:
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        pos = Position.initial()
        for _ in range(rng.randint(min_plies, max_plies)):
            if pos.is_game_over():
                break
            pos = pos.pass_turn() if pos.must_pass() else pos.play(rng.choice(pos.legal_moves()))
        if pos.has_move():
            out.append(pos)
    return out


def test_registered_in_baselines_and_pickleable():
    assert "antigravity" in BASELINES
    player = make_baseline("antigravity")
    assert isinstance(player, AntigravityPlayer)
    assert player.name == "antigravity"
    restored = pickle.loads(pickle.dumps(player))
    assert isinstance(restored, AntigravityPlayer)
    assert restored.name == "antigravity"


def test_bitboard_primitives_match_engine():
    for pos in _random_positions(100, seed=7):
        expected_mask = legal_mask(pos.own, pos.opp)
        assert legal_moves_bb(pos.own, pos.opp) == expected_mask
        for sq in pos.legal_moves():
            assert flips_bb(pos.own, pos.opp, sq) == flips_for(pos.own, pos.opp, sq)


def test_pattern_tables_are_antisymmetric():
    for own_b in range(256):
        for opp_b in range(256):
            if own_b & opp_b:
                continue
            i1 = BASE3[own_b] + (BASE3[opp_b] << 1)
            i2 = BASE3[opp_b] + (BASE3[own_b] << 1)
            assert EDGE_EVAL[i1] == -EDGE_EVAL[i2]
            assert DIAG_EVAL[i1] == -DIAG_EVAL[i2]


def _naive_exact(own: int, opp: int, passed: bool = False) -> int:
    moves = legal_mask(own, opp)
    if not moves:
        if passed:
            return own.bit_count() - opp.bit_count()
        return -_naive_exact(opp, own, True)
    best = -65
    m = moves
    while m:
        lsb = m & -m
        sq = lsb.bit_length() - 1
        m ^= lsb
        fl = flips_for(own, opp, sq)
        sc = -_naive_exact(opp ^ fl, own | fl | lsb, False)
        if sc > best:
            best = sc
    return best


def test_exact_endgame_solver_matches_minimax():
    rng = random.Random(2026)
    checked = 0
    while checked < 60:
        pos = Position.initial()
        target_empties = rng.randint(1, 6)
        while not pos.is_game_over() and pos.empties() > target_empties:
            pos = pos.pass_turn() if pos.must_pass() else pos.play(rng.choice(pos.legal_moves()))
        if pos.is_game_over() or pos.must_pass():
            continue
        expected = _naive_exact(pos.own, pos.opp)
        eng = _SearchEngine(time.perf_counter() + 5.0)
        got = eng._endgame_search(pos.own, pos.opp, pos.empties(), -64, 64, False)
        assert got == expected
        eng_wld = _SearchEngine(time.perf_counter() + 5.0)
        wld = eng_wld._endgame_search(pos.own, pos.opp, pos.empties(), -1, 1, False)
        if expected > 0:
            assert wld > 0
        elif expected < 0:
            assert wld < 0
        else:
            assert wld == 0
        checked += 1


def test_tactical_corner_capture():
    rows = ["........", ".W......", "..B.....", "...W....", "....B...", "........", "........", "........"]
    pos = Position.from_rows(rows, "B")
    player = AntigravityPlayer()
    move = player.choose(pos, {"time_per_move_ms": 500})
    assert move == "a1"


def test_respects_tight_time_limits_and_concurrency():
    player = AntigravityPlayer()
    positions = _random_positions(6, seed=55, min_plies=12, max_plies=28)

    async def run_concurrent():
        reqs = [{"board": p.to_rows(), "to_move": p.to_move, "time_per_move_ms": 400} for p in positions]
        t0 = time.perf_counter()
        res = await asyncio.gather(*(player.move(r) for r in reqs))
        elapsed = time.perf_counter() - t0
        return res, elapsed

    results, elapsed = asyncio.run(run_concurrent())
    assert elapsed < 0.85, f"6 concurrent 400ms calls took {elapsed:.2f}s"
    for pos, raw in zip(positions, results):
        assert pos.is_legal(parse_square(raw["move"]))


def test_beats_positional_and_minimax4():
    ag = AntigravityPlayer()
    for opp, time_ms in ((PositionalPlayer(), 500), (MinimaxPlayer(depth=4), 2000)):
        for ag_color in ("B", "W"):
            black, white = (ag, opp) if ag_color == "B" else (opp, ag)
            rec = asyncio.run(play_game(black, white, config=MatchConfig(time_per_move_ms=time_ms)))
            assert rec.termination == NORMAL, rec.infraction
            assert rec.result == ag_color, (opp.name, ag_color, rec.score)
