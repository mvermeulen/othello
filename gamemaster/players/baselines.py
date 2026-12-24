"""Baseline players that make up a known strength ladder (DESIGN.md §6).

They use the trusted rules engine directly, so they never need the
``legal_moves`` hint and play the same way in both tracks.
"""

from __future__ import annotations

import random
from typing import Any, Callable

from ..engine import Position, square_name
from ..engine.board import bits, legal_mask
from .antigravity import AntigravityPlayer
from .base import LocalPlayer

# Classic static square weights: corners are good, the squares diagonally
# next to a corner (X-squares) and beside it (C-squares) are dangerous.
WEIGHTS = (
    100, -20, 10,  5,  5, 10, -20, 100,
    -20, -50, -2, -2, -2, -2, -50, -20,
     10,  -2,  1,  1,  1,  1,  -2,  10,
      5,  -2,  1,  0,  0,  1,  -2,   5,
      5,  -2,  1,  0,  0,  1,  -2,   5,
     10,  -2,  1,  1,  1,  1,  -2,  10,
    -20, -50, -2, -2, -2, -2, -50, -20,
    100, -20, 10,  5,  5, 10, -20, 100,
)


def _weight_sum(bb: int) -> int:
    return sum(WEIGHTS[i] for i in bits(bb))


class RandomPlayer(LocalPlayer):
    """Plays a uniformly random legal move.

    Stateless: the choice is seeded from (seed, game_id, move_number), so a
    game replays identically and the player can run in any worker process.
    """

    def __init__(self, seed: int | None = None, name: str = "random"):
        self.name = name
        self.seed = seed if seed is not None else random.randrange(1 << 30)

    def choose(self, position: Position, request: dict[str, Any]) -> str:
        key = f"{self.seed}:{request.get('game_id')}:{request.get('move_number')}:{position.to_rows()}"
        return square_name(random.Random(key).choice(position.legal_moves()))


class GreedyPlayer(LocalPlayer):
    """Plays the move that flips the most discs. Ties go to the lowest square."""

    name = "greedy"

    def choose(self, position: Position, request: dict[str, Any]) -> str:
        best = max(position.legal_moves(), key=lambda m: (len(position.flips(m)), -m))
        return square_name(best)


class PositionalPlayer(LocalPlayer):
    """One ply deep: maximise the static square-weight difference after the move."""

    name = "positional"

    def choose(self, position: Position, request: dict[str, Any]) -> str:
        def score(m: int) -> tuple[int, int]:
            after = position.play(m)
            # After play() the mover's discs are ``after.opp``.
            return (_weight_sum(after.opp) - _weight_sum(after.own), -m)

        return square_name(max(position.legal_moves(), key=score))


class MinimaxPlayer(LocalPlayer):
    """Fixed-depth alpha-beta search (negamax) with a mobility + positional evaluation."""

    WIN = 10_000

    def __init__(self, depth: int = 4):
        self.depth = depth
        self.name = f"minimax{depth}"
        self.nodes = 0

    def evaluate(self, own: int, opp: int) -> int:
        """Score from the point of view of the player who owns ``own``."""
        positional = _weight_sum(own) - _weight_sum(opp)
        mobility = legal_mask(own, opp).bit_count() - legal_mask(opp, own).bit_count()
        return positional + 5 * mobility

    def _ordered(self, mask: int) -> list[int]:
        return sorted(bits(mask), key=lambda m: -WEIGHTS[m])

    def negamax(self, own: int, opp: int, depth: int, alpha: int, beta: int, passed: bool = False) -> int:
        self.nodes += 1
        moves = legal_mask(own, opp)
        if not moves:
            if passed:  # neither side can move: the game is over, score it exactly
                diff = own.bit_count() - opp.bit_count()
                return (self.WIN + diff) if diff > 0 else (-self.WIN + diff) if diff < 0 else 0
            return -self.negamax(opp, own, depth, -beta, -alpha, passed=True)
        if depth == 0:
            return self.evaluate(own, opp)
        best = -self.WIN * 2
        for m in self._ordered(moves):
            child = Position(black=own, white=opp).play(m)  # black = side to move here
            score = -self.negamax(child.white, child.black, depth - 1, -beta, -alpha)
            if score > best:
                best = score
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best

    def choose(self, position: Position, request: dict[str, Any]) -> str:
        self.nodes = 0
        own, opp = position.own, position.opp
        best_move, best_score = None, -self.WIN * 3
        alpha, beta = -self.WIN * 2, self.WIN * 2
        for m in self._ordered(position.legal_mask()):
            child = Position(black=own, white=opp).play(m)
            score = -self.negamax(child.white, child.black, self.depth - 1, -beta, -alpha)
            if score > best_score:
                best_move, best_score = m, score
            alpha = max(alpha, score)
        return square_name(best_move)


# Registry used by the CLI and, later, by tournament configs.
BASELINES: dict[str, Callable[..., LocalPlayer]] = {
    "random": RandomPlayer,
    "greedy": GreedyPlayer,
    "positional": PositionalPlayer,
    "minimax2": lambda **kw: MinimaxPlayer(depth=2),
    "minimax4": lambda **kw: MinimaxPlayer(depth=4),
    "minimax6": lambda **kw: MinimaxPlayer(depth=6),
    "antigravity": AntigravityPlayer,
}


def make_baseline(name: str, seed: int | None = None) -> LocalPlayer:
    if name not in BASELINES:
        raise KeyError(f"unknown baseline {name!r}; choose from {', '.join(BASELINES)}")
    if name == "random":
        return RandomPlayer(seed=seed)
    return BASELINES[name]()
