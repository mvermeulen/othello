"""Standings and ratings (DESIGN.md §6).

* Standings: games, W/D/L, points, average disc differential, infractions.
* Rating: a Bradley–Terry model fitted over all games, reported on the Elo
  scale (400 · log10) and anchored so that the anchor player (``random``
  by default) is 0. A weak prior (one virtual draw between every pair of
  players who met) keeps ratings finite when a player won every game.
* Groups: best and median rating per model group (DESIGN.md D6).
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable


@dataclass
class Standing:
    player: str
    games: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    disc_diff_total: int = 0
    infractions: dict[str, int] = field(default_factory=dict)
    rating: float | None = None
    group: str | None = None

    @property
    def points(self) -> float:
        return self.wins + 0.5 * self.draws

    @property
    def avg_disc_diff(self) -> float:
        return self.disc_diff_total / self.games if self.games else 0.0

    @property
    def infraction_count(self) -> int:
        return sum(self.infractions.values())

    def to_dict(self) -> dict[str, Any]:
        return {"player": self.player, "group": self.group, "games": self.games, "wins": self.wins,
                "draws": self.draws, "losses": self.losses, "points": self.points,
                "avg_disc_diff": round(self.avg_disc_diff, 2), "infractions": self.infractions,
                "rating": None if self.rating is None else round(self.rating, 1)}


def bradley_terry(games: Iterable[tuple[str, str, float]], prior_draws: float = 1.0,
                  iterations: int = 2000, tol: float = 1e-10) -> dict[str, float]:
    """Fit strengths from (a, b, score_of_a) triples, score in {0, 0.5, 1}.

    Uses the standard minorise-maximise update. Returns natural-log strengths
    normalised to mean 0.
    """
    wins: dict[str, float] = defaultdict(float)
    pair_games: dict[tuple[str, str], float] = defaultdict(float)
    players: set[str] = set()
    for a, b, s in games:
        players.update((a, b))
        wins[a] += s
        wins[b] += 1 - s
        key = (a, b) if a < b else (b, a)
        pair_games[key] += 1
    if not players:
        return {}
    for (a, b) in list(pair_games):  # prior: virtual draws between every pair that met
        wins[a] += prior_draws / 2
        wins[b] += prior_draws / 2
        pair_games[(a, b)] += prior_draws

    opponents: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for (a, b), n in pair_games.items():
        opponents[a].append((b, n))
        opponents[b].append((a, n))

    p = {x: 1.0 for x in players}
    for _ in range(iterations):
        new = {}
        for x in players:
            denom = sum(n / (p[x] + p[y]) for y, n in opponents[x])
            new[x] = wins[x] / denom if denom else p[x]
        # normalise (geometric mean 1)
        g = math.exp(sum(math.log(v) for v in new.values()) / len(new))
        new = {x: v / g for x, v in new.items()}
        delta = max(abs(math.log(new[x]) - math.log(p[x])) for x in players)
        p = new
        if delta < tol:
            break
    return {x: math.log(v) for x, v in p.items()}


def to_elo(strengths: dict[str, float], anchor: str | None = "random") -> dict[str, float]:
    scale = 400 / math.log(10)
    offset = strengths.get(anchor, 0.0) if anchor else 0.0
    return {x: (s - offset) * scale for x, s in strengths.items()}


def standings(games: list[dict[str, Any]], groups: dict[str, str | None] | None = None,
              anchor: str = "random") -> list[Standing]:
    """Compute standings from rows of the ``games`` table, best first."""
    table: dict[str, Standing] = {}
    triples = []

    def get(name: str) -> Standing:
        if name not in table:
            table[name] = Standing(name, group=(groups or {}).get(name))
        return table[name]

    for g in games:
        black, white = get(g["black"]), get(g["white"])
        diff = g["score_black"] - g["score_white"]
        black.games += 1
        white.games += 1
        black.disc_diff_total += diff
        white.disc_diff_total -= diff
        if g["result"] == "B":
            black.wins += 1; white.losses += 1; s = 1.0
        elif g["result"] == "W":
            white.wins += 1; black.losses += 1; s = 0.0
        else:
            black.draws += 1; white.draws += 1; s = 0.5
        triples.append((g["black"], g["white"], s))
        if g.get("infraction_by"):
            st = get(g["infraction_by"])
            st.infractions[g["termination"]] = st.infractions.get(g["termination"], 0) + 1

    elo = to_elo(bradley_terry(triples), anchor=anchor if anchor in table else None)
    for name, st in table.items():
        st.rating = elo.get(name)
    return sorted(table.values(), key=lambda s: (-(s.rating or 0), -s.points, s.player))


def group_summary(table: list[Standing]) -> list[dict[str, Any]]:
    """Best and median rating per model group (players without a group are skipped)."""
    by_group: dict[str, list[Standing]] = defaultdict(list)
    for st in table:
        if st.group:
            by_group[st.group].append(st)
    out = []
    for group, members in by_group.items():
        ratings = [m.rating for m in members if m.rating is not None]
        best = max(members, key=lambda m: m.rating or -1e9)
        out.append({"group": group, "players": len(members), "best": best.player,
                    "best_rating": round(best.rating, 1) if best.rating is not None else None,
                    "median_rating": round(statistics.median(ratings), 1) if ratings else None})
    return sorted(out, key=lambda d: -(d["median_rating"] or -1e9))


def cross_table(games: list[dict[str, Any]], order: list[str]) -> list[list[str]]:
    """Points scored by row player against column player, as 'w-d-l'."""
    res: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0, 0])
    for g in games:
        b, w = g["black"], g["white"]
        if g["result"] == "B":
            res[(b, w)][0] += 1; res[(w, b)][2] += 1
        elif g["result"] == "W":
            res[(w, b)][0] += 1; res[(b, w)][2] += 1
        else:
            res[(b, w)][1] += 1; res[(w, b)][1] += 1
    rows = []
    for a in order:
        row = []
        for b in order:
            row.append("·" if a == b else "-".join(map(str, res[(a, b)])) if (a, b) in res else "")
        rows.append(row)
    return rows
