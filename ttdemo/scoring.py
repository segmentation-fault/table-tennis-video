"""Game (set) and match win probabilities under the (m, n, G) scoring system.

Model: Dominicy, Ley & Swan (2013), "A stochastic analysis of table tennis", Braz. J. Probab. Stat.
'server model': rallies are independent; A wins a rally A serves with prob pa, B wins a rally B
serves with prob pb. Serve changes every m rallies until a tie at (n-1, n-1), then every rally;
the game is won at n points with a 2-point margin; the match by the first to G games.
ITTF since 2001: m = 2, n = 11.

The paper gives closed-form combinatorics for the final-score distribution from 0-0. For LIVE
pricing we need P(win | any intermediate score, who serves), so we evaluate the same model by
an exact recursion over scores, using the paper's closed form after a tie:
    P(A wins | tie, start of a serve pair) = pa(1-pb) / (pa(1-pb) + (1-pa) pb)
Validated against Table 1 of the paper (tests/test_scoring.py).
Because m divides n-1, who serves first in a game does not change P(win game) from 0-0
(Dominicy et al., Sec. 2.1), so later games all have the same probability.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np


def server_at(t: int, first: str, m: int = 2, n: int = 11) -> str:
    """Who serves rally number t (0-based) of a game, given the first server ('A' or 'B')."""
    other = "B" if first == "A" else "A"
    tie_t = 2 * (n - 1)
    if t < tie_t:
        return first if (t // m) % 2 == 0 else other
    # after the tie: alternate every rally, continuing from whoever is due at the tie
    at_tie = first if (tie_t // m) % 2 == 0 else other
    at_tie_other = "B" if at_tie == "A" else "A"
    return at_tie if (t - tie_t) % 2 == 0 else at_tie_other


def first_server_from(a: int, b: int, server_now: str, m: int = 2, n: int = 11) -> str:
    """Infer the game's first server from the score and who is serving now."""
    for first in ("A", "B"):
        if server_at(a + b, first, m, n) == server_now:
            return first
    raise ValueError("inconsistent server")


def tie_prob(pa: float, pb: float) -> float:
    """Dominicy et al.: P(A wins the game | tie at n-1, at the start of a serve pair)."""
    win_pair = pa * (1 - pb)
    lose_pair = (1 - pa) * pb
    return win_pair / (win_pair + lose_pair)


def game_prob(a: int, b: int, first: str, pa: float, pb: float, m: int = 2, n: int = 11) -> float:
    """P(A wins the game | score a-b, first server of the game)."""
    return _game(a, b, first, round(pa, 12), round(pb, 12), m, n)


@lru_cache(maxsize=None)
def _game(a: int, b: int, first: str, pa: float, pb: float, m: int, n: int) -> float:
    if a >= n and a - b >= 2:
        return 1.0
    if b >= n and b - a >= 2:
        return 0.0
    t = a + b
    if a >= n - 1 and b >= n - 1:
        if a == b and t % 2 == 0:              # tie at the start of a serve pair: closed form
            return tie_prob(pa, pb)
        if a == b:                             # tie mid-pair (cannot occur with m | n-1, kept for safety)
            pass
    s = server_at(t, first, m, n)
    p = pa if s == "A" else 1 - pb             # P(A wins this rally)
    return p * _game(a + 1, b, first, pa, pb, m, n) + (1 - p) * _game(a, b + 1, first, pa, pb, m, n)


def match_prob(ga: int, gb: int, p_game_live: float, p_game_future: float, G: int = 3) -> float:
    """P(A wins the match | games ga-gb, P(A wins the current game), P(A wins any later game))."""
    @lru_cache(maxsize=None)
    def M(x: int, y: int) -> float:
        if x >= G:
            return 1.0
        if y >= G:
            return 0.0
        return p_game_future * M(x + 1, y) + (1 - p_game_future) * M(x, y + 1)

    return p_game_live * M(ga + 1, gb) + (1 - p_game_live) * M(ga, gb + 1)


# --------------------------------------------------------------------------- explicit chain
class MatchChain:
    """The whole match as one absorbing Markov chain (Lames 1991 / Wenninger & Lames 2016 style:
    B = N R with N = (I - Q)^-1), states = (games A, games B, points A, points B).

    The server of each rally follows from the state: the first server of game g alternates from
    the match's first server, and inside a game the (m, n) rotation applies. Deuce is collapsed
    exactly onto (n-1, n-1), (n, n-1), (n-1, n) (the serve alternates each rally there, and these
    three states have the right parity). Absorbing states: A wins the match, B wins the match.
    With `games_to_win = 1` the same chain prices a single game.
    """

    def __init__(self, pa: float, pb: float, first_server_match: str, games_to_win: int,
                 start_games: tuple[int, int] = (0, 0), m: int = 2, n: int = 11):
        self.pa, self.pb, self.first, self.G, self.m, self.n = pa, pb, first_server_match, games_to_win, m, n
        self.start_games = start_games
        self.index: dict[tuple, int] = {}
        self._build()

    def _norm(self, a: int, b: int) -> tuple[int, int]:
        n = self.n
        if a >= n - 1 and b >= n - 1:
            d = a - b
            return (n - 1, n - 1) if d == 0 else ((n, n - 1) if d == 1 else (n - 1, n))
        return a, b

    def _first_of_game(self, ga: int, gb: int) -> str:
        g = ga + gb
        return self.first if g % 2 == 0 else ("B" if self.first == "A" else "A")

    def _after(self, state: tuple, a_wins: bool):
        """Next state, or 'A'/'B' if the match is decided."""
        ga, gb, a, b = state
        a, b = (a + 1, b) if a_wins else (a, b + 1)
        n = self.n
        if a >= n and a - b >= 2:
            ga += 1
            if ga >= self.G:
                return "A"
            return (ga, gb, 0, 0)
        if b >= n and b - a >= 2:
            gb += 1
            if gb >= self.G:
                return "B"
            return (ga, gb, 0, 0)
        return (ga, gb) + self._norm(a, b)

    def _p_point(self, state: tuple) -> float:
        ga, gb, a, b = state
        s = server_at(a + b, self._first_of_game(ga, gb), self.m, self.n)
        return self.pa if s == "A" else 1 - self.pb

    def _build(self):
        G = self.G
        states = [(ga, gb, a, b) for ga in range(G) for gb in range(G)
                  for a in range(self.n + 1) for b in range(self.n + 1)
                  if self._norm(a, b) == (a, b) and not (a >= self.n and a - b >= 2)
                  and not (b >= self.n and b - a >= 2)]
        self.index = {s: i for i, s in enumerate(states)}
        N = len(states)
        Qm = np.zeros((N, N))
        r = np.zeros(N)                         # one-step absorption into 'A wins'
        for s, i in self.index.items():
            p = self._p_point(s)
            for a_wins, pr in ((True, p), (False, 1 - p)):
                nxt = self._after(s, a_wins)
                if nxt == "A":
                    r[i] += pr
                elif nxt != "B":
                    Qm[i, self.index[nxt]] += pr
        # B = N R, N = (I - Q)^-1  ->  solve (I - Q) x = r
        self.x = np.linalg.solve(np.eye(N) - Qm, r)

    def p_win(self, ga: int, gb: int, a: int, b: int) -> float:
        """P(A wins the match | games ga-gb, points a-b)."""
        if a >= self.n and a - b >= 2:
            ga, a, b = ga + 1, 0, 0
        elif b >= self.n and b - a >= 2:
            gb, a, b = gb + 1, 0, 0
        if ga >= self.G:
            return 1.0
        if gb >= self.G:
            return 0.0
        return float(self.x[self.index[(ga, gb) + self._norm(a, b)]])


def theta_from_prior(p_match_a: float, games_to_win: int, m: int = 2, n: int = 11) -> float:
    """Pre-match prior -> strength: A gets +theta, B gets -theta in the rally chain, solved so that the
    match chain from 0-0 gives P(A wins the match) = p_match_a (bisection; P is monotone in theta)."""
    from .odds import serve_win_probs

    def f(th: float) -> float:
        pa, pb = serve_win_probs(th, -th)
        return MatchChain(pa, pb, "A", games_to_win, m=m, n=n).p_win(0, 0, 0, 0) - p_match_a

    lo, hi = -2.0, 2.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2
