"""Live in-rally pricing: P(server wins the point) from an absorbing Markov chain.

Model (after Lames 1991; Pfeiffer, Zhang & Hohmann 2010; Wenninger & Lames 2016)
--------------------------------------------------------------------------------
A rally alternates strokes k = 1 (serve), 2 (return), 3, ... ; each stroke ends in one of
  continue  (the opponent plays stroke k+1)      c_k
  winner    (the opponent cannot play the ball)  w_k
  error     (the stroke itself fails)            e_k
with stationary probabilities for k > 5 (the "Markov chain" property). The rally is absorbed in
"point striker" or "point opponent". Q(k) = P(striker of stroke k wins | about to strike) obeys
    Q(k) = w_k + c_k (1 - Q(k+1)),   Q(6) = (w_6 + c_6) / (1 + c_6)

Stroke-number rates: Wenninger & Lames (2016), Fig. 1 (one elite match), averaged over both
players so neither is favoured, then lightly smoothed (see STROKES).

Placement (Pfeiffer et al. 2010, 'stroke direction' model, 152 elite matches): a ball into the
long forehand gives 7.43 % direct points vs 6.38 % into the long backhand, and a ball close to
the body draws a 40.18 % fault rate from the opponent (vs ~24 % on average). We turn this into
multipliers on the winner rate of the landed stroke and on the error rate of the reply.
Short zones are not reported there; their multipliers are our assumption (marked below).

What the video sees and how it prices it
  bounce of stroke k in zone z  ->  L(k, z): the stroke landed, its own error is ruled out
  net crossing of stroke k      ->  C(k):    net errors ruled out, a long/wide error still possible
  no reply t seconds after a bounce -> Bayes: P(reply still coming | not yet) shrinks with the
                                       survival function of the reply time
  referee decides               ->  1 or 0
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .events import Event, other
from .geometry import NET_X, TABLE_W

# (continue, winner, error) per stroke number; index 0 unused. Wenninger & Lames (2016) Fig. 1,
# rows A_k and B_k averaged; k=4/5 smoothed (single-match counts are noisy: w4 1.3 %, w5 5.0 %).
STROKES = {
    1: (0.910, 0.025, 0.065),   # serve        (A1 82/5/13, B1 100/0/0)
    2: (0.898, 0.031, 0.071),   # return       (A2 90/2/8,  B2 89.6/4.2/6.3)
    3: (0.864, 0.034, 0.102),   # third ball   (A3 88.4/2.3/9.3, B3 84.4/4.4/11.1)
    4: (0.800, 0.025, 0.175),   # 4th          (A4 84.2/0/15.8, B4 78.9/2.6/18.4) smoothed
    5: (0.775, 0.030, 0.195),   # 5th          (A5 76.7/10/13.3, B5 75/0/25) smoothed
    6: (0.788, 0.0135, 0.198),  # > 5          (A>5 83.3/0.9/15.7, B>5 74.3/1.8/23.9)
}

# zone -> (winner multiplier for the landed stroke, error multiplier for the opponent's reply)
# Pfeiffer et al. (2010): LF 7.43 % / LB 6.38 % direct points (mean 6.9 %); CB 40.18 % faults vs
# ~24.6 % mean ('a little higher' fault rate into LF than LB).
ZONES = {
    "long forehand": (7.43 / 6.9, 1.03),
    "long backhand": (6.38 / 6.9, 0.97),
    "close to the body": (1.00, 40.18 / 24.6),
    "short forehand": (0.60, 0.75),       # assumption: short balls are rarely winners or errors
    "short backhand": (0.60, 0.75),       # assumption
    "short middle": (0.60, 0.80),         # assumption
}
NET_ERROR_SHARE = 0.5      # assumption: half of all errors end in the net, half long/wide
REPLY_MEDIAN_S = 0.44      # bounce -> reply crossing the net: lognormal, measured on the 3 demo
REPLY_SIGMA = 0.53         # rallies (n = 10 replies: median 0.44 s, log-sd 0.53)
SHORT_DEPTH = 0.33         # fraction of the half-table from the net counted as 'short'
MIDDLE_HALF_WIDTH = 0.17   # fraction of the table width either side of the centre line = 'body'


def base_rates(k: int, theta: float = 0.0) -> tuple[float, float, float]:
    """(continue, winner, error) for stroke k of a player with strength theta.
    theta > 0: more winners (x e^theta) and fewer errors (x e^-theta) than the literature average."""
    c, w, e = STROKES[min(k, 6)]
    w, e = w * math.exp(theta), e * math.exp(-theta)
    if w + e > 0.95:
        f = 0.95 / (w + e)
        w, e = w * f, e * f
    return 1 - w - e, w, e


def reply_survival(t: float) -> float:
    """P(reply crossing happens later than t seconds after the bounce | a reply crosses)."""
    if t <= 0:
        return 1.0
    z = (math.log(t) - math.log(REPLY_MEDIAN_S)) / REPLY_SIGMA
    return 0.5 * math.erfc(z / math.sqrt(2))


class RallyModel:
    """In-rally absorbing chain for one point. Odd strokes are the server's, even the receiver's;
    each player's rates carry their own strength theta (0 = literature average)."""

    def __init__(self, theta_server: float = 0.0, theta_receiver: float = 0.0):
        self.theta = {1: theta_server, 0: theta_receiver}       # key: k % 2
        self._q: dict[int, float] = {}
        # stationary tail (k > 5): strokes 6 (receiver) and 7 (server) alternate
        c6, w6, _ = self.rates(6)
        c7, w7, _ = self.rates(7)
        q6 = (w6 + c6 - c6 * (w7 + c7)) / (1 - c6 * c7)
        q7 = w7 + c7 * (1 - q6)
        self._tail = {0: q6, 1: q7}

    def rates(self, k: int, err_mult: float = 1.0) -> tuple[float, float, float]:
        c, w, e = base_rates(k, self.theta[k % 2])
        e = min(0.9, e * err_mult)
        return max(0.0, 1 - w - e), w, e

    def Q(self, k: int) -> float:
        """P(striker of stroke k wins | about to strike)."""
        if k >= 6:
            return self._tail[k % 2]
        if k not in self._q:
            c, w, _ = self.rates(k)
            self._q[k] = w + c * (1 - self.Q(k + 1))
        return self._q[k]

    def C(self, k: int, err_mult: float = 1.0) -> float:
        """P(striker of stroke k wins | the stroke crossed the net): net error ruled out.
        err_mult scales the stroke's error rate (placement of the ball it is replying to)."""
        c, w, e = self.rates(k, err_mult)
        return (w + c * (1 - self.Q(k + 1))) / (1 - e * NET_ERROR_SHARE)

    def L(self, k: int, zone: str) -> tuple[float, float, float]:
        """Stroke k landed in `zone`.
        Returns (P striker wins, P reply crosses the net, P striker wins | reply crossed).
        Built from two branches so it is consistent by construction:
          no reply crossing (opponent can't touch it, or nets the reply) -> striker wins
          reply crosses                                                  -> 1 - C'(k+1)
        which equals w_hat + (1 - w_hat)(1 - Q'(k+1))."""
        _, w, e = self.rates(k)
        wm, em = ZONES[zone]
        w_hat = min(0.6, w * wm / (1 - e))                  # opponent can't reply | landed
        _, _, e_next = self.rates(k + 1, em)
        p_cross = (1 - w_hat) * (1 - e_next * NET_ERROR_SHARE)
        win_if_cross = 1 - self.C(k + 1, em)
        return (1 - p_cross) + p_cross * win_if_cross, p_cross, win_if_cross

    def L_waiting(self, k: int, zone: str, t: float) -> float:
        """Stroke k landed in `zone`, no reply has crossed the net t seconds later (Bayes)."""
        _, p_cross, win_if_cross = self.L(k, zone)
        s = reply_survival(t)
        return ((1 - p_cross) + p_cross * s * win_if_cross) / ((1 - p_cross) + p_cross * s)


NEUTRAL = RallyModel()


def rates(k: int) -> tuple[float, float, float]:
    return NEUTRAL.rates(k)


def Q(k: int) -> float:
    return NEUTRAL.Q(k)


def C(k: int, err_mult: float = 1.0) -> float:
    return NEUTRAL.C(k, err_mult)


def L(k: int, zone: str) -> tuple[float, float, float]:
    return NEUTRAL.L(k, zone)


def L_waiting(k: int, zone: str, t: float) -> float:
    return NEUTRAL.L_waiting(k, zone, t)


def serve_win_probs(theta_a: float, theta_b: float) -> tuple[float, float]:
    """(pa, pb): P(A wins a rally A serves), P(B wins a rally B serves) from the rally chain."""
    return RallyModel(theta_a, theta_b).Q(1), RallyModel(theta_b, theta_a).Q(1)


def zone_of(xy_m: tuple, receiver_side: str, hand: str = "R") -> str:
    """Name the landing zone from the receiving player's point of view (Pfeiffer's model)."""
    d = abs(xy_m[0] - NET_X) / NET_X
    y = xy_m[1] / TABLE_W                                  # 0 = far side, 1 = near (camera) side
    # a right-hander at the right end faces -x: forehand towards the camera; at the left end: far side
    fh_near = (receiver_side == "R") == (hand == "R")
    middle = abs(y - 0.5) < MIDDLE_HALF_WIDTH
    fh = (y > 0.5) == fh_near
    if d < SHORT_DEPTH:
        return "short middle" if middle else ("short forehand" if fh else "short backhand")
    if middle:
        return "close to the body"
    return "long forehand" if fh else "long backhand"


@dataclass
class OddsLog:
    t: int                 # clip-relative frame
    p: float               # P(server wins) right after this event
    text: str
    kind: str              # start | serve | shot | cross | point
    who: str = ""          # side of the player the event is credited to


def compute_odds(events: list[Event], point: Event | None, server_side: str, n_frames: int,
                 names: dict, fps: float = 120.0, return_timeout: float = 0.9,
                 hands: dict | None = None, model: RallyModel | None = None) -> tuple[np.ndarray, list[OddsLog]]:
    """Per-frame P(server wins) and the event log for the ticker.
    model: rally chain for this point (server/receiver strengths); neutral if omitted."""
    hands = hands or {"L": "R", "R": "R"}
    mdl = model or NEUTRAL
    srv = lambda side, p: p if side == server_side else 1 - p  # noqa: E731
    t_end = point.t if point is not None else n_frames

    # piecewise state over time: (t_start, kind, payload)
    states: list[tuple[int, str, tuple]] = [(0, "pre", ())]
    log = [OddsLog(0, mdl.Q(1), f"{names[server_side]} to serve", "start", server_side)]
    k = 0                      # strokes that have landed on the opponent's half so far
    served = False
    last_net: Event | None = None
    for e in events:
        if e.t >= t_end:
            break
        if e.kind == "bounce":
            if not served:                     # serve bounces on the server's own half first
                served = True
                continue
            k += 1
            hitter = other(e.side)
            zone = zone_of(e.xy_m, e.side, hands.get(e.side, "R"))
            states.append((e.t, "landed", (k, zone, hitter)))
            p = srv(hitter, mdl.L(k, zone)[0])
            sp = ""
            if last_net is not None and 0 < e.t - last_net.t < 0.5 * fps:
                sp = f", {abs(e.xy_m[0] - NET_X) / ((e.t - last_net.t) / fps):.0f} m/s"
            label = "Serve" if k == 1 else names[hitter]
            log.append(OddsLog(e.t, p, f"{label}: {zone}{sp}", "serve" if k == 1 else "shot", hitter))
        elif e.kind == "net" and served:
            hitter = other(e.side)
            last_net = e
            states.append((e.t, "crossed", (k + 1, hitter)))
            p = srv(hitter, mdl.C(k + 1))
            text = "Serve over the net" if k == 0 else f"{names[hitter]} gets it back"
            log.append(OddsLog(e.t, p, text, "cross", hitter))

    P = np.empty(n_frames)
    si = 0
    for t in range(n_frames):
        while si + 1 < len(states) and states[si + 1][0] <= t:
            si += 1
        t0, kind, pl = states[si]
        if kind == "pre":
            P[t] = srv(server_side, mdl.Q(1))
        elif kind == "crossed":
            kk, hitter = pl
            P[t] = srv(hitter, mdl.C(kk))
        else:
            kk, zone, hitter = pl
            P[t] = srv(hitter, mdl.L_waiting(kk, zone, (t - t0) / fps))
    if point is not None:
        win_p = 1.0 if point.side == server_side else 0.0
        P[point.t:] = win_p
        reason = point.info.get("reason", "") if point.info else ""
        log.append(OddsLog(point.t, win_p, f"Point {names[point.side]} ({reason})", "point", point.side))
    return P, log


def spring_smooth(target: np.ndarray, dt: float, tau: float = 0.15) -> np.ndarray:
    """Critically damped spring following `target` (sampled every dt seconds of OUTPUT time)."""
    w = 2.0 / tau
    x, v = float(target[0]), 0.0
    out = np.empty_like(target, dtype=float)
    for i, g in enumerate(target):
        a = w * w * (g - x) - 2 * w * v
        v += a * dt
        x += v * dt
        out[i] = x
    return np.clip(out, 0, 1)
