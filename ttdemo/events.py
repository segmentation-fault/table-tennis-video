"""Game events from a 2D ball trajectory + a tiny rule-based referee.

Events (clip-relative frame indices):
  bounce : image-y local maximum (ball moving down, then up) on/near the table top
  net    : ball crosses the net's image x while above the table (OpenTTGames 'net' = crossing)
  hit    : horizontal direction reversal away from the net (a player played the ball)

The referee walks the events and decides who lost the point:
  - bounce on the same side twice in a row (no crossing in between) -> player on that side loses
    (covers 'into the net and back' and 'failed to return a ball that bounced on my side')
  - crossing with no bounce on the far side within `out_timeout` -> hitter loses (long / wide)
  - bounce on the receiving side and no crossing back within `return_timeout` -> that side loses
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import NET_X, TABLE_L, TABLE_W, Table


@dataclass
class Event:
    t: int
    kind: str                     # bounce | net | hit | point
    side: str = ""                # L/R: table half (bounce), destination half (net), hitter side (hit)
    xy_px: tuple = ()
    xy_m: tuple = ()              # table coords for bounces
    info: dict | None = None


def _smooth(xy: np.ndarray, k: int = 3) -> np.ndarray:
    out = xy.copy()
    for d in range(2):
        v = xy[:, d]
        ok = ~np.isnan(v)
        s = np.convolve(np.where(ok, v, 0), np.ones(k), "same")
        n = np.convolve(ok.astype(float), np.ones(k), "same")
        out[:, d] = np.where(ok & (n > 0), s / np.maximum(n, 1), np.nan)
    return out


def detect_events(xy: np.ndarray, table: Table, min_gap: int = 8) -> list[Event]:
    xy = _smooth(xy)
    N = len(xy)
    vy = np.full(N, np.nan)
    vx = np.full(N, np.nan)
    vy[1:-1] = (xy[2:, 1] - xy[:-2, 1]) / 2
    vx[1:-1] = (xy[2:, 0] - xy[:-2, 0]) / 2
    net_x = float(table.net_px[:, 0].mean())
    table_top_y = float(table.corners[:, 1].min())
    table_bot_y = float(table.corners[:, 1].max())
    ev: list[Event] = []

    # bounces: vy changes from + (down) to - (up), lowest point on the table top (+ small margin
    # because the ball centre sits a radius above the surface and the far edge is foreshortened)
    for t in range(2, N - 2):
        if np.isnan(vy[t - 2:t + 3]).any():
            continue
        if vy[t - 2] > 0.8 and vy[t - 1] > 0 and vy[t + 1] < 0 and vy[t + 2] < -0.8 and xy[t, 1] >= xy[t - 1, 1] and xy[t, 1] >= xy[t + 1, 1]:
            # a racket hit also flips vy; a bounce keeps the horizontal direction
            vb = np.nanmean(vx[max(0, t - 4):t - 1])
            va = np.nanmean(vx[t + 2:t + 5])
            if np.isnan(vb) or np.isnan(va) or vb * va <= 0:
                continue
            p = xy[t]
            if not table.contains_px(p, margin_px=30):
                continue
            m = table.to_table([p])[0]
            m = (float(np.clip(m[0], 0, TABLE_L)), float(np.clip(m[1], 0, TABLE_W)))
            if ev and ev[-1].kind == "bounce" and t - ev[-1].t < min_gap:
                continue
            ev.append(Event(t, "bounce", "L" if m[0] < NET_X else "R", tuple(p), m))

    # net crossings (above table height in the image, i.e. not a ball rolling on the floor)
    for t in range(1, N):
        a, b = xy[t - 1, 0], xy[t, 0]
        if np.isnan(a) or np.isnan(b):
            continue
        if (a - net_x) * (b - net_x) < 0 and xy[t, 1] < table_bot_y + 10 and xy[t, 1] > table_top_y - 450:
            ev.append(Event(t, "net", "R" if b > a else "L", tuple(xy[t])))
    ev = _debounce_net(ev)

    # hits: vx sign reversal, sustained, away from the net
    sgn = np.sign(np.where(np.abs(vx) > 1.5, vx, 0))
    last = 0
    for t in range(3, N - 3):
        if sgn[t - 3] != 0 and sgn[t - 3] == sgn[t - 2] and sgn[t + 2] == sgn[t + 3] and sgn[t + 2] == -sgn[t - 2]:
            if abs(xy[t, 0] - net_x) > 250 and t - last > 10:
                last = t
                ev.append(Event(t, "hit", "L" if xy[t, 0] < net_x else "R", tuple(xy[t])))
    ev.sort(key=lambda e: (e.t, e.kind))
    return ev


def _debounce_net(ev: list[Event], window: int = 12) -> list[Event]:
    """A ball clipping the net (or perspective jitter at the net line) crosses back and forth.
    Collapse each burst of crossings: an even count cancels, an odd count keeps the last one."""
    nets = [e for e in ev if e.kind == "net"]
    rest = [e for e in ev if e.kind != "net"]
    kept, burst = [], []
    for e in nets:
        if burst and e.t - burst[-1].t > window:
            if len(burst) % 2:
                kept.append(burst[-1])
            burst = []
        burst.append(e)
    if burst and len(burst) % 2:
        kept.append(burst[-1])
    return rest + kept


def other(s: str) -> str:
    return "R" if s == "L" else "L"


def referee(ev: list[Event], server_side: str, n_frames: int, fps: float = 120.0,
            out_timeout: float = 0.6, return_timeout: float = 0.9) -> Event | None:
    """Walk events in time order; return a 'point' event (side = winner's side, info.reason)
    at the first moment the rules decide the point, or None if undecided within the clip."""
    t_out, t_ret = int(out_timeout * fps), int(return_timeout * fps)
    last_bounce: Event | None = None
    last_cross: Event | None = None      # crossing since the last bounce
    serve_own_bounce_done = False
    for e in [x for x in ev if x.kind in ("bounce", "net")]:
        # timeouts that expired before this event
        if last_cross is not None and e.t - last_cross.t > t_out:
            return Event(last_cross.t + t_out, "point", last_cross.side, info={"reason": "long / missed the table"})
        if last_cross is None and last_bounce is not None and serve_own_bounce_done and e.t - last_bounce.t > t_ret:
            return Event(last_bounce.t + t_ret, "point", other(last_bounce.side), info={"reason": "not returned"})
        if e.kind == "net":
            last_cross = e
            continue
        if not serve_own_bounce_done:          # serve: first bounce on server's own half
            serve_own_bounce_done = True
            last_bounce, last_cross = e, None
            continue
        if last_cross is None and last_bounce is not None and e.side == last_bounce.side:
            return Event(e.t, "point", other(e.side), info={"reason": "double bounce / did not cross"})
        last_bounce, last_cross = e, None
    if last_cross is not None and last_cross.t + t_out < n_frames:
        return Event(last_cross.t + t_out, "point", last_cross.side, info={"reason": "long / missed the table"})
    if last_cross is None and last_bounce is not None and last_bounce.t + t_ret < n_frames:
        return Event(last_bounce.t + t_ret, "point", other(last_bounce.side), info={"reason": "not returned"})
    return None
