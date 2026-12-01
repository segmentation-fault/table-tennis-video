"""Classical ball detector for a fixed high-fps camera.

1. Candidates per frame: 3-frame difference (moving now, not a ghost of the previous/next
   frame) AND bright / low-saturation pixels (white ball on a dark blue/yellow scene),
   connected components filtered by size and elongation.
2. Tracking: constant-velocity Kalman filter with gating; candidate choice by distance to
   the prediction. Run forward and backward, keep the more confident observation per frame.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class DetectorParams:
    diff_thr: int = 15
    v_min: int = 105         # HSV value: ball is bright
    s_max: int = 110         # HSV saturation: ball is whitish
    area_min: int = 6
    area_max: int = 700
    max_elong: float = 5.0   # motion blur makes it elongated
    gate_px: float = 90.0    # max innovation once tracked
    max_miss: int = 6        # frames before the track is dropped
    roi_top: int = 150       # ignore ceiling lights


def read_frames(video: str, f0: int, f1: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    out = []
    for _ in range(f1 - f0):
        ok, img = cap.read()
        if not ok:
            break
        out.append(img)
    cap.release()
    return out


def candidates(prev, cur, nxt, p: DetectorParams) -> list[tuple[float, float, float]]:
    g = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (prev, cur, nxt)]
    d = np.minimum(cv2.absdiff(g[1], g[0]), cv2.absdiff(g[1], g[2]))
    hsv = cv2.cvtColor(cur, cv2.COLOR_BGR2HSV)
    m = (d > p.diff_thr) & (hsv[..., 2] > p.v_min) & (hsv[..., 1] < p.s_max)
    m[: p.roi_top] = False
    m = cv2.morphologyEx(m.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        a, w, h = st[i, cv2.CC_STAT_AREA], st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        if not (p.area_min <= a <= p.area_max):
            continue
        if max(w, h) / max(1, min(w, h)) > p.max_elong:
            continue
        fill = a / float(w * h)
        if fill < 0.3:
            continue
        x0, y0 = st[i, cv2.CC_STAT_LEFT], st[i, cv2.CC_STAT_TOP]
        v = float(hsv[y0:y0 + h, x0:x0 + w, 2][lab[y0:y0 + h, x0:x0 + w] == i].mean())
        out.append((float(cen[i, 0]), float(cen[i, 1]), v * fill))
    return out


class Kalman:
    def __init__(self, xy):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        self.kf.measurementMatrix = np.eye(2, 4, dtype=np.float32)
        self.kf.processNoiseCov = np.diag([1, 1, 25, 25]).astype(np.float32)
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 4
        self.kf.errorCovPost = np.diag([10, 10, 400, 400]).astype(np.float32)
        self.kf.statePost = np.array([[xy[0]], [xy[1]], [0], [0]], np.float32)

    def predict(self):
        return self.kf.predict()[:2, 0]

    def correct(self, xy):
        self.kf.correct(np.array([[xy[0]], [xy[1]]], np.float32))


def track(cands: list[list[tuple]], p: DetectorParams) -> np.ndarray:
    """Return (N,3): x, y, confidence (0 = no detection)."""
    N = len(cands)
    out = np.zeros((N, 3))
    kf, miss = None, 0
    for t in range(N):
        cs = cands[t]
        if kf is None:
            # initialise on a candidate that has a neighbour within gate in t-1 (moving object)
            if t > 0 and cs and cands[t - 1]:
                best = None
                for c in cs:
                    dmin = min(np.hypot(c[0] - q[0], c[1] - q[1]) for q in cands[t - 1])
                    if 3 < dmin < p.gate_px and (best is None or c[2] > best[2]):
                        best = c
                if best is not None:
                    kf, miss = Kalman(best[:2]), 0
                    out[t] = (best[0], best[1], 0.5)
            continue
        pred = kf.predict()
        if cs:
            dist = [np.hypot(c[0] - pred[0], c[1] - pred[1]) for c in cs]
            j = int(np.argmin(dist))
            if dist[j] < p.gate_px:
                kf.correct(cs[j][:2])
                out[t] = (cs[j][0], cs[j][1], 1.0 / (1.0 + dist[j] / 20.0))
                miss = 0
                continue
        miss += 1
        if miss > p.max_miss:
            kf = None
    return out


def all_candidates(frames: list[np.ndarray], p: DetectorParams | None = None) -> list[list[tuple]]:
    p = p or DetectorParams()
    cands = [[] for _ in frames]
    for t in range(1, len(frames) - 1):
        cands[t] = candidates(frames[t - 1], frames[t], frames[t + 1], p)
    return cands


def detect_from_candidates_kalman(cands, p: DetectorParams | None = None) -> np.ndarray:
    """Baseline: greedy Kalman forward/backward (kept for comparison)."""
    p = p or DetectorParams()
    fw = track(cands, p)
    bw = track(cands[::-1], p)[::-1]
    best = np.where((fw[:, 2] >= bw[:, 2])[:, None], fw, bw)
    xy = best[:, :2].copy()
    xy[best[:, 2] == 0] = np.nan
    return xy


# ---------------------------------------------------------------- tracklet approach
@dataclass
class Tracklet:
    t: list[int]
    xy: list[tuple[float, float]]
    misses: int = 0

    def predict(self, t_next: int) -> np.ndarray:
        p = np.array(self.xy[-1])
        if len(self.xy) >= 2:
            dt = self.t[-1] - self.t[-2]
            v = (np.array(self.xy[-1]) - np.array(self.xy[-2])) / max(1, dt)
            return p + v * (t_next - self.t[-1])
        return p

    @property
    def start(self):
        return self.t[0]

    @property
    def end(self):
        return self.t[-1]


def build_tracklets(cands, gate_first=80.0, gate=28.0, max_miss=2) -> list[Tracklet]:
    from scipy.optimize import linear_sum_assignment

    active: list[Tracklet] = []
    done: list[Tracklet] = []
    for t, cs in enumerate(cands):
        pts = np.array([c[:2] for c in cs]).reshape(-1, 2)
        matched_c = set()
        if active and len(pts):
            cost = np.full((len(active), len(pts)), 1e6)
            for i, tr in enumerate(active):
                pr = tr.predict(t)
                d = np.hypot(*(pts - pr).T)
                g = gate_first if len(tr.t) < 2 else gate + 4.0 * tr.misses
                cost[i, d < g] = d[d < g]
            r, c = linear_sum_assignment(cost)
            for i, j in zip(r, c):
                if cost[i, j] < 1e6:
                    active[i].t.append(t)
                    active[i].xy.append(tuple(pts[j]))
                    active[i].misses = 0
                    matched_c.add(j)
        still = []
        for tr in active:
            if tr.t[-1] != t:
                tr.misses += 1
            (still if tr.misses <= max_miss else done).append(tr)
        active = still
        for j in range(len(pts)):
            if j not in matched_c:
                active.append(Tracklet([t], [tuple(pts[j])]))
    return done + active


def tracklet_score(tr: Tracklet, min_len=5, min_speed=1.5) -> float:
    n = len(tr.t)
    if n < min_len:
        return 0.0
    t = np.array(tr.t, float)
    xy = np.array(tr.xy)
    span = t[-1] - t[0]
    steps = np.hypot(*np.diff(xy, axis=0).T) / np.diff(t)
    speed = float(np.median(steps))
    if speed < min_speed:
        return 0.0
    # ballistic between bounces/hits: quadratic fits on short sliding windows; the median
    # window residual ignores the few windows that straddle a bounce or a hit.
    w = 7
    if n >= w:
        res = []
        for i in range(0, n - w + 1, 2):
            tt, pp = t[i:i + w], xy[i:i + w]
            rx = pp[:, 0] - np.polyval(np.polyfit(tt, pp[:, 0], 2), tt)
            ry = pp[:, 1] - np.polyval(np.polyfit(tt, pp[:, 1], 2), tt)
            res.append(np.sqrt(np.mean(rx ** 2 + ry ** 2)))
        resid = float(np.median(res))
    else:
        rx = xy[:, 0] - np.polyval(np.polyfit(t, xy[:, 0], 2), t)
        ry = xy[:, 1] - np.polyval(np.polyfit(t, xy[:, 1], 2), t)
        resid = float(np.sqrt(np.mean(rx ** 2 + ry ** 2)))
    smooth = 1.0 / (1.0 + (resid / 3.0) ** 2)
    density = n / (span + 1)
    return n * density * smooth * min(1.0, speed / 8.0)


def select_tracklets(trs: list[Tracklet], overlap=15, min_score=12.0) -> list[Tracklet]:
    """Weighted interval scheduling: max total score, intervals may overlap by <= overlap frames
    (a hit makes consecutive ball tracklets overlap briefly)."""
    trs = [tr for tr in trs if tracklet_score(tr) >= min_score]
    trs.sort(key=lambda tr: tr.end)
    ends = [tr.end for tr in trs]
    import bisect

    best = [0.0] * (len(trs) + 1)
    choice = [False] * len(trs)
    prev = []
    for i, tr in enumerate(trs):
        prev.append(bisect.bisect_right(ends, tr.start + overlap - 1, 0, i))
    for i, tr in enumerate(trs):
        take = tracklet_score(tr) + best[prev[i]]
        if take > best[i]:
            best[i + 1], choice[i] = take, True
        else:
            best[i + 1] = best[i]
    out, i = [], len(trs) - 1
    while i >= 0:
        if choice[i] and tracklet_score(trs[i]) + best[prev[i]] >= best[i]:
            out.append(trs[i])
            i = prev[i] - 1
        else:
            i -= 1
    return out[::-1]


def detect_from_candidates(cands, p: DetectorParams | None = None, max_gap=6) -> np.ndarray:
    N = len(cands)
    xy = np.full((N, 2), np.nan)
    # fill highest-scoring tracklets first so they win any overlap
    for tr in sorted(select_tracklets(build_tracklets(cands)), key=tracklet_score, reverse=True):
        for t, pt in zip(tr.t, tr.xy):
            if np.isnan(xy[t, 0]):
                xy[t] = pt
    # interpolate short gaps
    have = np.where(~np.isnan(xy[:, 0]))[0]
    for a, b in zip(have[:-1], have[1:]):
        if 1 < b - a <= max_gap:
            for t in range(a + 1, b):
                w = (t - a) / (b - a)
                xy[t] = (1 - w) * xy[a] + w * xy[b]
    return xy


def detect_ball(frames: list[np.ndarray], p: DetectorParams | None = None) -> np.ndarray:
    """(N,2) px per frame, NaN where not found."""
    return detect_from_candidates(all_candidates(frames, p), p)
