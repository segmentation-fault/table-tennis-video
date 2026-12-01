"""Read the umpire's flip-card scoreboard: big cards = points, small magenta cards = games.

Pipeline per frame: search window -> white, low-saturation card blobs -> the two big cards side by side
(left card = left player) -> binarised ink resized to a fixed grid -> nearest template by normalised
correlation. "10" and "11" are single cards, so they are classes of their own. The small magenta
game cards just outside the big cards are read the same way.
A score is reported per time window by majority vote over many frames, so a hand in front of the
board or a card mid-flip does not change the reading; low-agreement windows are reported as None.

Templates are built from labelled frames of ONE video (see scripts/build_scoreboard_templates.py) and
evaluated on another.
"""
from __future__ import annotations

import pickle
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

SEARCH = (780, 420, 1080, 600)        # x0, y0, x1, y1 in the 1920x1080 frame
GRID = (20, 28)                       # template size (w, h)
TEMPLATES = Path(__file__).resolve().parents[1] / "config" / "scoreboard_templates.pkl"


def _ink(card: np.ndarray, dark_ink: bool = True) -> np.ndarray:
    """Binarised digit, normalised for position and scale: ink blobs touching the card border
    (edges, shadows) are dropped, the rest is cropped to its bounding box, padded to the grid's
    aspect ratio (so a '1' stays narrow) and resized. Returns a zero-mean unit-norm vector."""
    g = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (card.shape[1] * 4, card.shape[0] * 4), interpolation=cv2.INTER_CUBIC)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    mode = cv2.THRESH_BINARY_INV if dark_ink else cv2.THRESH_BINARY
    _, b = cv2.threshold(g, 0, 255, mode + cv2.THRESH_OTSU)
    n, lab, st, _ = cv2.connectedComponentsWithStats(b)
    H, W = b.shape
    keep = np.zeros_like(b)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        touches = x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1
        if a < 0.01 * H * W or (touches and h < 0.5 * H) or w > 0.95 * W or h > 0.97 * H:
            continue
        keep[lab == i] = 255
    ys, xs = np.nonzero(keep)
    if len(xs) == 0:
        return np.zeros((GRID[1], GRID[0]), np.float32)
    d = keep[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = d.shape
    target_w = int(round(h * GRID[0] / GRID[1]))
    if w < target_w:                              # pad width, keep the digit centred
        p = (target_w - w) // 2
        d = cv2.copyMakeBorder(d, 0, 0, p, target_w - w - p, cv2.BORDER_CONSTANT, value=0)
    else:                                         # wide (two-digit card): pad height
        target_h = int(round(w * GRID[1] / GRID[0]))
        p = (target_h - h) // 2
        d = cv2.copyMakeBorder(d, p, target_h - h - p, 0, 0, cv2.BORDER_CONSTANT, value=0)
    v = cv2.resize(d, GRID, interpolation=cv2.INTER_AREA).astype(np.float32)
    v -= v.mean()
    nv = np.linalg.norm(v)
    return v / nv if nv > 0 else v


def locate_cards(frame: np.ndarray):
    """Return ((big_L, big_R), (small_L, small_R)) crops, or None if the board is not found.
    Anchors: the two magenta game cards (distinctive colour, same height, ~60 px apart);
    the two big white point cards fill the gap between them."""
    x0, y0, x1, y1 = SEARCH
    roi = frame[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    m = (((hsv[..., 0] >= 135) | (hsv[..., 0] <= 5)) & (hsv[..., 1] > 70) & (hsv[..., 2] > 60))
    n, _, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8) * 255)
    blobs = [tuple(int(v) for v in st[i]) for i in range(1, n)
             if 6 <= st[i, 2] <= 20 and 10 <= st[i, 3] <= 24 and st[i, 4] >= 40]
    pair = None
    for a in blobs:
        for b in blobs:
            gap = b[0] - (a[0] + a[2])
            if 35 <= gap <= 75 and abs(a[1] - b[1]) <= 4 and abs(a[3] - b[3]) <= 4:
                if pair is None or a[4] + b[4] > pair[0][4] + pair[1][4]:
                    pair = (a, b)
    if pair is None:
        return None
    a, b = pair
    top = min(a[1], b[1])
    hb = int(round(1.62 * max(a[3], b[3])))          # big cards are ~1.7x the game cards (minus border)
    xl, xr = a[0] + a[2] + 1, b[0] - 1
    mid = (xl + xr) // 2
    big = [roi[top + 2:top + hb, xl + 2:mid - 1], roi[top + 2:top + hb, mid + 2:xr - 1]]
    small = [roi[a[1] + 1:a[1] + a[3] - 1, a[0] + 1:a[0] + a[2] - 1],
             roi[b[1] + 1:b[1] + b[3] - 1, b[0] + 1:b[0] + b[2] - 1]]
    return big, small


@dataclass
class Templates:
    big: dict      # label -> list of ink vectors
    small: dict

    @staticmethod
    def load(path: Path = TEMPLATES) -> "Templates":
        return pickle.loads(path.read_bytes())

    def save(self, path: Path = TEMPLATES):
        path.write_bytes(pickle.dumps(self))


def classify(crop: np.ndarray, temps: dict, dark_ink: bool = True) -> tuple[str | None, float]:
    if crop is None or crop.size == 0 or min(crop.shape[:2]) < 6:
        return None, 0.0
    v = _ink(crop, dark_ink)
    best, bs = None, -1.0
    for lab, vs in temps.items():
        s = max(float((v * t).sum()) for t in vs)
        if s > bs:
            best, bs = lab, s
    return best, bs


def read_frame(frame: np.ndarray, T: Templates, min_corr: float = 0.6):
    """(points_L, points_R, games_L, games_R) as ints, or None when the board is unreadable."""
    loc = locate_cards(frame)
    if loc is None:
        return None
    big, small = loc
    out = []
    for crop, temps, dark in ((big[0], T.big, True), (big[1], T.big, True),
                              (small[0], T.small, False), (small[1], T.small, False)):
        lab, s = classify(crop, temps, dark)
        if lab is None or s < min_corr:
            return None
        out.append(int(lab))
    return tuple(out)


def read_window(video: str, f0: int, f1: int, T: Templates, step: int = 6, min_agree: float = 0.6):
    """Majority vote over frames f0..f1. Returns (reading or None, agreement, n_readable)."""
    cap = cv2.VideoCapture(video)
    votes = Counter()
    n = 0
    for f in range(f0, f1, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        n += 1
        r = read_frame(img, T)
        if r is not None:
            votes[r] += 1
    cap.release()
    if not votes:
        return None, 0.0, n
    r, k = votes.most_common(1)[0]
    agree = k / max(1, n)
    return (r if agree >= min_agree else None), agree, n
