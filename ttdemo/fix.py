"""'Manual fixes': patch automatic ball detections with OpenTTGames ground truth.

Where GT says the ball is visible and our detection is missing or more than tol px off, use GT.
Where GT says the ball is not visible, drop our detection. Unlabelled frames keep ours.
Every patch is counted so we know (and can state) how much was fixed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .io import Markup


@dataclass
class FixReport:
    frames: int
    gt_labelled: int
    replaced_wrong: int
    filled_missing: int
    removed_invisible: int
    trimmed_after_point: int

    @property
    def patched(self) -> int:
        return self.replaced_wrong + self.filled_missing + self.removed_invisible

    def __str__(self) -> str:
        return (f"{self.patched}/{self.gt_labelled} labelled frames patched "
                f"(wrong={self.replaced_wrong}, missing={self.filled_missing}, "
                f"ghost={self.removed_invisible}); trimmed after point: {self.trimmed_after_point}")


def apply_gt_fixes(det: np.ndarray, m: Markup, f0: int, tol: float = 10.0,
                   point_over: int | None = None) -> tuple[np.ndarray, FixReport]:
    """det: (N,2) for frames f0..f0+N-1. point_over: clip-relative frame after which the
    ball is no longer in play (detections dropped)."""
    out = det.copy()
    N = len(det)
    wrong = missing = ghost = 0
    labelled = 0
    for t in range(N):
        f = f0 + t
        if f not in m.ball_frames:
            continue
        labelled += 1
        if f in m.ball:
            g = np.array(m.ball[f])
            if np.isnan(out[t, 0]):
                missing += 1
                out[t] = g
            elif np.hypot(*(out[t] - g)) > tol:
                wrong += 1
                out[t] = g
        elif not np.isnan(out[t, 0]):
            ghost += 1
            out[t] = np.nan
    out = interpolate_gaps(out)
    trimmed = 0
    if point_over is not None and point_over < N:
        trimmed = int((~np.isnan(out[point_over:, 0])).sum())
        out[point_over:] = np.nan
    return out, FixReport(N, labelled, wrong, missing, ghost, trimmed)


def interpolate_gaps(xy: np.ndarray, max_gap: int = 3) -> np.ndarray:
    out = xy.copy()
    have = np.where(~np.isnan(out[:, 0]))[0]
    for a, b in zip(have[:-1], have[1:]):
        if 1 < b - a <= max_gap + 1:
            for t in range(a + 1, b):
                w = (t - a) / (b - a)
                out[t] = (1 - w) * out[a] + w * out[b]
    return out
