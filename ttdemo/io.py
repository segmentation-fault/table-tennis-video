"""OpenTTGames markup loading.

ball_markup.json:   {"<frame>": {"x": int, "y": int}}  (-1,-1 = ball not visible); sparse, only
                    windows around labelled events.
events_markup.json: {"<frame>": "bounce" | "net" | "empty_event"}
Videos are 1920x1080 @ 120 fps.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "openttgames"
FPS = 120.0


@dataclass
class Markup:
    name: str
    ball: dict[int, tuple[float, float]]          # visible only
    ball_frames: set[int]                          # labelled frames incl. invisible
    events: dict[int, str]
    video: Path = field(default=Path())

    def ball_array(self, f0: int, f1: int) -> np.ndarray:
        """(f1-f0, 2) array of GT ball px, NaN where unlabelled/invisible."""
        out = np.full((f1 - f0, 2), np.nan)
        for f, xy in self.ball.items():
            if f0 <= f < f1:
                out[f - f0] = xy
        return out


def load(name: str) -> Markup:
    d = DATA / name
    raw = json.loads((d / "ball_markup.json").read_text())
    ball, frames = {}, set()
    for k, v in raw.items():
        f = int(k)
        frames.add(f)
        if v["x"] >= 0 and v["y"] >= 0:
            ball[f] = (float(v["x"]), float(v["y"]))
    ev = {int(k): v for k, v in json.loads((d / "events_markup.json").read_text()).items()}
    return Markup(name, ball, frames, dict(sorted(ev.items())), d / f"{name}.mp4")


@dataclass
class Rally:
    video: str
    start: int
    end: int
    events: list[tuple[int, str]]

    @property
    def n_bounce(self) -> int:
        return sum(e == "bounce" for _, e in self.events)

    @property
    def n_net(self) -> int:
        return sum(e == "net" for _, e in self.events)


def split_rallies(m: Markup, gap_s: float = 1.5, pad_s: float = 0.5) -> list[Rally]:
    """Group labelled events into rallies separated by > gap_s without events."""
    evs = [(f, e) for f, e in m.events.items() if e != "empty_event"]
    rallies, cur = [], []
    for f, e in evs:
        if cur and f - cur[-1][0] > gap_s * FPS:
            rallies.append(cur)
            cur = []
        cur.append((f, e))
    if cur:
        rallies.append(cur)
    pad = int(pad_s * FPS)
    return [Rally(m.name, max(0, r[0][0] - pad), r[-1][0] + pad, r) for r in rallies]
