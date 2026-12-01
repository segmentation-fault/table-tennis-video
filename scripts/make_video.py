"""Render the LinkedIn demo video.

python scripts/make_video.py                      # full render -> out/tt_live_odds.mp4
python scripts/make_video.py --debug              # + GT ball (red cross) and raw auto detection (yellow box)
python scripts/make_video.py --stills 0.3 0.8     # PNG previews at fractions of each rally (no video)
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ttdemo.io import FPS, ROOT  # noqa: E402
from ttdemo.odds import spring_smooth  # noqa: E402
from ttdemo.pipeline import ClipData, prepare_clip  # noqa: E402
from ttdemo import render as R  # noqa: E402

OUT_FPS = 30
SLOWMO = 0.5            # rally playback speed
HOLD_S = 1.4            # hold on the decided point
INTRO_S, OUTRO_S = 2.6, 5.0
FADE_N = 8


def schedule(clip: ClipData) -> list[tuple[int, str]]:
    """Source frame (clip-relative) per output frame + speed label."""
    first = next((e.t for e in clip.events), 0)
    slow_from = max(0, first - int(0.9 * FPS))            # include the toss
    end = clip.n - 1 if clip.point is None else min(clip.n - 1, clip.point.t + int(0.35 * FPS))
    real_step = FPS / OUT_FPS                             # 4 source frames per output frame
    slow_step = real_step * SLOWMO
    out, t = [], 0.0
    while t < slow_from:
        out.append((int(t), "REAL SPEED"))
        t += real_step
    t = float(slow_from)
    while t <= end:
        out.append((int(t), f"{SLOWMO:g}× SLOW MOTION".replace("0.5", "½")))
        t += slow_step
    out += [(end, "")] * int(HOLD_S * OUT_FPS)
    return out


class FrameReader:
    """Sequential reader for non-decreasing source frame requests."""

    def __init__(self, video: str, f0: int):
        self.cap = cv2.VideoCapture(video)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        self.pos = -1
        self.img = None

    def get(self, t: int) -> np.ndarray:
        while self.pos < t:
            ok, img = self.cap.read()
            if not ok:
                break
            self.img, self.pos = img, self.pos + 1
        return self.img


def render_clip(clip: ClipData, idx: int, n: int, debug: bool):
    sched = schedule(clip)
    pl = clip.p_left()
    target = np.array([pl[t] for t, _ in sched])
    disp = spring_smooth(target, 1.0 / OUT_FPS, tau=0.16)
    reader = FrameReader(str(clip.markup.video), clip.f0)
    hist = []
    for k, (t, label) in enumerate(sched):
        img = reader.get(t)
        if not hist or hist[-1][0] != t:
            hist.append((t, float(disp[k])))
        a_tab = min(1.0, k / 12)
        frame = R.compose_frame(clip, img, t, float(disp[k]), hist, idx, n,
                                label or "POINT DECIDED", a_tab, debug)
        a = min(1.0, (k + 1) / FADE_N, (len(sched) - k) / FADE_N)
        yield R.fade(frame, a)


def intro(bg) -> list:
    c = R.card(bg, "COMPUTER VISION  ·  TABLE TENNIS",
               ["Can a camera", "call the odds?"],
               ["Ball tracking → bounce detection → a live", "Markov-chain price for every point."],
               "Footage: OpenTTGames dataset (OSAI), CC BY-NC-SA 4.0")
    n = int(INTRO_S * OUT_FPS)
    return [R.fade(c, min(1.0, (k + 1) / FADE_N, (n - k) / FADE_N)) for k in range(n)]


def outro(bg, stats: str) -> list:
    c = R.card(bg, "HOW IT WORKS", ["Pixels to", "probabilities"],
               ["• Track the ball: frame differencing +",
                "   trajectory selection (classical CV, no GPU)",
                "• Detect bounces, net crossings and the",
                "   point winner from the 2D trajectory",
                "• Map bounces onto the table (homography)",
                "   and price the point with a Markov chain",
                "   on published elite-match rates",
                "• Read the score off the umpire's board and",
                "   price game + match as one Markov chain",
                "   from an assumed pre-match prior",
                "",
                stats,
                "A demo, not a product. Not calibrated to these players."],
               "Footage & labels: OpenTTGames dataset (OSAI), CC BY-NC-SA 4.0")
    n = int(OUTRO_S * OUT_FPS)
    return [R.fade(c, min(1.0, (k + 1) / FADE_N, (n - k) / FADE_N)) for k in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--stills", nargs="*", type=float)
    ap.add_argument("--out", default=str(ROOT / "out" / "tt_live_odds.mp4"))
    ap.add_argument("--clips", nargs="*")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config" / "clips.yaml").read_text())
    cl = [c for c in cfg["clips"] if not a.clips or c["id"] in a.clips]
    clips = [prepare_clip(c, cfg) for c in cl]
    ok = sum(c.auto_recall[0] for c in clips)
    tot = sum(c.auto_recall[1] for c in clips)
    for c in clips:
        print(f"{c.cfg['id']}: {c.fix}; auto recall {c.auto_recall[0]}/{c.auto_recall[1]}; "
              f"point={None if c.point is None else (c.point.t + c.f0, c.point.side)}")
    stats = f"Ball found automatically in {100 * ok / tot:.0f}% of labelled frames."
    print(stats)

    outdir = Path(a.out).parent
    outdir.mkdir(parents=True, exist_ok=True)
    if a.stills is not None:
        for i, c in enumerate(clips):
            frames = list(render_clip(c, i, len(clips), a.debug))
            for fr in a.stills or [0.5]:
                k = min(len(frames) - 1, int(fr * len(frames)))
                p = outdir / f"still_{c.cfg['id']}_{int(fr * 100):02d}.png"
                frames[k].convert("RGB").save(p)
                print("wrote", p)
        bg = FrameReader(str(clips[0].markup.video), clips[0].f0).get(0)
        intro(bg)[FADE_N + 2].convert("RGB").save(outdir / "still_intro.png")
        outro(bg, stats)[FADE_N + 2].convert("RGB").save(outdir / "still_outro.png")
        return

    import imageio_ffmpeg

    w = imageio_ffmpeg.write_frames(a.out, (R.W, R.H), fps=OUT_FPS, codec="libx264", macro_block_size=1,
                                    pix_fmt_out="yuv420p",
                                    output_params=["-crf", "18", "-preset", "slow", "-movflags", "+faststart"])
    w.send(None)
    bg = FrameReader(str(clips[0].markup.video), clips[0].f0).get(0)
    nfr = 0

    def send(img):
        nonlocal nfr
        w.send(np.ascontiguousarray(np.asarray(img.convert("RGB"))))
        nfr += 1

    for fr in intro(bg):
        send(fr)
    for i, c in enumerate(clips):
        for fr in render_clip(c, i, len(clips), a.debug):
            send(fr)
    for fr in outro(bg, stats):
        send(fr)
    w.close()
    print(f"wrote {a.out}: {nfr} frames, {nfr / OUT_FPS:.1f} s")


if __name__ == "__main__":
    main()
