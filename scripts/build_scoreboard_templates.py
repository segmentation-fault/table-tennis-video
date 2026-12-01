"""Build scoreboard digit templates from labelled frames of test_4; evaluate on test_5 (held out).

Labels were read by eye from contact sheets of the umpire's board:
(points_left, points_right, games_left, games_right).
"""
import sys
from collections import defaultdict
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ttdemo.io import DATA  # noqa: E402
from ttdemo.scoreboard import Templates, _ink, locate_cards, read_frame, read_window  # noqa: E402

TRAIN = {  # test_4
    1400: (0, 1, 0, 0), 2600: (0, 2, 0, 0), 5000: (2, 2, 0, 0), 6200: (3, 2, 0, 0), 8600: (4, 2, 0, 0),
    11000: (4, 3, 0, 0), 12200: (4, 4, 0, 0), 13400: (5, 4, 0, 0), 14600: (6, 4, 0, 0), 17000: (7, 5, 0, 0),
    19400: (8, 5, 0, 0), 20600: (9, 5, 0, 0), 21800: (10, 5, 0, 0), 23000: (10, 6, 0, 0),
    26600: (11, 6, 0, 0), 30200: (0, 0, 0, 1), 33800: (1, 2, 0, 1),
}
TEST = {  # test_5 (never used for templates)
    680: (0, 0, 0, 0), 1640: (1, 0, 0, 0), 2600: (1, 1, 0, 0), 4520: (2, 1, 0, 0), 5960: (3, 1, 0, 0),
    7400: (4, 1, 0, 0), 8360: (4, 2, 0, 0), 9800: (4, 2, 0, 0), 11240: (4, 2, 0, 0),
}


def build() -> Templates:
    cap = cv2.VideoCapture(str(DATA / "test_4" / "test_4.mp4"))
    big, small = defaultdict(list), defaultdict(list)
    for f0, lab in TRAIN.items():
        for f in range(f0 - 36, f0 + 37, 12):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            loc = locate_cards(img) if ok else None
            if loc is None:
                continue
            (bl, br), (sl, sr) = loc
            big[str(lab[0])].append(_ink(bl, True))
            big[str(lab[1])].append(_ink(br, True))
            small[str(lab[2])].append(_ink(sl, False))
            small[str(lab[3])].append(_ink(sr, False))
    return Templates(dict(big), dict(small))


if __name__ == "__main__":
    T = build()
    T.save()
    print("templates:", {k: len(v) for k, v in sorted(T.big.items(), key=lambda kv: int(kv[0]))},
          "games:", {k: len(v) for k, v in T.small.items()})
    cap = cv2.VideoCapture(str(DATA / "test_5" / "test_5.mp4"))
    ok_frames = tot = 0
    for f0, lab in TEST.items():
        for f in range(f0 - 30, f0 + 31, 6):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            r = read_frame(img, T)
            tot += 1
            ok_frames += r == lab
        r, agree, n = read_window(str(DATA / "test_5" / "test_5.mp4"), f0 - 60, f0 + 60, T)
        print(f"test_5 @{f0}: truth {lab} read {r} (agreement {agree:.0%} of {n} frames)")
    print(f"held-out single-frame accuracy: {ok_frames}/{tot}")
