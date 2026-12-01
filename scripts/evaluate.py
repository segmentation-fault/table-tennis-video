"""Evaluate ball detection against OpenTTGames GT on the configured clips."""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ttdemo.io import ROOT, load  # noqa: E402
from ttdemo.events import detect_events, referee  # noqa: E402
from ttdemo.fix import apply_gt_fixes  # noqa: E402
from ttdemo.geometry import Table  # noqa: E402
from ttdemo.perception import all_candidates, detect_from_candidates, read_frames  # noqa: E402

CACHE = ROOT / "out" / "cache"


def clip_candidates(c, force=False):
    """Candidates are the slow part (full-res frame reads); cache them per clip."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{c['id']}_cands.pkl"
    if f.exists() and not force:
        return pickle.loads(f.read_bytes())
    m = load(c["video"])
    cands = all_candidates(read_frames(str(m.video), c["start"], c["end"]))
    f.write_bytes(pickle.dumps(cands))
    return cands


def score(det, m, f0, f1, tol=10.0):
    gt = m.ball_array(f0, f1)
    labelled = np.array([f in m.ball_frames for f in range(f0, f1)])
    vis = ~np.isnan(gt[:, 0])
    found = ~np.isnan(det[:, 0])
    err = np.hypot(*(det - gt).T)
    tp = vis & found & (err < tol)
    return dict(gt_visible=int(vis.sum()), recall=tp.sum() / max(1, vis.sum()),
                wrong=int((vis & found & (err >= tol)).sum()),
                missed=int((vis & ~found).sum()),
                fp_when_invisible=int((labelled & ~vis & found).sum()),
                rmse=float(np.sqrt(np.mean(err[tp] ** 2))) if tp.any() else float("nan"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", nargs="*")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config" / "clips.yaml").read_text())
    for c in cfg["clips"]:
        if a.clip and c["id"] not in a.clip:
            continue
        m = load(c["video"])
        det = detect_from_candidates(clip_candidates(c, a.force))
        np.save(CACHE / f"{c['id']}_det.npy", det)
        s = score(det, m, c["start"], c["end"])
        print(c["id"], "ball:", {k: (round(float(v), 3) if isinstance(v, float) else v) for k, v in s.items()})

        table = Table(cfg["table_corners"][c["video"]])
        fixed, rep = apply_gt_fixes(det, m, c["start"])
        print("   fixes:", rep)
        s0 = c["start"]
        gt = [(f, e) for f, e in m.events.items() if s0 <= f < c["end"] and e != "empty_event"]
        for label, xy in [("auto", det), ("fixed", fixed)]:
            ev = detect_events(xy, table)
            pr = []
            for kind in ("bounce", "net"):
                g = [f for f, e in gt if e == kind]
                d = [e.t + s0 for e in ev if e.kind == kind]
                tp = sum(any(abs(x - y) <= 6 for y in d) for x in g)
                pr.append(f"{kind} {tp}/{len(g)} GT found, {len(d)} detected")
            pt = referee(ev, c["server_side"], len(xy))
            win = None if pt is None else ("server" if pt.side == c["server_side"] else "receiver")
            ok = "OK" if win == c["winner"] else "MISMATCH"
            print(f"   events[{label}]: {'; '.join(pr)} | referee: {win} "
                  f"({None if pt is None else pt.info['reason']} @ {None if pt is None else pt.t + s0}) {ok}")
