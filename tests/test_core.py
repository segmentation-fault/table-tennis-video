import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ttdemo.events import Event, detect_events, referee  # noqa: E402
from ttdemo.geometry import NET_X, TABLE_L, TABLE_W, Table, order_corners  # noqa: E402
from ttdemo.odds import C, L, L_waiting, Q, ZONES, compute_odds, spring_smooth, zone_of  # noqa: E402

CORNERS = [[516, 629], [1279, 632], [1427, 732], [364, 741]]  # test_4


def test_homography_maps_corners():
    t = Table(CORNERS)
    m = t.to_table(CORNERS)
    assert np.allclose(m, [[0, 0], [TABLE_L, 0], [TABLE_L, TABLE_W], [0, TABLE_W]], atol=1e-3)
    back = t.to_image(m)
    assert np.allclose(back, CORNERS, atol=1e-2)


def test_order_corners_is_permutation_invariant():
    q = np.array(CORNERS, float)
    assert np.allclose(order_corners(q[[2, 0, 3, 1]]), q)


def synthetic_rally(table: Table, server="L"):
    """Ball bouncing on alternating halves: parabolic arcs in table coords projected to the image."""
    # each shot: hit off the table end at height 0.3 m -> bounce on the far half -> rises to the
    # opponent, who hits it back (direction reversal = hit, not a bounce)
    shots = [(-0.3, 2.0, 3.0), (3.0, 0.8, -0.3), (-0.3, 2.2, 3.0)]
    pts = []
    for x0, xb, x1 in shots:
        for a, b, z0, z1 in [(x0, xb, 0.3, 0.0), (xb, x1, 0.0, 0.3)]:
            n = 20
            for k in range(n):
                u = k / n
                x = a + (b - a) * u
                z = z0 + (z1 - z0) * u + 0.15 * 4 * u * (1 - u)   # parabolic arc
                px = table.to_image([[x, TABLE_W / 2]])[0]
                pts.append((px[0], px[1] - z * 260))              # crude: lift in image y
    return np.array(pts)


def test_bounces_detected_on_synthetic_arcs():
    t = Table(CORNERS)
    xy = synthetic_rally(t)
    ev = detect_events(xy, t)
    b = [e for e in ev if e.kind == "bounce"]
    n = [e for e in ev if e.kind == "net"]
    assert [e.side for e in b] == ["R", "L", "R"]
    assert len(n) == 3


def test_referee_double_bounce():
    ev = [Event(0, "bounce", "L", xy_m=(0.5, 0.7)), Event(10, "net", "R"), Event(20, "bounce", "R", xy_m=(2, 0.7)),
          Event(40, "bounce", "R", xy_m=(2.2, 0.7))]
    p = referee(ev, "L", 400)
    assert p.side == "L" and p.t == 40


def test_referee_not_returned_and_long():
    ev = [Event(0, "bounce", "L", xy_m=(0.5, 0.7)), Event(10, "net", "R"), Event(20, "bounce", "R", xy_m=(2, 0.7))]
    p = referee(ev, "L", 400)
    assert p.side == "L" and p.info["reason"] == "not returned"
    ev2 = ev + [Event(60, "net", "L")]
    p2 = referee(ev2, "L", 400)
    assert p2.side == "L" and p2.info["reason"].startswith("long")  # R hit it long -> L wins


def test_odds_bounded_and_terminal():
    ev = [Event(0, "bounce", "L", xy_m=(0.5, 0.7)), Event(10, "net", "R"), Event(20, "bounce", "R", xy_m=(2.6, 0.1)),
          Event(40, "net", "L"), Event(55, "bounce", "L", xy_m=(1.3, 0.75))]
    pt = Event(160, "point", "R")
    P, log = compute_odds(ev, pt, "L", 200, {"L": "A", "R": "B"})
    assert np.all((P >= 0) & (P <= 1))
    assert np.all(P[:160] > 0.05) and np.all(P[:160] < 0.95)
    assert np.all(P[160:] == 0.0)
    assert abs(log[0].p - Q(1)) < 1e-12 and log[-1].kind == "point"


def test_spring_converges():
    tgt = np.r_[np.full(10, 0.5), np.full(60, 1.0)]
    out = spring_smooth(tgt, 1 / 30, 0.16)
    assert abs(out[-1] - 1.0) < 0.01 and out.max() <= 1.0


def test_markov_chain_consistency():
    # Q is a probability, L(k, z) decomposes consistently, waiting never leaves [0, 1]
    for k in range(1, 9):
        assert 0 < Q(k) < 1 and 0 < C(k) < 1
        for z in ZONES:
            p, p_cross, win_if_cross = L(k, z)
            assert 0 < p < 1 and 0 < p_cross < 1
            ts = [L_waiting(k, z, t) for t in np.linspace(0, 2, 41)]
            assert all(0 <= v <= 1 for v in ts)
            assert abs(ts[0] - p) < 1e-9                       # no waiting -> plain price
            assert all(b >= a - 1e-12 for a, b in zip(ts, ts[1:]))  # no reply yet only helps the hitter


def test_close_to_body_is_best_placement():
    # Pfeiffer et al. (2010): close-to-the-body draws the most opponent errors
    best = max(ZONES, key=lambda z: L(3, z)[0])
    assert best == "close to the body"


def test_zone_naming_right_hander():
    # right-hander at the right end faces -x: forehand is the near (camera) side
    assert zone_of((2.6, 1.4), "R") == "long forehand"
    assert zone_of((2.6, 0.1), "R") == "long backhand"
    assert zone_of((0.1, 0.1), "L") == "long forehand"
    assert zone_of((1.5, 0.76), "R") == "short middle"
    assert zone_of((2.5, 0.76), "R") == "close to the body"
