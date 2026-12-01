"""Per-clip pipeline: detections -> GT fixes -> events -> referee -> odds."""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field

import numpy as np

from .events import Event, detect_events, referee
from .fix import FixReport, apply_gt_fixes
from .geometry import Table
from .io import FPS, ROOT, Markup, load
from .odds import OddsLog, RallyModel, compute_odds, serve_win_probs
from .scoring import MatchChain, first_server_from, theta_from_prior
from .scoreboard import Templates, read_window
from .perception import all_candidates, detect_from_candidates, read_frames

CACHE = ROOT / "out" / "cache"


@dataclass
class ClipData:
    cfg: dict
    markup: Markup
    table: Table
    auto_xy: np.ndarray
    xy: np.ndarray                     # fixed + trimmed after the point
    events: list[Event]
    point: Event | None
    p_server: np.ndarray               # target P(server wins) per source frame
    log: list[OddsLog]
    fix: FixReport
    names: dict = field(default_factory=dict)
    colors: dict = field(default_factory=dict)
    # score layer (left player's view): value if the left player wins / loses this point
    score: dict = field(default_factory=dict)
    games: dict = field(default_factory=dict)
    best_of: int = 5
    game_if: tuple = (0.5, 0.5)        # (P(L wins game) if L wins point, if L loses point)
    match_if: tuple = (0.5, 0.5)
    prior: float = 0.5                 # assumed pre-match P(L wins match)
    theta: dict = field(default_factory=lambda: {"L": 0.0, "R": 0.0})
    serve_win: dict = field(default_factory=dict)   # side -> P(win a rally on own serve)
    board: dict = field(default_factory=dict)       # scoreboard readings

    def p_game_left(self, p_point_left: float) -> float:
        return p_point_left * self.game_if[0] + (1 - p_point_left) * self.game_if[1]

    def p_match_left(self, p_point_left: float) -> float:
        return p_point_left * self.match_if[0] + (1 - p_point_left) * self.match_if[1]

    @property
    def f0(self) -> int:
        return self.cfg["start"]

    @property
    def n(self) -> int:
        return len(self.xy)

    @property
    def server(self) -> str:
        return self.cfg["server_side"]

    def p_left(self) -> np.ndarray:
        return self.p_server if self.server == "L" else 1 - self.p_server

    @property
    def auto_recall(self) -> tuple[int, int]:
        """(frames auto-detected within 10 px of GT, GT-visible frames)."""
        ok = tot = 0
        for t in range(self.n):
            f = self.f0 + t
            if f in self.markup.ball:
                tot += 1
                g = np.array(self.markup.ball[f])
                if not np.isnan(self.auto_xy[t, 0]) and np.hypot(*(self.auto_xy[t] - g)) < 10:
                    ok += 1
        return ok, tot


def candidates_cached(c: dict, video: str) -> list:
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{c['id']}_cands.pkl"
    if f.exists():
        cands = pickle.loads(f.read_bytes())
        if len(cands) == c["end"] - c["start"]:
            return cands
    cands = all_candidates(read_frames(video, c["start"], c["end"]))
    f.write_bytes(pickle.dumps(cands))
    return cands


def prepare_clip(c: dict, cfg: dict) -> ClipData:
    m = load(c["video"])
    table = Table(cfg["table_corners"][c["video"]])
    auto = detect_from_candidates(candidates_cached(c, str(m.video)))
    xy, rep = apply_gt_fixes(auto, m, c["start"])
    events = detect_events(xy, table)
    point = referee(events, c["server_side"], len(xy))
    if point is not None:
        winner = "server" if point.side == c["server_side"] else "receiver"
        if winner != c["winner"]:
            raise RuntimeError(f"{c['id']}: referee says {winner}, config says {c['winner']}")
        # ball no longer in play shortly after the deciding moment: drop trailing detections
        cut = min(len(xy), point.t + int(0.15 * FPS))
        xy[cut:] = np.nan
        events = [e for e in events if e.t <= point.t]
    names = {s: v["name"] for s, v in c["players"].items()}
    colors = {s: tuple(v["color"]) for s, v in c["players"].items()}
    best_of = cfg.get("best_of", 5)
    prior = c.get("prior_match_L", 0.5)
    th = theta_from_prior(prior, (best_of + 1) // 2)
    theta = {"L": th, "R": -th}
    srv, rcv = c["server_side"], ("R" if c["server_side"] == "L" else "L")
    model = RallyModel(theta[srv], theta[rcv])
    p, log = compute_odds(events, point, srv, len(xy), names, model=model)
    cd = ClipData(c, m, table, auto, xy, events, point, p, log, rep, names, colors,
                  prior=prior, theta=theta)
    pa, pb = serve_win_probs(theta["L"], theta["R"])
    cd.serve_win = {"L": pa, "R": pb}
    read_board(cd, c)
    attach_score(cd, c, best_of)
    return cd


def read_board(cd: ClipData, c: dict) -> None:
    """Score before the rally from the umpire's board (majority vote over the frames before the
    serve); checked against the hand-read value and against the board a few seconds after the point."""
    T = Templates.load()
    video = str(cd.markup.video)
    first = next((e.t for e in cd.events), 120)
    f0 = c["start"]
    before, agree, n = read_window(video, f0, f0 + max(30, first - 30), T, step=4)
    if before is None:
        raise RuntimeError(f"{c['id']}: scoreboard unreadable before the rally ({agree:.0%} of {n})")
    a, b, ga, gb = before
    cd.board = {"before": before, "agree": agree}
    if "score_check" in c and (a, b) != (c["score_check"]["L"], c["score_check"]["R"]):
        raise RuntimeError(f"{c['id']}: board reads {a}-{b}, hand check says {c['score_check']}")
    if "games_check" in c and (ga, gb) != (c["games_check"]["L"], c["games_check"]["R"]):
        raise RuntimeError(f"{c['id']}: board reads games {ga}-{gb}, hand check says {c['games_check']}")
    c["score"], c["games"] = {"L": a, "R": b}, {"L": ga, "R": gb}
    # after the point: the board must show the referee's winner one point up
    after, agree2, _ = read_window(video, c["end"] + 360, c["end"] + 840, T, step=8)
    cd.board.update(after=after, agree_after=agree2)
    if cd.point is not None and after is not None:
        exp = (a + 1, b) if cd.point.side == "L" else (a, b + 1)
        cd.board["referee_agrees"] = after[:2] == exp


def attach_score(cd: ClipData, c: dict, best_of: int) -> None:
    """Game and match odds from the explicit absorbing chain (A = left player), with the
    players' serve-win probabilities taken from the same (prior-calibrated) rally chain."""
    a, b = c["score"]["L"], c["score"]["R"]
    ga, gb = c["games"]["L"], c["games"]["R"]
    srv = "A" if c["server_side"] == "L" else "B"
    first_game = first_server_from(a, b, srv)
    first_match = first_game if (ga + gb) % 2 == 0 else ("B" if first_game == "A" else "A")
    pa, pb = cd.serve_win["L"], cd.serve_win["R"]
    G = (best_of + 1) // 2
    game = MatchChain(pa, pb, first_game, 1)
    match = MatchChain(pa, pb, first_match, G)
    cd.score, cd.games, cd.best_of = dict(c["score"]), dict(c["games"]), best_of
    cd.game_if = (game.p_win(0, 0, a + 1, b), game.p_win(0, 0, a, b + 1))
    cd.match_if = (match.p_win(ga, gb, a + 1, b), match.p_win(ga, gb, a, b + 1))
