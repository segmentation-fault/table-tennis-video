# Table tennis: live point odds from video (demo)

A short LinkedIn demo video. A fixed camera tracks the ball, the pipeline detects bounces and net crossings, and a live **P(server wins this point)** updates with every event. It's a demo, not a product, and the odds model is illustrative.

Output: `out/tt_live_odds.mp4` (1080×1350, 30 fps, ~35 s).

## Pipeline
| Step | Module | Method |
|---|---|---|
| Ball candidates | `ttdemo/perception.py` | 3-frame differencing ∧ bright/low-saturation mask → blobs |
| Ball trajectory | `ttdemo/perception.py` | tracklets (Hungarian, const. velocity) → scored by length/speed/local-parabola fit → weighted interval scheduling |
| Manual fixes | `ttdemo/fix.py` | patch frames where detection disagrees with OpenTTGames GT (counted and reported) |
| Table geometry | `ttdemo/geometry.py` | table-top colour mask on a median background → 4 corners → homography to 2.74×1.525 m |
| Events + referee | `ttdemo/events.py` | bounce = vy flip with x-direction kept, on the table; net = crossing of net x (debounced); point = double bounce / not returned / long |
| Odds | `ttdemo/odds.py` | absorbing Markov chain over strokes (see below) |
| Render | `ttdemo/render.py`, `scripts/make_video.py` | PIL compositing, ½× slow motion, imageio-ffmpeg H.264 |

## Results on the 3 demo rallies (OpenTTGames test_4/test_5)
- Ball found automatically (within 10 px of GT) in **86 %** of labelled frames (92/111, 83/117, 178/182), ~2.2 px RMSE.
  Misses cluster at the end of points (the ball passing a player's body, a ball clipping the net) and are patched from GT.
- Bounces and net crossings: all GT events found within ±6 frames. The detector also found an unlabelled
  final bounce in rally 3 (frame 7517).
- The referee picks the right winner on all three rallies (rallies 1 and 3 even from the raw auto trajectory).

## Pricing model (`ttdemo/odds.py`)
The rally is an absorbing Markov chain over strokes k = 1 (serve), 2, … with P(continue / winner / error) per
stroke number, taken from **Wenninger & Lames (2016)**, Fig. 1. Both players' rows are averaged and k = 4, 5 are smoothed.
Q(k) = w_k + c_k (1 − Q(k+1)) prices "striker of stroke k about to hit".
Placement modifiers come from **Pfeiffer, Zhang & Hohmann (2010)**, from 152 elite matches. Long forehand gives 7.43 % direct points
and long backhand 6.38 %. A ball close to the body draws a 40.18 % fault rate from the opponent, against ~24.6 % on average.
Short-zone multipliers and the 50/50 net-vs-long error split are **assumptions**.

| Observed | Priced as |
|---|---|
| before the serve | Q(1): ≈ 50 % (no serve edge in these rates) |
| stroke k bounces in zone z | L(k, z): own error ruled out; reply's error rate scaled by z |
| stroke k crosses the net | C(k): net error ruled out, long/wide still possible |
| no reply t s after a bounce | Bayes update with a lognormal reply time (median 0.44 s, log-sd 0.53; measured on the clips, n = 10) |
| referee decides | 1 / 0 |

Zones are named from the receiver's view, assuming right-handers (`hands` in `compute_odds`).
### Game and match odds: one Markov chain (`ttdemo/scoring.py`)
**Prior → strengths.** An assumed pre-match P(left player wins the match) (`prior_match_L`, e.g. from
pre-match odds) and the format (`best_of`) are turned into a strength θ. The left player gets +θ and the right player −θ.
θ scales each player's winner (×e^θ) and error (×e^−θ) rates in the rally chain. θ is solved by bisection so that the
match chain from 0–0 reproduces the prior. So point, game and match odds all come from the same chain.
For example, a 60 % match favourite needs only a ~1.4-point edge per rally on serve (51.3 % vs 48.5 %).

**Match chain.** States are (games A, games B, points A, points B). The server follows from the state: the first server
alternates by game, then ITTF (m, n) = (2, 11) rotation within a game, alternating every rally after 10–10.
Deuce collapses exactly onto three states. Absorbing states are "A wins" and "B wins". It's solved with the fundamental
matrix (x = (I − Q)⁻¹ r, ~1,100 states), as in Lames (1991) and Wenninger & Lames (2016). It reproduces
**Dominicy, Ley & Swan (2013)** Table 1 for both (2, 11) and (5, 21), and matches their recursion to 1e-9 at every score
tested (`tests/test_scoring.py`). Live: P(game) = p·G(a+1, b) + (1−p)·G(a, b+1) with p the live point price.
The same holds for the match, so all three numbers on screen always agree.

**Where we are in the match.** `ttdemo/scoreboard.py` reads the umpire's flip cards, anchored on the two magenta game
cards. Each digit is normalised by its ink bounding box and matched against templates, with a majority vote over the
frames before the serve. Templates come from test_4 only. On held-out test_5 it gets 9/9 score windows and 98/99 single
frames right. In the pipeline, every pre-rally reading matches the hand check (`score_check`). The board a few seconds after
each point equals "before + referee's winner" on all three rallies, which cross-checks tracking, referee and reader.

Assumptions: the priors are assumed (50 % for test_5, 60 % Black for test_4); best of 5; the server is set in the config.

## Run
```
py -3.11 -m venv .venv && .venv/Scripts/pip install -r requirements.txt
python scripts/download_openttgames.py --only test_4 test_5     # ~3 GB of video
python scripts/browse_events.py                                  # list rallies to pick clips
python scripts/evaluate.py                                       # detector + events vs GT
python scripts/build_scoreboard_templates.py                     # scoreboard templates (test_4) + held-out eval (test_5)
python scripts/make_video.py --stills 0.5                        # preview PNGs in out/
python scripts/make_video.py [--debug]                           # full render (debug: GT ball overlay)
pytest -q tests
```
Clips, winners, player names/colours and table corners live in `config/clips.yaml`.

## Licence note
The footage and labels are from **OpenTTGames** (Voeikov, Falaleev, Baikulov, *TTNet*, CVPRW 2020), licensed
CC BY-NC-SA 4.0. Posting on a company page may count as commercial use, so check the terms on lab.osai.ai before publishing.
The detector, events, odds and rendering are camera-agnostic. Own footage (fixed camera, ≥120 fps, side view)
needs a clip entry in the config and table corners from `ttdemo.geometry.detect_table_corners`. `ttdemo/io.py`
currently expects OpenTTGames label files, though, so unlabelled footage needs a small loader change, and any
manual fixes would come from hand-labelled frames instead of GT.
