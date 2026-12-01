"""Frame renderer for the LinkedIn demo (1080x1350, 4:5).

Layout (top to bottom): header, video panel with CV overlays, win-probability panel
(big numbers + bar + sparkline), mini top-down table + event ticker, footer credit.
Overlays on the video are drawn on a 2x RGBA layer with PIL and downsampled (anti-aliasing).
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .geometry import NET_X, TABLE_L, TABLE_W
from .io import FPS
from .pipeline import ClipData

W, H = 1080, 1350
M = 48                                   # side margin
CROP = (100, 230, 1820, 1010)            # source crop (x0, y0, x1, y1): table + both players
VS = W / (CROP[2] - CROP[0])             # source px -> canvas px
VY0 = 168                                # video panel top
VH = int(round((CROP[3] - CROP[1]) * VS))
SS = 2                                   # overlay supersampling
MINI = 96                                # mini table px per metre

BG = (12, 15, 21)
PANEL = (21, 26, 34)
GRID = (44, 52, 66)
TEXT = (236, 239, 244)
MUTED = (138, 148, 166)
ACCENT = (110, 231, 255)                 # ball / CV colour
TABLE_BLUE = (30, 58, 138)

FONTS = Path("C:/Windows/Fonts")


@lru_cache(maxsize=64)
def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    files = {"reg": "segoeui.ttf", "semi": "seguisb.ttf", "bold": "segoeuib.ttf",
             "light": "segoeuil.ttf", "num": "bahnschrift.ttf"}
    path = FONTS / files[kind]
    if not path.exists():
        path = FONTS / "segoeuib.ttf" if kind in ("semi", "bold", "num") else FONTS / "segoeui.ttf"
    f = ImageFont.truetype(str(path), size)
    if kind == "num":
        try:
            f.set_variation_by_name("Bold")
        except Exception:
            pass
    return f


def ease_out(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


def src_to_ov(x: float, y: float) -> tuple[float, float]:
    return ((x - CROP[0]) * VS * SS, (y - CROP[1]) * VS * SS)


def text_w(d: ImageDraw.ImageDraw, s: str, f) -> float:
    return d.textlength(s, font=f)


def pill(d: ImageDraw.ImageDraw, xy, text, f, fg, bg, pad=(14, 6), anchor="lt"):
    x, y = xy
    tw = text_w(d, text, f)
    asc, desc = f.getmetrics()
    h = asc + desc - 6 + 2 * pad[1]
    w = tw + 2 * pad[0]
    if anchor == "mt":
        x -= w / 2
    elif anchor == "rt":
        x -= w
    d.rounded_rectangle([x, y, x + w, y + h], radius=h / 2, fill=bg)
    d.text((x + pad[0], y + pad[1] - 3), text, font=f, fill=fg)
    return w, h


# ------------------------------------------------------------------ video overlays
def draw_video_overlays(clip: ClipData, t: int, alpha_table: float, debug: bool = False) -> Image.Image:
    ov = Image.new("RGBA", (W * SS, VH * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    tab = clip.table

    # recognised table geometry
    if alpha_table > 0:
        a = int(110 * alpha_table)
        pts = [src_to_ov(*p) for p in tab.corners] + [src_to_ov(*tab.corners[0])]
        d.line(pts, fill=(255, 255, 255, a), width=2 * SS, joint="curve")
        net = [src_to_ov(*p) for p in tab.net_px]
        d.line(net, fill=(255, 255, 255, a), width=2 * SS)

    # net-crossing flash
    for e in clip.events:
        if e.kind != "net" or e.t > t:
            continue
        age = (t - e.t) / FPS
        if age < 0.35:
            a = int(220 * (1 - age / 0.35))
            net = [src_to_ov(*p) for p in tab.net_px]
            d.line(net, fill=ACCENT + (a,), width=6 * SS)

    # bounce markers: ripple + persistent dot in the hitter's colour + label
    shot_no = 0
    for e in clip.events:
        if e.kind != "bounce" or e.t > t:
            continue
        shot_no += 1
        hitter = e.side if shot_no == 1 else ("R" if e.side == "L" else "L")
        col = clip.colors[hitter]
        x, y = src_to_ov(*e.xy_px)
        y += 8 * VS * SS                       # ball centre -> contact point on the surface
        age = (t - e.t) / FPS
        if age < 0.6:
            r = (10 + 70 * ease_out(age / 0.6)) * SS
            a = int(255 * (1 - age / 0.6))
            d.ellipse([x - r, y - r * 0.32, x + r, y + r * 0.32], outline=ACCENT + (a,), width=3 * SS)
        d.ellipse([x - 7 * SS, y - 3.2 * SS, x + 7 * SS, y + 3.2 * SS], fill=col + (230,),
                  outline=(10, 10, 10, 200), width=SS)
        if age < 0.9:
            label = "SERVE" if shot_no == 1 else ("SERVE IN" if shot_no == 2 else "BOUNCE")
            a = int(255 * min(1.0, (0.9 - age) / 0.25))
            f = font("bold", 17 * SS)
            tw = d.textlength(label, font=f)
            bx, by = x - tw / 2 - 10 * SS, y - 52 * SS
            d.rounded_rectangle([bx, by, bx + tw + 20 * SS, by + 30 * SS], radius=15 * SS,
                                fill=(10, 14, 20, int(0.8 * a)))
            d.text((bx + 10 * SS, by + 2 * SS), label, font=f, fill=ACCENT + (a,))

    # ball trail (last 0.3 s of source time)
    trail = 36
    pts = []
    for k in range(max(0, t - trail), t + 1):
        p = clip.xy[k]
        pts.append(None if np.isnan(p[0]) else src_to_ov(*p))
    n = len(pts)
    for i in range(1, n):
        if pts[i] is None or pts[i - 1] is None:
            continue
        f = i / (n - 1)
        a = int(230 * f ** 1.6)
        wdt = int((1.5 + 7 * f) * SS)
        d.line([pts[i - 1], pts[i]], fill=ACCENT + (a,), width=wdt)
    cur = clip.xy[t] if t < clip.n else np.array([np.nan, np.nan])
    if not np.isnan(cur[0]):
        x, y = src_to_ov(*cur)
        r = 13 * SS
        d.ellipse([x - r, y - r, x + r, y + r], outline=(255, 255, 255, 255), width=3 * SS)

    if debug:
        f = clip.f0 + t
        if f in clip.markup.ball:
            x, y = src_to_ov(*clip.markup.ball[f])
            d.line([x - 10 * SS, y, x + 10 * SS, y], fill=(255, 0, 0, 255), width=2 * SS)
            d.line([x, y - 10 * SS, x, y + 10 * SS], fill=(255, 0, 0, 255), width=2 * SS)
        if not np.isnan(clip.auto_xy[t, 0]):
            x, y = src_to_ov(*clip.auto_xy[t])
            d.rectangle([x - 9 * SS, y - 9 * SS, x + 9 * SS, y + 9 * SS], outline=(255, 255, 0, 255), width=SS)

    return ov.resize((W, VH), Image.LANCZOS)


# ------------------------------------------------------------------ panels
def draw_header(d: ImageDraw.ImageDraw, rally_idx: int, n_rallies: int):
    d.text((M, 34), "TABLE TENNIS  ·  COMPUTER VISION DEMO", font=font("semi", 22), fill=ACCENT)
    d.text((M, 64), "Live point odds from a single camera", font=font("bold", 44), fill=TEXT)
    if rally_idx >= 0:
        pill(d, (W - M, 36), f"RALLY {rally_idx + 1}/{n_rallies}", font("semi", 20), TEXT, PANEL, anchor="rt")


def draw_video_badges(d: ImageDraw.ImageDraw, speed_label: str):
    pill(d, (M - 28, VY0 + 16), speed_label, font("semi", 18), TEXT, (0, 0, 0, 0) if False else (12, 15, 21), pad=(12, 5))


def point_reason(clip: ClipData) -> str:
    if clip.point is None:
        return ""
    loser = clip.names["R" if clip.point.side == "L" else "L"]
    r = (clip.point.info or {}).get("reason", "")
    if r.startswith("double"):
        return f"{loser}'s ball didn't make it over"
    if r.startswith("long"):
        return f"{loser}'s ball missed the table"
    if r.startswith("not returned"):
        return f"{loser} couldn't return it"
    return r


def draw_point_banner(img: Image.Image, clip: ClipData, t: int):
    if clip.point is None or t < clip.point.t:
        return
    age = (t - clip.point.t) / FPS
    a = ease_out(age / 0.2)
    win = clip.point.side
    col = clip.colors[win]
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    f = font("bold", 40)
    label = f"POINT {clip.names[win].upper()}"
    reason = point_reason(clip)
    tw = d.textlength(label, font=f)
    bw, bh = tw + 64, 66
    x0 = (W - bw) / 2
    y0 = VY0 + VH - bh - 24 - (1 - a) * 20
    d.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], radius=bh / 2, fill=col + (int(245 * a),))
    d.text((x0 + 32, y0 + 6), label, font=f, fill=(12, 15, 21, int(255 * a)))
    if reason:
        fr = font("semi", 20)
        rw = d.textlength(reason, font=fr)
        d.rounded_rectangle([(W - rw) / 2 - 14, y0 - 40, (W + rw) / 2 + 14, y0 - 8], radius=16,
                            fill=(12, 15, 21, int(200 * a)))
        d.text(((W - rw) / 2, y0 - 39), reason, font=fr, fill=TEXT + (int(255 * a),))
    img.alpha_composite(layer)


def draw_odds(d: ImageDraw.ImageDraw, clip: ClipData, p_left_disp: float):
    y = VY0 + VH + 26
    d.text((M, y), "WIN PROBABILITY  ·  THIS POINT", font=font("semi", 20), fill=MUTED)
    L, R = clip.names["L"], clip.names["R"]
    cl, cr = clip.colors["L"], clip.colors["R"]
    fn = font("semi", 30)
    y2 = y + 34
    d.text((M, y2), L, font=fn, fill=cl)
    rw = text_w(d, R, fn)
    d.text((W - M - rw, y2), R, font=fn, fill=cr)
    fs = font("semi", 16)
    if clip.server == "L":
        pill(d, (M + text_w(d, L, fn) + 14, y2 + 10), "SERVING", fs, BG, cl, pad=(10, 4))
    else:
        sw = text_w(d, "SERVING", fs) + 20
        pill(d, (W - M - rw - 14 - sw, y2 + 10), "SERVING", fs, BG, cr, pad=(10, 4))
    fbig = font("num", 80)
    pl = int(round(p_left_disp * 100))
    pr = 100 - pl
    y3 = y2 + 36
    d.text((M - 4, y3), f"{pl}%", font=fbig, fill=TEXT)
    s = f"{pr}%"
    d.text((W - M - text_w(d, s, fbig) + 4, y3), s, font=fbig, fill=TEXT)
    # bar
    by = y3 + 104
    bh = 22
    x0, x1 = M, W - M
    split = x0 + (x1 - x0) * p_left_disp
    d.rounded_rectangle([x0, by, x1, by + bh], radius=bh / 2, fill=cr)
    if split - x0 > bh:
        d.rounded_rectangle([x0, by, split, by + bh], radius=bh / 2, fill=cl)
        d.rectangle([split - bh / 2, by, split, by + bh], fill=cl)
    d.rectangle([split - 2, by - 6, split + 2, by + bh + 6], fill=BG)
    mid = (x0 + x1) / 2
    d.line([mid, by + bh + 6, mid, by + bh + 14], fill=MUTED, width=2)
    return by + bh + 24


def draw_score_strip(d: ImageDraw.ImageDraw, clip: ClipData, top: int, t: int, p_left_disp: float) -> int:
    """Score + game and match odds (Dominicy et al. server model), three tiles in a row."""
    if not clip.score:
        return top
    h, gap = 66, 14
    wtile = (W - 2 * M - 2 * gap) / 3
    a, b = clip.score["L"], clip.score["R"]
    decided = clip.point is not None and t >= clip.point.t
    if decided:
        a, b = (a + 1, b) if clip.point.side == "L" else (a, b + 1)
    game_no = clip.games["L"] + clip.games["R"] + 1
    pg = clip.p_game_left(p_left_disp)
    pm = clip.p_match_left(p_left_disp)
    tiles = [
        (f"GAME {game_no}  ·  READ FROM BOARD", (f"{a}", f"{b}"), "–"),
        ("WIN THIS GAME", (f"{round(pg * 100)}%", f"{100 - round(pg * 100)}%"), "·"),
        (f"MATCH  ·  BO{clip.best_of}  ·  PRIOR {round(clip.prior * 100)}%",
         (f"{round(pm * 100)}%", f"{100 - round(pm * 100)}%"), "·"),
    ]
    fl, fv = font("semi", 15), font("num", 30)
    for i, (label, (lv, rv), sep) in enumerate(tiles):
        x0 = M + i * (wtile + gap)
        d.rounded_rectangle([x0, top, x0 + wtile, top + h], radius=14, fill=PANEL)
        d.text((x0 + 16, top + 8), label, font=fl, fill=MUTED)
        y = top + 26
        x = x0 + 16
        d.text((x, y), lv, font=fv, fill=clip.colors["L"])
        x += text_w(d, lv, fv) + 10
        d.text((x, y), sep, font=fv, fill=MUTED)
        x += text_w(d, sep, fv) + 10
        d.text((x, y), rv, font=fv, fill=clip.colors["R"])
    return top + h + 14


def draw_sparkline(img: Image.Image, clip: ClipData, top: int, t: int, p_left_hist: list[tuple[int, float]]):
    d = ImageDraw.Draw(img)
    x0, x1, y0, y1 = M, W - M, top, top + 100
    d.rounded_rectangle([x0, y0, x1, y1], radius=16, fill=PANEL)
    px0, px1, py0, py1 = x0 + 20, x1 - 20, y0 + 16, y1 - 16
    ym = (py0 + py1) / 2
    for xx in range(int(px0), int(px1), 14):
        d.line([xx, ym, xx + 6, ym], fill=GRID, width=2)
    fs = font("semi", 16)
    d.text((px0 + 2, py0 - 4), f"▲ {clip.names['L']}", font=fs, fill=clip.colors["L"])
    d.text((px0 + 2, py1 - 18), f"▼ {clip.names['R']}", font=fs, fill=clip.colors["R"])
    n = clip.n
    X = lambda tt: px0 + (px1 - px0) * tt / max(1, n - 1)  # noqa: E731
    def Y(p):  # power scale: spreads out mid-range swings, still reaches 0 and 1
        s = 2 * p - 1
        return ym - (ym - py0) * math.copysign(abs(s) ** 0.6, s)
    if len(p_left_hist) >= 2:
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        pts = [(X(tt), Y(p)) for tt, p in p_left_hist]
        up = [(x, min(y, ym)) for x, y in pts]
        dn = [(x, max(y, ym)) for x, y in pts]
        ld.polygon([(pts[0][0], ym)] + up + [(pts[-1][0], ym)], fill=clip.colors["L"] + (70,))
        ld.polygon([(pts[0][0], ym)] + dn + [(pts[-1][0], ym)], fill=clip.colors["R"] + (70,))
        img.alpha_composite(layer)
        d = ImageDraw.Draw(img)
        d.line(pts, fill=TEXT, width=3, joint="curve")
        x, y = pts[-1]
        d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=TEXT)
    # event ticks
    for lg in clip.log:
        if lg.kind in ("serve", "shot", "point") and lg.t <= t:
            x = X(lg.t)
            d.line([x, py1 + 4, x, py1 + 10], fill=clip.colors.get(lg.who, MUTED), width=3)
    return y1


def draw_mini_table(d: ImageDraw.ImageDraw, clip: ClipData, x0: int, y0: int, t: int, scale: float = MINI):
    w, h = TABLE_L * scale, TABLE_W * scale
    d.text((x0, y0), "BOUNCES (TOP VIEW)", font=font("semi", 16), fill=MUTED)
    y0 += 28
    d.rectangle([x0, y0, x0 + w, y0 + h], fill=TABLE_BLUE, outline=(230, 235, 245), width=3)
    d.line([x0, y0 + h / 2, x0 + w, y0 + h / 2], fill=(230, 235, 245), width=1)
    d.line([x0 + w / 2, y0 - 6, x0 + w / 2, y0 + h + 6], fill=(230, 235, 245), width=4)
    shot = 0
    bounces = [e for e in clip.events if e.kind == "bounce" and e.t <= t]
    for i, e in enumerate(bounces):
        shot += 1
        hitter = e.side if shot == 1 else ("R" if e.side == "L" else "L")
        bx = x0 + e.xy_m[0] * scale
        by = y0 + e.xy_m[1] * scale
        r = 9
        age = (t - e.t) / FPS
        if age < 0.5:
            rr = r + 18 * ease_out(age / 0.5)
            d.ellipse([bx - rr, by - rr, bx + rr, by + rr], outline=ACCENT, width=2)
        d.ellipse([bx - r, by - r, bx + r, by + r], fill=clip.colors[hitter], outline=BG, width=2)
        num = str(i + 1)
        f = font("bold", 13)
        d.text((bx - d.textlength(num, font=f) / 2, by - 9), num, font=f, fill=BG)
    return y0 + h


def draw_ticker(d: ImageDraw.ImageDraw, clip: ClipData, x0: int, y0: int, t: int, p_left_now: float):
    d.text((x0, y0), "WHAT THE MODEL SEES", font=font("semi", 16), fill=MUTED)
    items = [lg for lg in clip.log if lg.t <= t and lg.kind in ("start", "serve", "shot", "point")]
    items = items[-4:][::-1]
    y = y0 + 30
    for i, lg in enumerate(items):
        col = clip.colors.get(lg.who, MUTED)
        fade = 1.0 if i == 0 else 0.55
        fc = tuple(int(c * fade + BG[k] * (1 - fade)) for k, c in enumerate(TEXT))
        d.rounded_rectangle([x0, y + 6, x0 + 6, y + 30], radius=3, fill=col)
        f = font("semi" if i == 0 else "reg", 21)
        txt = f"Point {clip.names[lg.who]}: {point_reason(clip)}" if lg.kind == "point" else lg.text
        maxw = W - M - x0 - 20
        while text_w(d, txt, f) > maxw and len(txt) > 4:
            txt = txt[:-2] + "…" if not txt.endswith("…") else txt[:-2] + "…"
        d.text((x0 + 16, y + 2), txt, font=f, fill=fc)
        y += 40


def draw_footer(d: ImageDraw.ImageDraw):
    s = "Footage: OpenTTGames (OSAI), CC BY-NC-SA 4.0  ·  Models: Pfeiffer 2010, Wenninger & Lames 2016, Dominicy et al. 2013"
    f = font("reg", 17)
    d.text(((W - text_w(d, s, f)) / 2, H - 34), s, font=f, fill=MUTED)


def compose_frame(clip: ClipData, src_bgr: np.ndarray, t: int, p_left_disp: float,
                  p_hist: list, rally_idx: int, n_rallies: int, speed_label: str,
                  alpha_table: float, debug: bool = False) -> Image.Image:
    img = Image.new("RGBA", (W, H), BG + (255,))
    crop = src_bgr[CROP[1]:CROP[3], CROP[0]:CROP[2]]
    crop = cv2.resize(crop, (W, VH), interpolation=cv2.INTER_AREA)
    vid = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).convert("RGBA")
    vid.alpha_composite(draw_video_overlays(clip, t, alpha_table, debug))
    img.paste(vid, (0, VY0))
    d = ImageDraw.Draw(img)
    draw_header(d, rally_idx, n_rallies)
    pill(d, (M, VY0 + 16), speed_label, font("semi", 18), TEXT, (12, 15, 21), pad=(12, 5))
    draw_point_banner(img, clip, t)
    d = ImageDraw.Draw(img)
    y = draw_odds(d, clip, p_left_disp)
    y = draw_score_strip(d, clip, y - 8, t, p_left_disp)
    y = draw_sparkline(img, clip, y, t, p_hist)
    d = ImageDraw.Draw(img)
    draw_mini_table(d, clip, M, y + 16, t)
    draw_ticker(d, clip, M + int(TABLE_L * MINI) + 40, y + 16, t, p_left_disp)
    draw_footer(d)
    return img


# ------------------------------------------------------------------ cards
def card(bg_bgr: np.ndarray | None, kicker: str, title: list[str], lines: list[str], footer: str = "") -> Image.Image:
    img = Image.new("RGBA", (W, H), BG + (255,))
    if bg_bgr is not None:
        crop = bg_bgr[CROP[1]:CROP[3], CROP[0]:CROP[2]]
        hgt = H
        wid = int(crop.shape[1] * hgt / crop.shape[0])
        b = cv2.resize(crop, (wid, hgt), interpolation=cv2.INTER_AREA)
        x = (wid - W) // 2
        b = Image.fromarray(cv2.cvtColor(b[:, x:x + W], cv2.COLOR_BGR2RGB)).filter(ImageFilter.GaussianBlur(18))
        img.paste(b.convert("RGBA"), (0, 0))
        img.alpha_composite(Image.new("RGBA", (W, H), BG + (200,)))
    d = ImageDraw.Draw(img)
    y = 400
    d.text((M + 12, y), kicker, font=font("semi", 26), fill=ACCENT)
    y += 54
    for tl in title:
        d.text((M + 8, y), tl, font=font("bold", 72), fill=TEXT)
        y += 88
    y += 30
    for ln in lines:
        d.text((M + 12, y), ln, font=font("reg", 30), fill=TEXT if ln.startswith(("•", "   ")) else MUTED)
        y += 48
    if footer:
        f = font("reg", 19)
        d.text(((W - text_w(d, footer, f)) / 2, H - 52), footer, font=f, fill=MUTED)
    return img


def fade(img: Image.Image, a: float) -> Image.Image:
    if a >= 1:
        return img
    black = Image.new("RGBA", img.size, BG + (255,))
    return Image.blend(black, img, max(0.0, a))
