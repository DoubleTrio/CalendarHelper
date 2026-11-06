"""Complex flyer templates. Each template places art, photos and text on an engine.Scene and returns nothing;
the Scene records every text word/line with exact corner quads."""
import math
import types

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import backend.experiments.ImageDataset.flyer_dataset_complex_large.generator.content as C
import backend.experiments.ImageDataset.flyer_dataset_complex_large.generator.engine as E
import backend.experiments.ImageDataset.flyer_dataset_complex_large.generator.render as R

SERIF_B = ["liberation/LiberationSerif-Bold.ttf", "dejavu/DejaVuSerif-Bold.ttf", "crosextra/Caladea-Bold.ttf", "freefont/FreeSerifBold.ttf",
           "dejavu/DejaVuSerifCondensed-Bold.ttf"]
SANS_B = ["liberation/LiberationSans-Bold.ttf", "dejavu/DejaVuSans-Bold.ttf", "crosextra/Carlito-Bold.ttf", "google-fonts/Poppins-Bold.ttf",
          "freefont/FreeSansBold.ttf", "dejavu/DejaVuSansCondensed-Bold.ttf"]
ELEGANT = ["liberation/LiberationSerif-Regular.ttf", "crosextra/Caladea-Regular.ttf", "google-fonts/Poppins-Light.ttf"]
BODY = ["liberation/LiberationSans-Regular.ttf", "dejavu/DejaVuSans.ttf", "crosextra/Carlito-Regular.ttf", "google-fonts/Poppins-Regular.ttf",
        "freefont/FreeSans.ttf", "google-fonts/Poppins-Medium.ttf", "dejavu/DejaVuSansCondensed.ttf"]
BODY_SERIF = ["liberation/LiberationSerif-Regular.ttf", "crosextra/Caladea-Regular.ttf", "dejavu/DejaVuSerif.ttf"]
BODY_I = ["liberation/LiberationSerif-Italic.ttf", "crosextra/Carlito-Italic.ttf", "google-fonts/Poppins-Italic.ttf", "dejavu/DejaVuSerif-Italic.ttf"]
MONO = ["liberation/LiberationMono-Bold.ttf", "dejavu/DejaVuSansMono-Bold.ttf"]
TAG_POOL = ["FUN", "MAGIC", "MUSIC", "FLAVOR", "LAUGHS", "ADVENTURE", "WONDER", "FRIENDS", "STORIES", "COLOR", "ENERGY", "DISCOVERY"]
INVITES = ["You're invited", "Join us", "Save the date", "Don't miss it", "Come celebrate", "You are invited to", "Please join us for", "Mark your calendar"]
ARTSY = ["✨", "⭐", "🌟", "💫", "🎈", "🎉", "🌸", "🍂", "❄️", "🍁", "🎶", "🌿", "🌙", "☀️", "🦋", "🌼", "🍀", "🎊"]


# ----------------------------------------------------------------------------------------------
# theme + content preparation
# ----------------------------------------------------------------------------------------------
def make_theme(r, ev, light=False):
    mood = r.choice(ev["mood"])
    pal = R.make_palette(r, mood)
    if light and pal["dark"]:
        pal = R.make_palette(r, r.choice(["minimal", "earthy", "playful", "elegant"]))
        for _ in range(20):
            if not pal["dark"]:
                break
            pal = R.make_palette(r, r.choice(["minimal", "earthy", "playful"]))
    mood = pal["mood"]
    serif = mood in ("elegant", "formal", "earthy", "retro") and r.random() < 0.7
    title_font = r.choice(SERIF_B if serif else SANS_B)
    th = dict(pal=pal, mood=mood, title=title_font, title_serif=serif, body=r.choice(BODY_SERIF if serif and r.random() < 0.6 else BODY),
              body_b=r.choice(SANS_B[:4] + SERIF_B[:2]), body_i=r.choice(BODY_I), kick=r.choice(SANS_B[:4]), elegant=r.choice(ELEGANT))
    if E.EXTRA_FONTS and r.random() < 0.5:
        th["title"] = r.choice(E.EXTRA_FONTS)
        th["title_serif"] = False
    th["xscale"] = r.choice([1.0, 1.0, 0.9, 0.82, 0.74]) if not serif else r.choice([1.0, 1.0, 0.9])
    th["upper"] = r.random() < (0.35 if serif else 0.6)
    th["track"] = r.choice([0, 0, 0.02, 0.05]) if th["upper"] else 0
    th["bold"] = r.choice([0, 0, 1, 2])
    th["fxmode"] = r.choices([None, "shadow", "outline", "extrude"], [0.5, 0.25, 0.12, 0.13])[0]
    return th


def title_fx(th, color, size, bg=None):
    pal = th["pal"]
    fx = {}
    if th["bold"]:
        fx["bold"] = max(1, int(th["bold"] * size / 60))
    m = th["fxmode"]
    dark = R.lum(color) < 0.35
    if m == "shadow":
        fx["shadow"] = ((250, 248, 240) if dark else (12, 12, 18), max(2, size * 0.04), max(2, size * 0.05), size * 0.015)
    elif m == "outline":
        fx["outline"] = ((250, 248, 240) if dark else pal["dark_ink"], max(2, int(size * 0.045)))
    elif m == "extrude":
        fx["extrude"] = (pal["accent2"] if R.contrast(pal["accent2"], color) > 1.6 else ((250, 248, 240) if dark else (12, 12, 18)), max(3, int(size * 0.07)), 1, 1)
    return fx


def acronym(r):
    return "".join(r.choice("ABCDEFGHIJKLMNOPRSTUVW") for _ in range(r.randint(3, 4)))


def phone(r):
    return f"{r.randint(100, 999)}-{r.randint(100, 999)}-{r.randint(1000, 9999)}" if r.random() < 0.6 else f"({r.randint(200, 999)}) 555-{r.randint(1000, 1999)}"


def email(r):
    return f"{r.choice(['hello', 'rsvp', 'info', 'events'])}@{C.slug(r)}{r.choice(['', 'events', 'club'])}.{r.choice(['com', 'org', 'net'])}"


def prep(r, ev, p_desc=0.75):
    """derive what templates need from the event dict"""
    sents = ev["description_sentences"]
    cand = " ".join(sents[: r.choice([1, 2, 2])])
    if len(cand) > 190:
        cand = sents[0]
    ev["desc_candidate"] = cand                      # what the description would be (used for duplicate checks even when it is not shown)
    desc = cand if r.random() < p_desc else ""
    ev["desc"] = desc
    ev["loc_lines"] = ev["location"].split("\n")
    d = ev["day_meta"]
    ev["day_parts"] = None if d.get("recurring") or "end_iso" in d else d
    return ev


def day_stack(ev, style):
    """pieces of the date as separate big lines, or None if the date isn't a plain calendar date"""
    d = ev["day_parts"]
    if not d:
        return None
    wd, mo, dd, yr = d["weekday"], d["month"], str(d["day"]), str(d["year"])
    if style == "caps3":      # MAY / 18 / 2025
        return [mo.upper(), dd, yr]
    if style == "wd_num_mo":  # Friday / 24 / December
        return [wd, dd, mo]
    if style == "mo_num_wd":
        return [mo[:3].upper(), dd, wd[:3].upper()]
    return None


# ----------------------------------------------------------------------------------------------
# drawing helpers
# ----------------------------------------------------------------------------------------------
def rrect(S, box, radius, fill, outline=None, width=0, shadow=False, alpha=255, angle=0.0):
    x0, y0, x1, y1 = box
    w, h = int(x1 - x0) + 8, int(y1 - y0) + 8
    k = 3
    lay = Image.new("RGBA", (w * k, h * k), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    d.rounded_rectangle([4 * k, 4 * k, (w - 4) * k, (h - 4) * k], radius=radius * k, fill=E.rgba(fill, alpha),
                        outline=E.rgba(outline) if outline else None, width=width * k)
    lay = lay.resize((w, h), Image.LANCZOS)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if shadow:
        sh = Image.new("RGBA", (w + 60, h + 60), (0, 0, 0, 0))
        blk = Image.new("RGBA", lay.size, (0, 0, 0, 255))
        blk.putalpha(lay.getchannel("A").point(lambda v: v * 70 // 255))
        sh.alpha_composite(blk, (30, 30))
        S.paste_rgba(sh.filter(ImageFilter.GaussianBlur(9)), cx + 6, cy + 9, angle)
    S.paste_rgba(lay, cx, cy, angle)


def ticket(S, box, fill, notch=None):
    x0, y0, x1, y1 = box
    w, h = int(x1 - x0), int(y1 - y0)
    k = 3
    notch = notch or h * 0.28
    lay = Image.new("RGBA", (w * k, h * k), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    d.rounded_rectangle([0, 0, w * k - 1, h * k - 1], radius=h * k * 0.18, fill=E.rgba(fill))
    for cx, cy in ((0, 0), (w * k, 0), (0, h * k), (w * k, h * k)):
        d.ellipse([cx - notch * k, cy - notch * k, cx + notch * k, cy + notch * k], fill=(0, 0, 0, 0))
    lay = lay.resize((w, h), Image.LANCZOS)
    # the ellipse above punches transparent holes only if composite; use mask trick
    S.img.paste(Image.new("RGB", lay.size, fill), (int(x0), int(y0)), _punch(lay, notch, k, w, h))


def _punch(lay, notch, k, w, h):
    m = Image.new("L", (w * k, h * k), 0)
    d = ImageDraw.Draw(m)
    d.rounded_rectangle([0, 0, w * k - 1, h * k - 1], radius=h * k * 0.18, fill=255)
    for cx, cy in ((0, 0), (w * k, 0), (0, h * k), (w * k, h * k)):
        d.ellipse([cx - notch * k, cy - notch * k, cx + notch * k, cy + notch * k], fill=0)
    return m.resize((w, h), Image.LANCZOS)


def rot_rect(S, cx, cy, w, h, angle, fill, shadow=True, outline=None, radius=0):
    x0, y0 = cx - w / 2, cy - h / 2
    rrect(S, (x0, y0, x0 + w, y0 + h), radius, fill, outline, 2 if outline else 0, shadow=shadow, angle=angle)


def rotate_pts(cx, cy, dx, dy, ang):
    a = math.radians(ang)
    return cx + dx * math.cos(a) - dy * math.sin(a), cy + dx * math.sin(a) + dy * math.cos(a)


def place_row(S, items, cy, cx, gap, angle=0.0):
    """items = [(text,label,font,size,color,upper)] -> placed left-to-right on one baseline, centred at cx"""
    ms = [S.measure(t, f, s, 0, up) for t, lb, f, s, c, up in items]
    total = sum(m["w"] for m in ms) + gap * (len(items) - 1)
    x = -total / 2
    for (t, lb, f, s, c, up), m in zip(items, ms):
        px, py = rotate_pts(cx, cy, x + m["w"] / 2, 0, angle)
        S.text_line(t, f, s, c, (px, py), "cs", label=lb, angle=angle, upper=up)
        x += m["w"] + gap


def decor_scatter(S, th, n, region=None, kinds=("sparkle", "emoji", "dots", "squiggle", "snow"), emoji_pool=None, alpha_col=None):
    pal = th["pal"]
    r = S.r
    x0, y0, x1, y1 = region or (0, 0, S.W, S.H)
    cols = [pal["accent"], pal["accent2"], pal["ink"], pal["panel"]]
    for _ in range(n):
        k = r.choice(kinds)
        x, y = r.uniform(x0, x1), r.uniform(y0, y1)
        s = S.u * r.uniform(0.03, 0.09)
        col = alpha_col or r.choice(cols)
        if k == "sparkle":
            E.art_sparkle(S, x, y, s, col, points=r.choice([4, 4, 8]), rot=r.uniform(0, 45))
        elif k == "emoji":
            E.art_emoji(S, r.choice(emoji_pool or ARTSY), x, y, s * 1.2, rot=r.uniform(-25, 25), sticker=r.random() < 0.3)
        elif k == "dots":
            E.art_dots(S, x, y, s * 2.2, s * 1.6, col, s * 0.5, s * 0.1)
        elif k == "squiggle":
            E.art_squiggle(S, x, y, s * 2.2, col, rot=r.uniform(-40, 40))
        elif k == "snow":
            E.art_snowflake(S, x, y, s * 1.4, col, rot=r.uniform(0, 60))


def hero_art(S, th, ev, cx, cy, size, rot=0.0):
    """one big illustration: emoji sticker or a procedural drawing"""
    r, pal = S.r, th["pal"]
    k = r.choice(["emoji", "emoji", "glass", "balloons", "flower", "moon", "sun", "pine"])
    if k == "emoji":
        E.art_emoji(S, r.choice(ev["emoji"]), cx, cy, size, rot, sticker=r.random() < 0.5, shadow=True)
    elif k == "glass":
        E.art_glass(S, cx, cy, size, pal["accent2"], (250, 245, 225), rot)
    elif k == "balloons":
        E.art_balloons(S, cx, cy, size, [pal["accent"], pal["accent2"], (250, 200, 80)], rot)
    elif k == "flower":
        E.art_flower(S, cx, cy, size, pal["accent"], (250, 210, 90), r.choice([6, 8]), rot)
    elif k == "moon":
        E.art_moon(S, cx, cy, size, (250, 235, 170), rot=rot)
    elif k == "sun":
        E.art_sun(S, cx, cy, size, (250, 200, 70), rot=rot)
    else:
        E.art_pine(S, cx, cy + size * 0.5, size, [(30, 90, 60), (45, 115, 75), (35, 100, 65)], rot=rot)


def background(S, th, kind=None, light=False):
    r, pal = S.r, th["pal"]
    kind = kind or r.choice(["gradient", "gradient", "solid", "stripes", "dots", "circles", "paper", "confetti", "fabric", "diag"])
    if kind == "fabric":
        base = pal["bg"]
        yy, xx = np.mgrid[0:S.H, 0:S.W]
        ph = r.uniform(0, 6)
        shade = 0.5 + 0.5 * np.sin(xx / S.W * 6 + yy / S.H * 3 + ph) * np.cos(yy / S.H * 4 - xx / S.W * 2)
        shade = np.array(Image.fromarray((shade * 255).astype("uint8")).filter(ImageFilter.GaussianBlur(S.u * 0.02)), float) / 255
        arr = np.array(base, float) * (0.93 + 0.12 * shade[..., None]) + np.random.default_rng(r.randint(0, 10 ** 9)).normal(0, 3, (S.H, S.W, 1))
        S.img = Image.fromarray(np.clip(arr, 0, 255).astype("uint8"), "RGB")
        return
    ctx = types.SimpleNamespace(r=r, th=dict(pal=pal, bg_kind=kind if kind != "solid" else "solid", border=None), W=S.W, H=S.H, u=S.u)
    R.draw_background(ctx)
    S.img = ctx.img.convert("RGB")


def kicker(S, th, text, pos, anchor, color, size=None, **kw):
    size = size or S.u * 0.02
    return S.text_line(text, th["kick"], size, color, pos, anchor, label="other", upper=True, track=0.16, **kw)


# ----------------------------------------------------------------------------------------------
# A. speakers on a gradient, photo circles with name tickets
# ----------------------------------------------------------------------------------------------
def t_speakers(S, ev, th):
    W, H, u, r, pal = S.W, S.H, S.u, S.r, th["pal"]
    background(S, th, "gradient")
    ink = pal["ink"]
    art_c = R.mix(pal["bg"], pal["dark_ink"], 0.5) if not pal["dark"] else R.mix(pal["bg"], pal["light_ink"], 0.4)
    E.art_wavy_rings(S, W * r.choice([0.97, 0.03]), H * r.uniform(0.2, 0.3), u * 0.2, art_c, n=9, rot=r.uniform(0, 360))
    E.art_wavy_rings(S, W * r.choice([0.02, 0.98]), H * r.uniform(0.7, 0.85), u * 0.22, art_c, n=9, rot=r.uniform(0, 360))
    # title
    res = S.best_split(ev["title"], th["title"], W * 0.8, H * 0.2, u * 0.12, u * 0.05, 2, th["track"], th["upper"], th["xscale"], 1.0)
    lines, size = res
    y = H * 0.05
    for ln in lines:
        S.text_line(ln, th["title"], size, ink, (W / 2, y), "ct", label="title", upper=th["upper"], xscale=th["xscale"], track=th["track"], fx=title_fx(th, ink, size))
        y += size * 1.02
    # info pill
    ps = u * 0.027
    pill_h = ps * 2.2 + (len(ev["loc_lines"]) > 0) * ps * 1.9
    pill_w = W * 0.74
    top = y + H * 0.02
    pill_c = (250, 248, 250) if r.random() < 0.7 else pal["panel"]
    rrect(S, (W / 2 - pill_w / 2, top, W / 2 + pill_w / 2, top + pill_h), ps * 0.4, pill_c, shadow=True)
    pink = R.ink_on(pal, pill_c) if pill_c != (250, 248, 250) else (60, 30, 95) if not pal["dark"] else pal["bg"]
    pink = R.ensure_contrast(pal["accent"], pill_c, 5.0) if R.contrast(pal["accent"], pill_c) > 3 else pal["dark_ink"]
    fnt = th["body_b"]
    sep = r.choice([" - ", " | ", "  •  "])
    row = [("•", "other", fnt, ps, pink, False), (ev["day"], "day", fnt, ps, pink, True), (sep.strip(), "other", fnt, ps, pink, False),
           (ev["time"], "time", fnt, ps, pink, True), ("•", "other", fnt, ps, pink, False)]
    max_w = pill_w * 0.94
    while sum(S.measure(t, f, s, 0, u_)["w"] for t, _, f, s, _, u_ in row) + ps * 1.6 * 4 > max_w and ps > 10:
        ps *= 0.93
        row = [(t, lb, f, ps, c, up) for t, lb, f, _, c, up in row]
    place_row(S, row, top + ps * 1.6, W / 2, ps * 1.6)
    loc_txt = " · ".join(ev["loc_lines"][:2]) if len(" · ".join(ev["loc_lines"][:2])) < 54 else ev["loc_lines"][0]
    S.text_line(" ".join(ev["loc_lines"]) if len(" ".join(ev["loc_lines"])) < 60 else ev["loc_lines"][0], fnt, ps * 0.78, pink, (W / 2, top + ps * 3.2), "cs", label="location", upper=False)
    y = top + pill_h + H * 0.012
    # extra location lines that did not fit are dropped from annotation by construction (we only annotate what we drew)
    if ev["desc"]:
        res = S.fit_paragraph(ev["desc"], th["body"], ink, (W * 0.14, y, W * 0.72, H * 0.075), u * 0.032, u * 0.022, align="c", label="description", leading=1.22)
        if res:
            y = res[0] + H * 0.01
    # photos
    n = r.choice([1, 2, 3])
    names = [C.person(r).upper() for _ in range(n)]
    bottom = H * 0.86
    avail = bottom - y
    photos = []
    if n == 1:
        d = min(W * 0.62, avail * 0.86)
        photos = [(W / 2 - d / 2, y + (avail - d - d * 0.18) / 2, d)]
    elif n == 2:
        d = min(W * 0.42, avail * 0.8)
        gap = W * 0.06
        photos = [(W / 2 - d - gap / 2, y + (avail - d * 1.18) / 2, d), (W / 2 + gap / 2, y + (avail - d * 1.18) / 2, d)]
    else:
        d = min(W * 0.36, avail * 0.42)
        photos = [(W / 2 - d / 2, y, d), (W * 0.5 - d * 1.05, y + avail * 0.5, d), (W * 0.5 + d * 0.05, y + avail * 0.5, d)]
    for (px, py, d), nm in zip(photos, names):
        av = E.photo_avatar(int(d), r)
        S.paste_photo(av, int(px), int(py), "circle", shadow=True)
        tw, th_ = d * 1.05, d * 0.19
        ticket(S, (px + d / 2 - tw / 2, py + d - th_ * 0.1, px + d / 2 + tw / 2, py + d - th_ * 0.1 + th_), (244, 244, 248))
        fs = th_ * 0.46
        while S.text_width(nm, fnt, fs, 0, False) > tw * 0.82:
            fs *= 0.93
        S.text_line(nm, fnt, fs, (70, 30, 100) if not pal["dark"] else pal["bg"], (px + d / 2, py + d - th_ * 0.1 + th_ / 2), "cm", label="other", autocolor=False)
    # footer logo + org
    org = C.org(r).upper()
    parts = org.split(" ", 1) if len(org) < 20 else [org]
    fy = H * 0.925
    fs = u * 0.022
    lw = S.text_width(parts[-1], th["kick"], fs, 0, False) + u * 0.07
    lx = W / 2 - lw / 2
    rrect(S, (lx - u * 0.035, fy - u * 0.026, lx + u * 0.003, fy + u * 0.026), u * 0.01, pal["accent"])
    S.text_line(org[0], th["kick"], u * 0.03, R.ink_on(pal, pal["accent"]), (lx - u * 0.016, fy), "cm", label=None, register=False, autocolor=False)
    oy = fy - (fs * 0.55 if len(parts) > 1 else 0)
    for i, p in enumerate(parts):
        S.text_line(p, th["kick"], fs, ink, (lx + u * 0.03, oy + i * fs * 1.15), "lm", label="other")


# ----------------------------------------------------------------------------------------------
# B. arched title on a dark panel, art in the corners
# ----------------------------------------------------------------------------------------------
def t_arch(S, ev, th):
    W, H, u, r, pal = S.W, S.H, S.u, S.r, th["pal"]
    u = min(u, H * 1.05)                       # landscape canvases are short: size things from the height
    background(S, th, r.choice(["solid", "gradient", "dots", "stripes"]))
    m = u * 0.05
    frame = pal["accent"] if r.random() < 0.7 else pal["accent2"]
    S.img.paste(frame, (0, 0, W, H))
    for _ in range(3):
        E.art_blob(S, r.choice([0, W]) + r.uniform(-0.05, 0.05) * W, r.uniform(0.1, 0.9) * H, u * r.uniform(0.12, 0.2), r.choice([pal["accent2"], pal["panel"]]), irr=0.3)
    panel = R.mix(pal["dark_ink"], pal["bg"], 0.15) if r.random() < 0.8 else R.mix(pal["bg"], (0, 0, 0), 0.5)
    rrect(S, (m, m, W - m, H - m), u * 0.04, panel)
    pc = [R.ensure_contrast(c, panel, 4.0) for c in (pal["accent"], pal["accent2"], pal["light_ink"] if R.lum(panel) < 0.3 else pal["dark_ink"])]
    # big art in the corners (behind text)
    pool = ev["emoji"] + ARTSY
    for (cx, cy) in [(W * 0.1, H * 0.9), (W * 0.9, H * 0.88), (W * 0.9, H * 0.35), (W * 0.1, H * 0.3)][: r.randint(3, 4)]:
        E.art_emoji(S, r.choice(pool), cx, cy, u * r.uniform(0.17, 0.26), rot=r.uniform(-25, 25), sticker=r.random() < 0.4, shadow=True)
    E.art_confetti(S, 14, [pal["accent"], pal["accent2"], pal["light_ink"]], (u * 0.008, u * 0.018), region=(m, m, W - m, H - m))
    # organiser line
    S.text_line(acronym(r), th["kick"], u * 0.034, pc[0], (W / 2, H * 0.065), "ct", label="other", track=0.06)
    # arched title (1-2 lines, concentric)
    title = ev["title"]
    res = S.best_split(title, th["title"], W * (0.78 if W < H * 1.2 else 0.5), H * 0.3, u * 0.115, u * 0.05, 2, th["track"], True, th["xscale"], 1.0)
    lines, size = res
    L = max(S.text_width(l, th["title"], size, th["track"], True, th["xscale"]) for l in lines)
    Rr = max(W * 0.55, L / 1.5)
    apex = H * 0.15 + size
    cyc = apex + Rr - size * 0.8
    bottoms = []
    for i, ln in enumerate(lines):
        rad = Rr - i * size * 1.05
        col = pal["accent2"] if i % 2 == 0 and r.random() < 0.3 else pc[1] if i == 0 else pc[1]
        bb = S.path_text(ln, th["title"], size, pc[1], S.arc_up(W / 2, cyc, rad), label="title", track=th["track"], upper=True, xscale=th["xscale"], fx=title_fx(th, pc[1], size))
        bottoms.append(bb[3])
    y = max(bottoms) + H * 0.03
    # centre stack (only add what still fits above the footer)
    fs = u * 0.05
    foot = H * 0.935
    for t_, lb in [(ev["day"], "day"), (ev["time"], "time")]:
        y = S.paragraph(t_, th["body_b"], fs, pc[0], W * 0.1, y, W * 0.8, "c", 1.28, lb, upper=(lb == "day" and th["upper"]))
    for i, ln in enumerate(ev["loc_lines"][:3]):
        sz = fs if i == 0 else fs * 0.72
        if y + sz * 1.3 > foot - u * 0.03:
            break
        y = S.paragraph(ln, th["body_b"], sz, pc[0], W * 0.1, y, W * 0.8, "c", 1.25, "location")
    y += H * 0.012
    if ev["desc"] and foot - y > u * 0.08:
        res = S.fit_paragraph(ev["desc"], th["body_b"], pc[2], (W * 0.2, y, W * 0.6, foot - u * 0.05 - y), u * 0.04, u * 0.024, align="c", label="description", leading=1.25)
        if res:
            y = res[0] + H * 0.01
    for ex in ev["extras"][:2]:
        if y + u * 0.045 < foot - u * 0.02:
            S.text_line(ex, th["body"], u * 0.028, pc[1], (W / 2, y), "ct", label="other")
            y += u * 0.04
    S.text_line(ev["contact"], th["body_b"], u * 0.026, pal["light_ink"] if R.lum(panel) < 0.3 else pal["dark_ink"], (W / 2, foot), "ct", label="contact", max_w=W * 0.8)


# ----------------------------------------------------------------------------------------------
# C. invitation: text column on the left, big watercolour-ish art on the right
# ----------------------------------------------------------------------------------------------
def t_invite(S, ev, th):
    W, H, u, r, pal = S.W, S.H, S.u, S.r, th["pal"]
    background(S, th, "fabric" if r.random() < 0.5 else "paper")
    ink = pal["dark_ink"] if R.lum(pal["bg"]) > 0.5 else pal["light_ink"]
    disp = r.choice([th["elegant"], th["title"]]) if True else th["title"]
    acc = R.ensure_contrast(pal["accent"], pal["bg"], 4.2)
    soft = R.mix(pal["bg"], pal["accent2"], 0.35)
    # art on the right
    k = r.choice(["pine", "balloons", "flowers", "emoji2", "moon"])
    if k == "pine":
        E.art_pine(S, W * 0.82, H * 1.02, H * 0.86, [(70, 100, 60), (95, 125, 70), (80, 110, 65), (110, 130, 80)])
    elif k == "balloons":
        E.art_balloons(S, W * 0.8, H * 0.5, u * 0.7, [pal["accent"], pal["accent2"], (250, 205, 90)], rot=r.uniform(-8, 8))
    elif k == "flowers":
        for i in range(r.randint(3, 5)):
            E.art_flower(S, W * r.uniform(0.7, 0.95), H * r.uniform(0.15, 0.9), u * r.uniform(0.2, 0.4), r.choice([pal["accent"], pal["accent2"], soft]), (250, 215, 100), r.choice([6, 8, 10]), r.uniform(0, 40))
    elif k == "emoji2":
        pool = ev["emoji"]
        E.art_emoji(S, r.choice(pool), W * 0.8, H * 0.35, u * 0.45, rot=r.uniform(-10, 10), shadow=True)
        E.art_emoji(S, r.choice(ARTSY), W * 0.78, H * 0.75, u * 0.3, rot=r.uniform(-10, 10), shadow=True)
    else:
        E.art_moon(S, W * 0.8, H * 0.3, u * 0.5, (240, 225, 160), rot=r.uniform(-20, 20))
        for _ in range(8):
            E.art_sparkle(S, W * r.uniform(0.6, 0.95), H * r.uniform(0.05, 0.9), u * r.uniform(0.02, 0.05), (245, 225, 150), 4)
    decor_scatter(S, th, r.randint(5, 9), (0, 0, W * 0.62, H), kinds=("snow", "sparkle"), alpha_col=soft if R.contrast(soft, pal["bg"]) > 1.15 else R.mix(pal["bg"], ink, 0.12))
    cx, colw = W * 0.31, W * 0.5
    y = H * 0.09
    if r.random() < 0.8:
        E.art_emoji(S, r.choice(ev["emoji"] + ["🔔", "🕯️", "🍃"]), cx, y + u * 0.06, u * 0.14, rot=r.uniform(-8, 8))
        y += u * 0.15
    pre = r.choice(INVITES)
    S.text_line(pre, th["body"], u * 0.03, R.mix(ink, pal["bg"], 0.3), (cx, y), "ct", label="other", track=0.08)
    y += u * 0.055
    words = ev["title"].split()
    if len(words) >= 2 and r.random() < 0.75:
        a, b = " ".join(words[:max(1, len(words) // 2)]), " ".join(words[max(1, len(words) // 2):])
        if len(words) == 2 or r.random() < 0.5:
            a, b = words[0], " ".join(words[1:])
        parts = [(a, 1.0), (b, 0.62)]
    else:
        parts = [(ev["title"], 1.0)]
    for t, f in parts:
        sz = u * 0.115 * f
        while S.text_width(t, disp, sz, 0, False) > colw * 1.12 and sz > 14:
            sz *= 0.94
        S.text_line(t, disp, sz, acc if f == 1.0 else R.ensure_contrast(pal["accent2"], pal["bg"], 4.0), (cx, y), "ct", label="title", fx=title_fx(th, acc, sz) if th["fxmode"] == "shadow" else None)
        y += sz * 1.12
    y += u * 0.02
    if ev["desc"]:
        res = S.fit_paragraph(ev["desc"], th["body_i"], ink, (cx - colw / 2, y, colw, H * 0.12), u * 0.03, u * 0.022, align="c", label="description", leading=1.3)
        if res:
            y = res[0] + u * 0.03
    # date
    st = day_stack(ev, "wd_num_mo") if r.random() < 0.75 else None
    if st:
        S.text_line(st[0], th["body"], u * 0.038, ink, (cx, y), "ct", label="day", track=0.06)
        y += u * 0.045
        S.text_line(st[1], disp, u * 0.115, acc, (cx, y), "ct", label="day")
        y += u * 0.125
        S.text_line(st[2], th["body"], u * 0.038, ink, (cx, y), "ct", label="day", track=0.06)
        y += u * 0.07
    else:
        y = S.paragraph(ev["day"], disp, u * 0.055, acc, cx - colw * 0.55, y, colw * 1.1, "c", 1.2, "day") + u * 0.012
    y = S.paragraph(ev["time"], th["body"], u * 0.032, ink, cx - colw * 0.55, y, colw * 1.1, "c", 1.3, "time", upper=True, track=0.06) + u * 0.012
    for ln in ev["loc_lines"][:3]:
        y = S.paragraph(ln, th["body"], u * 0.03, ink, cx - colw * 0.55, y, colw * 1.1, "c", 1.3, "location", upper=True, track=0.04)
    y += u * 0.005
    y += u * 0.02
    lines = [("RSVP in advance by contacting us at", "other", th["body"]), (phone(r), "contact", th["body_i"]), ("or sending an email to", "other", th["body"]),
             (email(r), "contact", th["body_i"]), ("if you plan on attending.", "other", th["body"])]
    for t, lb, f in lines:
        if y > H * 0.95:
            break
        S.text_line(t, f, u * 0.026, ink, (cx, y), "ct", label=lb)
        y += u * 0.045


# ----------------------------------------------------------------------------------------------
# D. photo poster with huge type
# ----------------------------------------------------------------------------------------------
def t_poster(S, ev, th):
    W, H, u, r, pal = S.W, S.H, S.u, S.r, th["pal"]
    dark = r.random() < 0.8
    bg = r.choice([(18, 22, 22), (14, 14, 18), R.mix(pal["dark_ink"], (0, 0, 0), 0.5)]) if dark else (240, 238, 232)
    S.img.paste(bg, (0, 0, W, H))
    fg = (244, 244, 242) if dark else (20, 20, 20)
    mx = W * 0.135
    ph = int(H * 0.56)
    pw = int(W * 0.73)
    kind = r.choice(["bokeh", "landscape", "abstract"])
    photo = E.PHOTO_FNS[kind](pw, ph, r, mono=r.random() < 0.6)
    S.paste_photo(photo, int(mx), int(H * 0.2), r.choice(["arch", "circle", "rounded", "blob"]), shadow=False)
    fnt = th["title"]
    # date stack (right) first, so the title can use whatever height is left underneath
    st = day_stack(ev, "caps3") if r.random() < 0.8 else None
    rx = W - mx
    yy = H * 0.19
    big = u * 0.12
    if st:
        for t_ in st:
            while S.text_width(t_, fnt, big, 0, False, 0.9) > W * 0.36:
                big *= 0.94
        for t_ in st:
            S.text_line(t_, fnt, big, fg, (rx, yy), "rt", label="day", xscale=0.9)
            yy += big * 0.9
    else:
        for ln in S.wrap(ev["day"], fnt, u * 0.08, W * 0.36, 0, True, 0.9)[:3]:
            S.text_line(ln, fnt, u * 0.08, fg, (rx, yy), "rt", label="day", upper=True, xscale=0.9)
            yy += u * 0.078
    yy += u * 0.012
    yy = S.paragraph(ev["time"], th["body"], u * 0.034, fg, rx - W * 0.36, yy, W * 0.36, "r", 1.2, "time", upper=True) + u * 0.01
    for ln in ev["loc_lines"][:2]:
        yy = S.paragraph(ln, th["body"], u * 0.026, fg, rx - W * 0.36, yy, W * 0.36, "r", 1.2, "location", upper=True)
    # title bottom-left (huge, tight) in the height that is left
    top_t = max(yy + H * 0.015, H * 0.6)
    res = S.best_split(ev["title"], fnt, W * 0.7, max(H * 0.06, H * 0.885 - top_t), u * 0.2, u * 0.06, 3, 0, True, 0.9, 0.86)
    lines, size = res
    y = H * 0.885 - len(lines) * size * 0.86
    for ln in lines:
        S.text_line(ln, fnt, size, fg, (mx, y), "lt", label="title", upper=True, xscale=0.9)
        y += size * 0.86
    # tagline stacked top-left
    tag = f"JOIN US FOR A NIGHT OF {r.choice(TAG_POOL)} AND {r.choice(TAG_POOL)}!"
    tl = S.wrap(tag, fnt, u * 0.052, W * 0.2, 0, True, 0.82)
    ty = H * 0.07
    for ln in tl:
        S.text_line(ln, fnt, u * 0.052, fg, (mx, ty), "lt", label="other", upper=True, xscale=0.82)
        ty += u * 0.052 * 0.88
    # description top right
    if ev["desc"]:
        S.fit_paragraph(ev["desc"], th["body"], fg, (W * 0.37, H * 0.075, W * 0.5, H * 0.1), u * 0.026, u * 0.018, align="l", label="description", leading=1.08, upper=True)
    # bottom row
    by = H * 0.915
    ex = ev["extras"][:1] or [r.choice(C.PRICES)]
    for i, e_ in enumerate(S.wrap(ex[0], th["body"], u * 0.035, W * 0.3, 0, True)[:2]):
        S.text_line(e_, th["body"], u * 0.035, fg, (mx, by + i * u * 0.04), "lt", label="other", upper=True)
    S.text_line("FOR MORE INFORMATION", th["body"], u * 0.025, fg, (W * 0.42, by), "lt", label="other")
    S.text_line(ev["contact"].upper() if "@" not in ev["contact"] else ev["contact"], th["body"], u * 0.04, fg, (W * 0.42, by + u * 0.035), "lt", label="contact")


# ----------------------------------------------------------------------------------------------
# E. retro: blob panel, stacked condensed title, pills
# ----------------------------------------------------------------------------------------------
def t_retro(S, ev, th):
    W, H, u, r, pal = S.W, S.H, S.u, S.r, th["pal"]
    bg = pal["bg"] if R.lum(pal["bg"]) < 0.5 else R.mix(pal["bg"], pal["accent"], 0.4)
    S.img.paste(bg, (0, 0, W, H))
    cream = (252, 246, 224)
    blob = R.mix(bg, cream, 0.22)
    pill = R.mix(bg, cream, 0.5)
    fg = cream if R.contrast(cream, bg) > 3 else pal["dark_ink"]
    E.art_blob(S, W * 0.5, H * 0.3, u * 0.55, blob, irr=0.15, rot=r.uniform(-15, 15))
    E.art_sparkle(S, W * r.uniform(0.78, 0.9), H * 0.12, u * 0.1, cream, 8, pinch=0.2)
    E.art_sparkle(S, W * r.uniform(0.1, 0.2), H * 0.37, u * 0.09, cream, 4)
    E.art_confetti(S, 5, [cream], (u * 0.012, u * 0.02), region=(W * 0.78, H * 0.38, W * 0.92, H * 0.48))
    fnt = th["title"]
    # pill on top
    inv = r.choice(INVITES).upper()
    ps = u * 0.038
    iw = S.text_width(inv, th["kick"], ps, 0.04, False) + ps * 2
    rrect(S, (W * 0.5 - iw / 2 - W * 0.12, H * 0.09, W * 0.5 + iw / 2 - W * 0.12, H * 0.09 + ps * 2.4), ps * 1.2, pill)
    S.text_line(inv, th["kick"], ps, R.ensure_contrast(fg, pill, 2.0) if R.contrast(fg, pill) < 3 else fg, (W * 0.5 - W * 0.12, H * 0.09 + ps * 1.2), "cm", label="other", track=0.04)
    res = S.best_split(ev["title"], fnt, W * 0.74, H * 0.3, u * 0.2, u * 0.08, 3, 0, True, 0.8, 0.95)
    lines, size = res
    y = H * 0.17
    for ln in lines:
        S.text_line(ln, fnt, size, fg, (W * 0.5, y), "ct", label="title", upper=True, xscale=0.8, fx=title_fx(th, fg, size))
        y += size * 0.98
    # art lower-left
    hero_art(S, th, ev, W * 0.27, H * 0.64, u * 0.42, rot=r.uniform(-8, 8))
    E.art_confetti(S, 4, [cream], (u * 0.012, u * 0.02), region=(W * 0.08, H * 0.74, W * 0.18, H * 0.8))
    # right column pills
    rx = W * 0.71
    ytop = max(y + H * 0.02, H * 0.5)
    ds = u * 0.052
    dw = S.text_width(ev["day"], fnt, ds, 0, True, 0.8) + ds * 1.4
    if dw > W * 0.42:
        ds *= W * 0.42 / dw
        dw = W * 0.42
    rrect(S, (rx - dw / 2, ytop, rx + dw / 2, ytop + ds * 1.9), ds * 0.95, pill)
    S.text_line(ev["day"], fnt, ds, fg, (rx, ytop + ds * 0.95), "cm", label="day", upper=True, xscale=0.8)
    S.text_line(ev["time"], th["body_b"], u * 0.028, fg, (rx, ytop + ds * 2.5), "cm", label="time", upper=True)
    ly = ytop + ds * 3.3
    venue = ev["loc_lines"][0]
    vs = u * 0.045
    vl = S.wrap(venue, fnt, vs, W * 0.4, 0, True, 0.8)[:2]
    while any(S.text_width(x_, fnt, vs, 0, True, 0.8) > W * 0.4 for x_ in vl) and vs > u * 0.03:
        vs *= 0.94
        vl = S.wrap(venue, fnt, vs, W * 0.4, 0, True, 0.8)[:2]
    vw = max(S.text_width(x_, fnt, vs, 0, True, 0.8) for x_ in vl)
    ph2 = vs * (1.9 if len(vl) == 1 else 3.0)
    rrect(S, (rx - vw / 2 - vs * 0.6, ly, rx + vw / 2 + vs * 0.6, ly + ph2), vs * 0.95, pill)
    for i_, x_ in enumerate(vl):
        S.text_line(x_, fnt, vs, fg, (rx, ly + ph2 / 2 + (i_ - (len(vl) - 1) / 2) * vs * 1.05), "cm", label="location", upper=True, xscale=0.8)
    vs = vs * ph2 / (vs * 1.9)
    yy = ly + vs * 2.6
    for ln in ev["loc_lines"][1:3]:
        yy = S.paragraph(ln, th["body_b"], u * 0.026, fg, rx - W * 0.2, yy, W * 0.4, "c", 1.2, "location")
    # tagline row + site
    items = [r.choice(["DRINKS", "FOOD", "MUSIC", "GAMES", "PRIZES", "DANCING", "SNACKS", "ART", "RAFFLE", "LIVE MUSIC", "DJ", "SMALL PLATES"]) for _ in range(3)]
    tag = " - ".join(dict.fromkeys(items))
    ts = u * 0.05
    while S.text_width(tag, fnt, ts, 0, True, 0.8) > W * 0.84:
        ts *= 0.94
    S.text_line(tag, fnt, ts, fg, (W / 2, H * 0.865), "cm", label="other", upper=True, xscale=0.8)
    if ev["desc"]:
        S.fit_paragraph(ev["desc"], th["body"], fg, (W * 0.08, H * 0.755, W * 0.34, H * 0.1), u * 0.026, u * 0.019, align="l", label="description", leading=1.2)
    cs = u * 0.03
    cw = S.text_width(ev["contact"], th["body_b"], cs, 0.04, False) + cs * 3
    rrect(S, (W / 2 - cw / 2, H * 0.915, W / 2 + cw / 2, H * 0.915 + cs * 2.4), cs * 1.2, pill)
    S.text_line(ev["contact"], th["body_b"], cs, fg, (W / 2, H * 0.915 + cs * 1.2), "cm", label="contact", track=0.04)


# ----------------------------------------------------------------------------------------------
# G. round stamp with curved title and curved date
# ----------------------------------------------------------------------------------------------
def t_stamp(S, ev, th):
    W, H, u, r, pal = S.W, S.H, S.u, S.r, th["pal"]
    background(S, th, r.choice(["gradient", "confetti", "solid", "circles"]))
    cx = W / 2
    Rc = min(W * 0.36, H * 0.26)
    cy = H * 0.1 + Rc * 1.15
    panel = pal["panel"] if R.contrast(pal["panel"], pal["bg"]) > 1.4 else pal["dark_ink"]
    for k, (rr, col) in enumerate([(Rc * 1.06, pal["accent"]), (Rc, panel), (Rc * 0.93, None)]):
        if col:
            ImageDraw.Draw(S.img).ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=col)
    d = ImageDraw.Draw(S.img)
    d.ellipse([cx - Rc * 0.93, cy - Rc * 0.93, cx + Rc * 0.93, cy + Rc * 0.93], outline=pal["light_ink"] if R.lum(panel) < 0.4 else pal["dark_ink"], width=max(2, int(u * 0.004)))
    ink = R.ensure_contrast(pal["light_ink"], panel, 4.5) if R.lum(panel) < 0.4 else pal["dark_ink"]
    hl = R.ensure_contrast(pal["accent2"], panel, 3.5)
    # outer arc text
    inv = r.choice(INVITES).upper()
    outer = Rc * 1.12
    S.path_text(inv, th["kick"], u * 0.03, R.ensure_contrast(pal["ink"], pal["bg"], 3.5), S.arc_up(cx, cy, outer), label="other", track=0.12)
    maxw = Rc * 1.55
    for _ in range(14):
        lines, size = S.best_split(ev["title"], th["title"], maxw, Rc * 0.7, u * 0.1, u * 0.04, 2, th["track"], True, th["xscale"], 1.0)
        r1 = Rc * 0.78
        ok = all(S.text_width(ln, th["title"], size, th["track"], True, th["xscale"]) / max(r1 - i * size * 1.08, 1) < 2.0 for i, ln in enumerate(lines))
        if ok and (r1 - (len(lines) - 1) * size * 1.08) > size * 1.6:
            break
        maxw *= 0.9
    for i, ln in enumerate(lines):
        rad = r1 - i * size * 1.08
        S.path_text(ln, th["title"], size, ink if i == 0 else hl, S.arc_up(cx, cy, rad), label="title", track=th["track"], upper=True, xscale=th["xscale"], fx=title_fx(th, ink, size))
    hero_art(S, th, ev, cx, cy + Rc * 0.04, Rc * 0.45, rot=r.uniform(-10, 10))
    # date on the bottom arc, time on a smaller one
    ds = u * 0.04
    rad_d = Rc * 0.72
    while S.text_width(ev["day"], th["body_b"], ds, 0.04, True) > rad_d * 1.7 and ds > 12:
        ds *= 0.94
    S.path_text(ev["day"], th["body_b"], ds, ink, S.arc_down(cx, cy, rad_d), label="day", track=0.04, upper=True)
    ts = ds * 0.82
    S.path_text(ev["time"], th["body_b"], ts, hl, S.arc_down(cx, cy, rad_d - ds * 1.25), label="time", track=0.03, upper=True)
    # below: location, description, contact
    y = cy + Rc * 1.12 + H * 0.025
    for i, ln in enumerate(ev["loc_lines"][:3]):
        sz = u * (0.042 if i == 0 else 0.028)
        y = S.paragraph(ln, th["body_b"], sz, pal["ink"], cx - W * 0.41, y, W * 0.82, "c", 1.22, "location")
    y += H * 0.012
    if ev["desc"]:
        res = S.fit_paragraph(ev["desc"], th["body"], pal["ink"], (W * 0.16, y, W * 0.68, H * 0.12), u * 0.03, u * 0.02, align="c", label="description", leading=1.25)
        if res:
            y = res[0] + H * 0.01
    S.text_line(ev["contact"], th["body_b"], u * 0.027, pal["ink"], (cx, min(max(y + H * 0.01, H * 0.9), H * 0.95)), "ct", label="contact")


# ----------------------------------------------------------------------------------------------
# H. collage: polaroids, tilted title, sticky notes
# ----------------------------------------------------------------------------------------------
def t_collage(S, ev, th):
    W, H, u, r, pal = S.W, S.H, S.u, S.r, th["pal"]
    kinds = ["paper", "dots", "stripes", "grid", "solid"]
    background(S, th, r.choice(kinds))
    ink = pal["ink"]
    ang = r.uniform(-6, 6)
    # polaroids
    n = r.choice([2, 3])
    for i in range(n):
        pw = int(min(u * r.uniform(0.2, 0.25), H * 0.22))
        ph_ = int(pw * 1.2)
        px = (W * (0.2 + 0.3 * i)) + r.uniform(-0.04, 0.04) * W
        py = H * (0.63 + 0.04 * (i % 2)) + r.uniform(-0.01, 0.01) * H
        rot = r.uniform(-10, 10)
        photo = E.PHOTO_FNS[r.choice(["landscape", "abstract", "bokeh"])](int(pw * 0.88), int(pw * 0.88), r)
        frame = Image.new("RGB", (pw, ph_), (250, 248, 244))
        frame.paste(photo, (int(pw * 0.06), int(pw * 0.06)))
        S.paste_photo(frame, int(px - pw / 2), int(py - ph_ / 2), "rect", shadow=True, rot=rot)
        S.paste_rgba(_tape(S, u), px, py - ph_ / 2 + 4, r.uniform(-20, 20))
    # title block tilted
    res = S.best_split(ev["title"], th["title"], W * 0.8, H * 0.2, u * 0.12, u * 0.05, 2, th["track"], th["upper"], th["xscale"], 1.0)
    lines, size = res
    cx, cy = W / 2, H * 0.05 + len(lines) * size * 0.55
    for i, ln in enumerate(lines):
        dy = (i - (len(lines) - 1) / 2) * size * 1.05
        px, py = rotate_pts(cx, cy, 0, dy, ang)
        S.text_line(ln, th["title"], size, ink, (px, py), "cm", label="title", angle=ang, upper=th["upper"], xscale=th["xscale"], track=th["track"], fx=title_fx(th, ink, size))
    # date sticker (circle) + notes
    sy = H * 0.385
    st = day_stack(ev, "mo_num_wd")
    cxd = W * r.choice([0.2, 0.78])
    sr = u * 0.09
    ImageDraw.Draw(S.img).ellipse([cxd - sr, sy - sr, cxd + sr, sy + sr], fill=pal["accent"])
    ink_d = R.ink_on(pal, pal["accent"])
    if st:
        for i, t in enumerate(st):
            sz = u * (0.075 if i == 1 else 0.03)
            S.text_line(t, th["title"] if i == 1 else th["kick"], sz, ink_d, (cxd, sy + (i - 1) * u * 0.052), "cm", label="day", track=0.1 if i != 1 else 0)
    else:
        S.fit_paragraph(ev["day"], th["body_b"], ink_d, (cxd - sr * 0.8, sy - sr * 0.5, sr * 1.6, sr), u * 0.035, u * 0.02, align="c", label="day", leading=1.1)
    note_c = r.choice([(255, 244, 150), (255, 214, 224), (200, 235, 255), (220, 245, 200)])
    nx = W * (0.62 if cxd < W / 2 else 0.4)
    nw = W * 0.42
    rot2 = r.uniform(-4, 4)
    items = [(ev["time"], "time", th["body_b"], u * 0.036)] + [(ln, "location", th["body_b"] if i == 0 else th["body"], u * (0.032 if i == 0 else 0.025)) for i, ln in enumerate(ev["loc_lines"][:3])]
    rows = []
    for t_, lb, f, sz in items:
        for ln in S.wrap(t_, f, sz, nw * 0.88):
            rows.append((ln, lb, f, sz))
    nh = sum(sz * 1.3 for _, _, _, sz in rows) + u * 0.04
    ncy = sy + H * 0.01
    rot_rect(S, nx, ncy, nw, nh, rot2, note_c, shadow=True)
    nink = (40, 40, 48)
    yy = -nh / 2 + u * 0.02
    for ln, lb, f, sz in rows:
        px, py = rotate_pts(nx, ncy, 0, yy + sz * 0.65, rot2)
        S.text_line(ln, f, sz, nink, (px, py), "cm", label=lb, angle=rot2, autocolor=False, fit=False)
        yy += sz * 1.3
    if ev["desc"]:
        dn = r.choice([(255, 255, 255), (250, 246, 236)])
        dh = H * 0.1
        rot3 = r.uniform(-3, 3)
        dy_ = H * 0.875
        rot_rect(S, W / 2, dy_, W * 0.8, dh, rot3, dn, shadow=True)
        res = S.fit_paragraph(ev["desc"], th["body_i"], nink, (W * 0.12, dy_ - dh * 0.42, W * 0.76, dh * 0.84), u * 0.034, u * 0.02, align="c", label="description", leading=1.2, angle=rot3) \
            if abs(rot3) < 0.01 else _tilted_paragraph(S, ev["desc"], th["body_i"], nink, W / 2, dy_, W * 0.74, dh * 0.8, rot3)
    S.text_line(ev["contact"], th["body_b"], u * 0.028, ink, (W / 2, H * 0.955), "cm", label="contact")


def _tape(S, u):
    w, h = int(u * 0.09), int(u * 0.03)
    lay = Image.new("RGBA", (w, h), (240, 230, 170, 170))
    return lay


def _tilted_paragraph(S, text, font, color, cx, cy, w, h, ang):
    size = S.u * 0.034
    while size > S.u * 0.02:
        lines = S.wrap(text, font, size, w)
        if len(lines) * size * 1.2 <= h:
            break
        size *= 0.94
    lines = S.wrap(text, font, size, w)
    for i, ln in enumerate(lines):
        dy = (i - (len(lines) - 1) / 2) * size * 1.2
        px, py = rotate_pts(cx, cy, 0, dy, ang)
        S.text_line(ln, font, size, color, (px, py), "cm", label="description", angle=ang, autocolor=False)


# ----------------------------------------------------------------------------------------------
# I. split: photo panel on one side, text column on the other
# ----------------------------------------------------------------------------------------------
def t_split(S, ev, th):
    W, H, u, r, pal = S.W, S.H, S.u, S.r, th["pal"]
    background(S, th, r.choice(["solid", "gradient", "paper", "dots", "fabric", "stripes"]))
    ink, acc = pal["ink"], R.ensure_contrast(pal["accent"], pal["bg"], 3.2)
    m = u * 0.05
    land = W > H * 1.15
    left = r.random() < 0.5
    pw = int(W * (0.42 if land else 0.46))
    ph = int(H - 2 * m) if land else int(H * 0.86)
    px = int(m) if left else int(W - m - pw)
    py = int(m) if land else int(H * 0.07)
    photo = E.PHOTO_FNS[r.choice(["bokeh", "landscape", "abstract"])](pw, ph, r, mono=r.random() < 0.25)
    S.paste_photo(photo, px, py, r.choice(["rounded", "arch", "rect"]), shadow=True, border=((250, 248, 244), max(4, int(u * 0.008))) if r.random() < 0.5 else None)
    E.art_emoji(S, r.choice(ev["emoji"]), px + (pw if left else 0), py + ph * r.choice([0.1, 0.9]), u * 0.15, rot=r.uniform(-15, 15), sticker=True, shadow=True)
    tx = px + pw + m * 1.2 if left else m
    tw = (W - tx - m) if left else (px - m * 1.2 - tx)
    y = py
    S.text_line(r.choice(INVITES).upper(), th["kick"], u * 0.022, acc, (tx, y), "lt", label="other", track=0.14, max_w=tw)
    y += u * 0.05
    res = S.best_split(ev["title"], th["title"], tw, H * (0.34 if not land else 0.4), u * 0.1, u * 0.035, 4, th["track"], th["upper"], th["xscale"], 1.0)
    lines, size = res
    for ln in lines:
        S.text_line(ln, th["title"], size, ink, (tx, y), "lt", label="title", upper=th["upper"], xscale=th["xscale"], track=th["track"], fx=title_fx(th, ink, size), max_w=tw)
        y += size * 1.05
    y += u * 0.015
    S.img.paste(acc, (int(tx), int(y), int(tx + u * 0.12), int(y + max(4, u * 0.008))))
    y += u * 0.035
    if ev["desc"]:
        res = S.fit_paragraph(ev["desc"], th["body"], ink, (tx, y, tw, H * 0.17), u * 0.03, u * 0.02, align="l", label="description", leading=1.28)
        if res:
            y = res[0] + u * 0.025
    st = day_stack(ev, "mo_num_wd")
    if st:
        bs = u * 0.13
        rrect(S, (tx, y, tx + bs, y + bs), bs * 0.14, acc, shadow=True)
        bink = R.ink_on(pal, acc)
        for i, t_ in enumerate(st):
            sz = u * (0.06 if i == 1 else 0.024)
            S.text_line(t_, th["title"] if i == 1 else th["kick"], sz, bink, (tx + bs / 2, y + bs * (0.2 + 0.3 * i)), "cm", label="day", track=0.12 if i != 1 else 0, fit=False, autocolor=False)
        y += bs + u * 0.025
    else:
        y = S.paragraph(ev["day"], th["body_b"], u * 0.04, acc, tx, y, tw, "l", 1.2, "day") + u * 0.01
    y = S.paragraph(ev["time"], th["body_b"], u * 0.034, ink, tx, y, tw, "l", 1.25, "time") + u * 0.006
    for i, ln in enumerate(ev["loc_lines"][:3]):
        y = S.paragraph(ln, th["body"] if i else th["body_b"], u * (0.03 if i == 0 else 0.026), ink, tx, y, tw, "l", 1.25, "location")
    S.text_line(ev["contact"], th["body_b"], u * 0.025, ink, (tx, max(y + u * 0.02, (H - m - u * 0.03) if land else (py + ph - u * 0.03))), "lt", label="contact", max_w=tw)


# ----------------------------------------------------------------------------------------------
# J. ribbon: tilted banner(s) carrying the title and the date/time
# ----------------------------------------------------------------------------------------------
def t_ribbon(S, ev, th):
    W, H, u, r, pal = S.W, S.H, S.u, S.r, th["pal"]
    background(S, th, r.choice(["gradient", "confetti", "dots", "solid", "circles", "stripes"]))
    ink = pal["ink"]
    ang = r.choice([-1, 1]) * r.uniform(6, 12)
    rh = H * 0.19
    cy = H * 0.12 + rh / 2 + (W / 2) * math.sin(math.radians(abs(ang)))
    rc = pal["accent"]
    rrect(S, (W / 2 - W * 0.62, cy - rh / 2, W / 2 + W * 0.62, cy + rh / 2), 0, rc, shadow=True, angle=ang)
    tink = R.ink_on(pal, rc)
    res = S.best_split(ev["title"], th["title"], W * 0.8, rh * 0.84, u * 0.12, u * 0.04, 2, th["track"], th["upper"], th["xscale"], 1.0)
    lines, size = res
    for i, ln in enumerate(lines):
        dy = (i - (len(lines) - 1) / 2) * size * 1.05
        px, py = rotate_pts(W / 2, cy, 0, dy, ang)
        S.text_line(ln, th["title"], size, tink, (px, py), "cm", label="title", angle=ang, upper=th["upper"], xscale=th["xscale"], track=th["track"],
                    fit=False, fx=title_fx(th, tink, size))
    # thin second ribbon with date + time
    gap = rh * 0.08
    rh2 = H * 0.075
    off = rh / 2 + gap + rh2 / 2
    cx2, cy2 = rotate_pts(W / 2, cy, 0, off, ang)
    rc2 = pal["accent2"] if R.contrast(pal["accent2"], rc) > 1.3 else pal["dark_ink"]
    rrect(S, (cx2 - W * 0.62, cy2 - rh2 / 2, cx2 + W * 0.62, cy2 + rh2 / 2), 0, rc2, shadow=True, angle=ang)
    ink2 = R.ink_on(pal, rc2)
    fs = rh2 * 0.46
    row = [(ev["day"], "day", th["body_b"], fs, ink2, True), ("•", "other", th["body_b"], fs, ink2, False), (ev["time"], "time", th["body_b"], fs, ink2, True)]
    while sum(S.measure(t_, f, s_, 0, up)["w"] for t_, _, f, s_, _, up in row) + fs * 2.4 * 2 > W * 0.82 and fs > 10:
        fs *= 0.93
        row = [(t_, lb, f, fs, c, up) for t_, lb, f, _, c, up in row]
    place_row(S, row, cy2 + fs * 0.35, cx2, fs * 1.2, angle=ang)
    y = max(cy2 + rh2 / 2 + (W / 2) * math.sin(math.radians(abs(ang))), cy + rh / 2 + (W / 2) * math.sin(math.radians(abs(ang)))) + H * 0.04
    if y > H * 0.6:
        raise ValueError("ribbon too tall")
    for i, ln in enumerate(ev["loc_lines"][:3]):
        y = S.paragraph(ln, th["body_b"] if i == 0 else th["body"], u * (0.045 if i == 0 else 0.03), ink, W * 0.1, y, W * 0.8, "c", 1.25, "location")
    y += H * 0.015
    if ev["desc"]:
        res = S.fit_paragraph(ev["desc"], th["body"], ink, (W * 0.14, y, W * 0.72, H * 0.14), u * 0.034, u * 0.022, align="c", label="description", leading=1.3)
        if res:
            y = res[0] + H * 0.02
    if H * 0.9 - y > u * 0.16:
        hero_art(S, th, ev, W / 2, y + (H * 0.9 - y) / 2, min(u * 0.2, (H * 0.9 - y) * 0.85), rot=r.uniform(-12, 12))
    S.text_line(ev["contact"], th["body_b"], u * 0.027, ink, (W / 2, H * 0.945), "cm", label="contact", max_w=W * 0.8)


# ----------------------------------------------------------------------------------------------
# K. type poster: giant stacked title, three info columns
# ----------------------------------------------------------------------------------------------
def t_typeposter(S, ev, th):
    W, H, u, r, pal = S.W, S.H, S.u, S.r, th["pal"]
    bg = r.choice([pal["bg"], R.mix(pal["bg"], pal["accent"], 0.35), (244, 240, 230), (20, 20, 24), pal["accent"]])
    S.img.paste(bg, (0, 0, W, H))
    fg = R.ink_on(pal, bg)
    acc = R.ensure_contrast(pal["accent2"] if R.contrast(pal["accent2"], bg) > 2 else pal["accent"], bg, 2.6)
    m = u * 0.06
    fnt = th["title"]
    xs = r.choice([0.78, 0.85, 1.0])
    res = S.best_split(ev["title"], fnt, W - 2 * m, H * 0.5, u * 0.3, u * 0.07, 4, 0, True, xs, 0.86)
    lines, size = res
    if r.random() < 0.5:
        E.art_sparkle(S, W - m - u * 0.08, m + u * 0.08, u * 0.14, acc, r.choice([4, 8]), rot=r.uniform(0, 30))
    y = m
    for i, ln in enumerate(lines):
        outline_only = (i % 2 == 1) and r.random() < 0.6
        if outline_only:
            S.text_line(ln, fnt, size, bg, (m, y), "lt", label="title", upper=True, xscale=xs, fx={"outline": (fg, max(2, int(size * 0.035)))}, autocolor=False)
        else:
            S.text_line(ln, fnt, size, fg if i % 2 == 0 else acc, (m, y), "lt", label="title", upper=True, xscale=xs)
        y += size * 0.88
    y += H * 0.03
    info_y = max(y, H * 0.66)
    S.img.paste(fg, (int(m), int(info_y), int(W - m), int(info_y + max(2, u * 0.004))))
    gap = u * 0.03
    cw = (W - 2 * m - 2 * gap) / 3
    cols = [("DATE", [(ev["day"], "day")]), ("TIME", [(ev["time"], "time")]), ("PLACE", [(ln, "location") for ln in ev["loc_lines"][:3]])]
    bottom = info_y
    for k, (kick, items) in enumerate(cols):
        x = m + k * (cw + gap)
        yy = info_y + u * 0.02
        S.text_line(kick, th["kick"], u * 0.02, acc, (x, yy), "lt", label="other", track=0.16, max_w=cw)
        yy += u * 0.04
        for j, (txt, lb) in enumerate(items):
            yy = S.paragraph(txt, th["body_b"] if j == 0 else th["body"], u * (0.032 if j == 0 else 0.025), fg, x, yy, cw, "l", 1.22, lb, upper=(lb == "day" and th["upper"]))
        bottom = max(bottom, yy)
    yy = bottom + u * 0.02
    if ev["desc"] and H * 0.95 - yy > u * 0.08:
        res = S.fit_paragraph(ev["desc"], th["body"], fg, (m, yy, W * 0.62, H * 0.93 - yy - u * 0.03), u * 0.028, u * 0.019, align="l", label="description", leading=1.25)
        if res:
            yy = res[0]
    S.text_line(ev["contact"], th["body_b"], u * 0.025, fg, (W - m, H - m * 0.7), "rb", label="contact", max_w=W * 0.4)


TEMPLATES = {"speakers": t_speakers, "arch": t_arch, "invite": t_invite, "poster": t_poster, "retro": t_retro, "stamp": t_stamp, "collage": t_collage, "split": t_split, "ribbon": t_ribbon, "typeposter": t_typeposter}
LIGHT_THEME = {"invite"}
P_DESC = {"speakers": 0.5, "arch": 0.8, "invite": 0.6, "poster": 0.85, "retro": 0.5, "stamp": 0.75, "collage": 0.75, "split": 0.7, "ribbon": 0.65, "typeposter": 0.6}
