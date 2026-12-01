"""Flyer renderer: themes, backgrounds, text-flow engine with word-level boxes, 7 layouts, photo-style post-processing."""
import colorsys
import functools
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import backend.experiments.ImageDataset.flyer_dataset_complex_large.generator.content as C

FD = "/usr/share/fonts/truetype/"
FAMILIES = {
    "lib_sans": ("liberation/LiberationSans-Regular.ttf", "liberation/LiberationSans-Bold.ttf", "liberation/LiberationSans-Italic.ttf"),
    "lib_serif": ("liberation/LiberationSerif-Regular.ttf", "liberation/LiberationSerif-Bold.ttf", "liberation/LiberationSerif-Italic.ttf"),
    "dv_sans": ("dejavu/DejaVuSans.ttf", "dejavu/DejaVuSans-Bold.ttf", "dejavu/DejaVuSans-Oblique.ttf"),
    "dv_cond": ("dejavu/DejaVuSansCondensed.ttf", "dejavu/DejaVuSansCondensed-Bold.ttf", "dejavu/DejaVuSansCondensed-Oblique.ttf"),
    "dv_serif": ("dejavu/DejaVuSerif.ttf", "dejavu/DejaVuSerif-Bold.ttf", "dejavu/DejaVuSerif-Italic.ttf"),
    "carlito": ("crosextra/Carlito-Regular.ttf", "crosextra/Carlito-Bold.ttf", "crosextra/Carlito-Italic.ttf"),
    "caladea": ("crosextra/Caladea-Regular.ttf", "crosextra/Caladea-Bold.ttf", "crosextra/Caladea-Italic.ttf"),
    "poppins": ("google-fonts/Poppins-Regular.ttf", "google-fonts/Poppins-Bold.ttf", "google-fonts/Poppins-Italic.ttf"),
    "poppins_lt": ("google-fonts/Poppins-Light.ttf", "google-fonts/Poppins-Medium.ttf", "google-fonts/Poppins-LightItalic.ttf"),
    "free_sans": ("freefont/FreeSans.ttf", "freefont/FreeSansBold.ttf", "freefont/FreeSansOblique.ttf"),
    "free_serif": ("freefont/FreeSerif.ttf", "freefont/FreeSerifBold.ttf", "freefont/FreeSerifItalic.ttf"),
    "lib_mono": ("liberation/LiberationMono-Regular.ttf", "liberation/LiberationMono-Bold.ttf", "liberation/LiberationMono-Italic.ttf"),
    "dv_mono": ("dejavu/DejaVuSansMono.ttf", "dejavu/DejaVuSansMono-Bold.ttf", "dejavu/DejaVuSansMono-Oblique.ttf"),
}
EMOJI_FONT = FD + "noto/NotoColorEmoji.ttf"
SANS = ["lib_sans", "dv_sans", "carlito", "poppins", "free_sans", "poppins_lt", "dv_cond"]
SERIF = ["lib_serif", "dv_serif", "caladea", "free_serif"]
TITLE_BY_MOOD = {
    "elegant": SERIF + ["poppins_lt"], "formal": SERIF + ["carlito", "lib_sans"],
    "bold": ["dv_cond", "poppins", "lib_sans", "dv_sans", "free_sans"], "grunge": ["dv_cond", "lib_mono", "dv_mono", "lib_sans", "poppins"],
    "techy": ["dv_mono", "lib_mono", "dv_cond", "poppins", "carlito"], "playful": ["poppins", "carlito", "free_sans", "dv_sans"],
    "festive": ["poppins", "dv_serif", "caladea", "carlito"], "retro": ["dv_serif", "caladea", "lib_serif", "dv_cond", "poppins"],
    "minimal": ["poppins_lt", "carlito", "lib_sans", "free_sans"], "earthy": ["caladea", "lib_serif", "carlito", "dv_serif", "free_serif"],
}


@functools.lru_cache(maxsize=2048)
def font_at(path, size):
    return ImageFont.truetype(FD + path, max(6, int(size)))


def fam(name, k):
    return FAMILIES[name][k]


# ----------------------------------------------------------------------------- colour helpers
def lum(c):
    def f(v):
        v /= 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    return 0.2126 * f(c[0]) + 0.7152 * f(c[1]) + 0.0722 * f(c[2])


def contrast(a, b):
    la, lb = sorted((lum(a), lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def hsv(h, s, v):
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, max(0, min(1, s)), max(0, min(1, v)))
    return (int(r * 255), int(g * 255), int(b * 255))


def mix(a, b, t):
    return tuple(int(a[i] * (1 - t) + b[i] * t) for i in range(3))


def ensure_contrast(c, bg, target=3.2):
    """Nudge colour c toward black/white until it contrasts with bg."""
    toward = (255, 255, 255) if lum(bg) < 0.4 else (12, 12, 16)
    for t in np.linspace(0, 1, 21):
        cc = mix(c, toward, t)
        if contrast(cc, bg) >= target:
            return cc
    return toward


MOOD_STYLES = {
    "elegant": ["dark", "dark", "light", "pastel"], "formal": ["light", "dark", "light", "pastel"],
    "bold": ["vivid", "dark", "vivid", "mono"], "playful": ["vivid", "pastel", "vivid", "light"],
    "festive": ["vivid", "dark", "vivid", "pastel"], "earthy": ["light", "dark", "pastel"],
    "techy": ["dark", "dark", "mono", "vivid"], "retro": ["vivid", "light", "pastel"],
    "minimal": ["light", "light", "mono", "pastel"], "grunge": ["dark", "mono", "vivid"],
}


def make_palette(r, mood):
    if r.random() < 0.2:
        mood = r.choice(list(MOOD_STYLES))
    style = r.choice(MOOD_STYLES[mood])
    h = r.random()
    if mood == "earthy":
        h = r.choice([r.uniform(0.04, 0.12), r.uniform(0.2, 0.4)])
    if mood == "retro":
        h = r.choice([r.uniform(0.02, 0.14), r.uniform(0.45, 0.52)])
    if style == "dark":
        bg = hsv(h, r.uniform(0.3, 0.8), r.uniform(0.1, 0.3))
    elif style == "light":
        bg = hsv(h, r.uniform(0.0, 0.18), r.uniform(0.93, 1.0))
    elif style == "vivid":
        bg = hsv(h, r.uniform(0.6, 0.95), r.uniform(0.72, 0.95))
    elif style == "pastel":
        bg = hsv(h, r.uniform(0.15, 0.35), r.uniform(0.93, 1.0))
    else:
        bg = r.choice([(14, 14, 16), (244, 242, 236), (28, 28, 32), (232, 232, 228)])
    dark_bg = lum(bg) < 0.3
    light_ink = (250, 247, 240) if r.random() < 0.7 else hsv(h, 0.08, 0.98)
    dark_ink = hsv(h, r.uniform(0.2, 0.5), r.uniform(0.08, 0.2))
    ink = light_ink if contrast(light_ink, bg) > contrast(dark_ink, bg) else dark_ink
    ah = h + r.choice([0.5, 0.33, 0.66, 0.08, -0.08, 0.17, 0.5])
    if mood == "elegant" and dark_bg and r.random() < 0.6:
        accent = hsv(0.115, 0.55, 0.92)
    else:
        accent = hsv(ah, r.uniform(0.6, 0.95), r.uniform(0.85, 1.0) if dark_bg else r.uniform(0.5, 0.75))
    accent = ensure_contrast(accent, bg, 3.0)
    ah2 = ah + r.choice([0.1, -0.1, 0.25])
    accent2 = ensure_contrast(hsv(ah2, r.uniform(0.5, 0.9), 0.9 if dark_bg else 0.6), bg, 3.0)
    bg2 = hsv(h + r.uniform(-0.07, 0.07), r.uniform(0.3, 0.8) if style in ("dark", "vivid") else r.uniform(0.05, 0.3),
              min(1, max(0.08, (0.25 if dark_bg else 0.9) + r.uniform(-0.1, 0.1))))
    if style == "mono":
        bg2 = mix(bg, ink, 0.12)
    # panel: either accent block or inverted block
    panel = accent if r.random() < 0.6 else mix(bg, ink, r.uniform(0.1, 0.25))
    return dict(bg=bg, bg2=bg2, ink=ink, accent=accent, accent2=accent2, panel=panel, light_ink=light_ink, dark_ink=dark_ink,
                dark=dark_bg, mood=mood, style=style)


def ink_on(pal, color):
    return pal["light_ink"] if contrast(pal["light_ink"], color) > contrast(pal["dark_ink"], color) else pal["dark_ink"]


# ----------------------------------------------------------------------------- context & theme
class Ctx:
    pass


def make_theme(r, ev, W, H):
    mood = r.choice(ev["mood"])
    pal = make_palette(r, mood)
    mood = pal["mood"]
    tf = r.choice(TITLE_BY_MOOD[mood])
    serif_title = tf in SERIF
    bf = r.choice(SERIF if (serif_title and r.random() < 0.7) or r.random() < 0.15 else SANS)
    if mood == "techy" and r.random() < 0.4:
        bf = r.choice(["dv_mono", "lib_mono"])
    th = dict(mood=mood, pal=pal, title_family=tf, body_family=bf)
    th["title_font"] = fam(tf, 1)
    th["title_alt"] = fam(tf, 2) if tf != "lib_mono" else fam(tf, 1)
    th["body"] = fam(bf, 0)
    th["body_b"] = fam(bf, 1)
    th["body_i"] = fam(bf, 2)
    th["kick_font"] = fam(r.choice(SANS), 1)
    th["upper"] = r.random() < (0.55 if not serif_title else 0.3)
    th["track"] = r.choice([0, 0, 0.04, 0.08, 0.14]) if th["upper"] else 0
    th["effect"] = r.choices([None, "shadow", "stroke", "hl"], [0.55, 0.2, 0.1, 0.15])[0]
    th["align"] = r.choice(["center", "center", "left", "left", "right"]) if W >= H * 0.9 else r.choice(["center", "center", "left", "left"])
    th["kickers"] = r.random() < 0.55
    th["info_display"] = r.random() < 0.5
    th["bg_kind"] = r.choice(["solid", "gradient", "gradient", "stripes", "dots", "circles", "grid", "triangles", "waves", "rays", "paper",
                              "confetti", "diag"])
    th["border"] = r.choice([None, None, "line", "double", "thick"])
    th["day_font"] = th["title_font"] if th["info_display"] else th["body_b"]
    th["divider"] = r.choice(["line", "dots", "diamond", "none", "thick"])
    return th


# ----------------------------------------------------------------------------- backgrounds
def draw_background(ctx):
    r, th, W, H = ctx.r, ctx.th, ctx.W, ctx.H
    pal = th["pal"]
    bg, bg2, ink = np.array(pal["bg"], float), np.array(pal["bg2"], float), pal["ink"]
    kind = th["bg_kind"]
    yy, xx = np.mgrid[0:H, 0:W]
    if kind in ("gradient", "rays", "diag", "waves", "circles") or r.random() < 0.2:
        gk = r.choice(["v", "d", "radial"])
        t = {"v": yy / (H - 1), "d": (xx / W + yy / H) / 2, "radial": np.hypot(xx - W / 2, yy - H / 2) / np.hypot(W / 2, H / 2)}[gk]
        t = np.clip(t * r.uniform(0.7, 1.0), 0, 1)
        arr = bg * (1 - t[..., None]) + bg2 * t[..., None]
    else:
        arr = np.ones((H, W, 3)) * bg
    img = Image.fromarray(arr.astype("uint8"), "RGB").convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    pc = mix(pal["bg"], ink, r.uniform(0.07, 0.15)) + (255,)
    pc2 = mix(pal["bg"], pal["accent"], r.uniform(0.12, 0.3)) + (255,)
    u = ctx.u
    if kind == "stripes":
        step = int(u * r.uniform(0.04, 0.1))
        for k in range(-H, W + H, step * 2):
            d.polygon([(k, 0), (k + step, 0), (k + step - H, H), (k - H, H)], fill=pc)
    elif kind == "dots":
        step = int(u * r.uniform(0.03, 0.06))
        rad = step * r.uniform(0.15, 0.3)
        for y in range(0, H + step, step):
            for x in range(0, W + step, step):
                ox = step / 2 if (y // step) % 2 else 0
                d.ellipse([x + ox - rad, y - rad, x + ox + rad, y + rad], fill=pc)
    elif kind == "circles":
        for _ in range(r.randint(5, 12)):
            rad = u * r.uniform(0.06, 0.28)
            cx, cy = r.uniform(0, W), r.uniform(0, H)
            d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=r.choice([pc, pc2]))
    elif kind == "grid":
        step = int(u * r.uniform(0.05, 0.1))
        for x in range(0, W, step):
            d.line([(x, 0), (x, H)], fill=pc, width=2)
        for y in range(0, H, step):
            d.line([(0, y), (W, y)], fill=pc, width=2)
    elif kind == "triangles":
        step = int(u * r.uniform(0.09, 0.16))
        for y in range(-step, H + step, step):
            for x in range(-step, W + step, step):
                if r.random() < 0.45:
                    d.polygon([(x, y + step), (x + step / 2, y), (x + step, y + step)], fill=r.choice([pc, pc2]))
    elif kind == "waves":
        for k in range(r.randint(3, 6)):
            base = H * (0.55 + k * 0.09)
            amp, per, ph = u * r.uniform(0.02, 0.05), u * r.uniform(0.2, 0.5), r.uniform(0, 6)
            pts = [(x, base + amp * math.sin(x / per * 6.28 + ph)) for x in range(0, W + 10, 10)] + [(W, H), (0, H)]
            d.polygon(pts, fill=mix(pal["bg"], pal["accent"], 0.1 + 0.05 * k) + (255,))
    elif kind == "rays":
        cx, cy = W * r.uniform(0.3, 0.7), H * r.uniform(0.15, 0.6)
        n = r.randint(10, 24)
        for k in range(n):
            if k % 2:
                continue
            a0, a1 = k / n * 6.2832, (k + 1) / n * 6.2832
            R = max(W, H) * 2
            d.polygon([(cx, cy), (cx + R * math.cos(a0), cy + R * math.sin(a0)), (cx + R * math.cos(a1), cy + R * math.sin(a1))], fill=pc)
    elif kind == "diag":
        for _ in range(r.randint(2, 4)):
            y0 = r.uniform(0, H)
            d.polygon([(0, y0), (W, y0 - r.uniform(0.1, 0.4) * H), (W, y0 + u * r.uniform(0.05, 0.15)), (0, y0 + u * r.uniform(0.1, 0.25))],
                      fill=r.choice([pc, pc2]))
    elif kind == "confetti":
        for _ in range(r.randint(40, 110)):
            x, y, s = r.uniform(0, W), r.uniform(0, H), u * r.uniform(0.008, 0.022)
            col = r.choice([pc2, pc, mix(pal["bg"], pal["accent2"], 0.3) + (255,)])
            if r.random() < 0.5:
                d.ellipse([x, y, x + s, y + s], fill=col)
            else:
                d.rectangle([x, y, x + s, y + s * 0.5], fill=col)
    elif kind == "paper":
        noise = np.random.default_rng(r.randint(0, 10 ** 9)).normal(0, 6, (H, W, 1))
        arr2 = np.clip(np.array(img.convert("RGB"), float) + noise, 0, 255).astype("uint8")
        img = Image.fromarray(arr2, "RGB").convert("RGBA")
        vg = np.hypot(xx - W / 2, yy - H / 2) / np.hypot(W / 2, H / 2)
        arr3 = np.array(img.convert("RGB"), float) * (1 - 0.18 * vg[..., None] ** 2)
        img = Image.fromarray(arr3.astype("uint8"), "RGB").convert("RGBA")
    img = Image.alpha_composite(img, ov)
    ctx.img = img
    ctx.d = ImageDraw.Draw(img)
    # optional page border
    b = th["border"]
    m = int(u * 0.025)
    col = pal["accent"] if r.random() < 0.6 else ink
    if b == "line":
        ctx.d.rectangle([m, m, W - m, H - m], outline=col, width=max(2, int(u * 0.004)))
    elif b == "double":
        ctx.d.rectangle([m, m, W - m, H - m], outline=col, width=max(2, int(u * 0.004)))
        ctx.d.rectangle([m * 1.7, m * 1.7, W - m * 1.7, H - m * 1.7], outline=col, width=max(1, int(u * 0.002)))
    elif b == "thick":
        ctx.d.rectangle([0, 0, W - 1, H - 1], outline=col, width=int(u * 0.02))
    ctx.border_m = m * 2.2 if b else 0


# ----------------------------------------------------------------------------- emoji / shapes
_emoji_cache = {}


def emoji_img(ch):
    if ch not in _emoji_cache:
        f = ImageFont.truetype(EMOJI_FONT, 109)
        im = Image.new("RGBA", (200, 160), (0, 0, 0, 0))
        ImageDraw.Draw(im).text((10, 10), ch, font=f, embedded_color=True)
        _emoji_cache[ch] = im.crop(im.getbbox())
    return _emoji_cache[ch]


def draw_emoji(ctx, ch, cx, cy, size, disc=None):
    if disc:
        rr = size * 0.72
        ctx.d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=disc)
    im = emoji_img(ch)
    k = size / max(im.size)
    im2 = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.LANCZOS)
    ctx.img.alpha_composite(im2, (int(cx - im2.width / 2), int(cy - im2.height / 2)))


def divider(ctx, cx, y, w, color):
    kind = ctx.th["divider"]
    d = ctx.d
    t = max(2, int(ctx.u * 0.003))
    if kind == "none":
        return
    if kind == "line":
        d.line([(cx - w / 2, y), (cx + w / 2, y)], fill=color, width=t)
    elif kind == "thick":
        d.rectangle([cx - w / 2, y - t * 1.5, cx + w / 2, y + t * 1.5], fill=color)
    elif kind == "dots":
        for k in range(5):
            rr = t * (1.6 if k == 2 else 1.0)
            x = cx + (k - 2) * ctx.u * 0.03
            d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=color)
    elif kind == "diamond":
        d.line([(cx - w / 2, y), (cx - t * 4, y)], fill=color, width=max(1, t // 2 + 1))
        d.line([(cx + t * 4, y), (cx + w / 2, y)], fill=color, width=max(1, t // 2 + 1))
        s = t * 2.6
        d.polygon([(cx, y - s), (cx + s, y), (cx, y + s), (cx - s, y)], fill=color)


# ----------------------------------------------------------------------------- text flow engine
def T(field, text, font, size, color, **kw):
    it = dict(field=field, text=text, font=font, size=size, color=color)
    it.update(kw)
    return it


def _tw(font, s, track_px):
    return font.getlength(s) + track_px * max(0, len(s) - 1)


def _wrap(text, font, maxw, track_px):
    lines = []
    for para in text.split("\n"):
        words = para.split()
        cur = ""
        for w in words:
            trial = (cur + " " + w).strip()
            if cur and _tw(font, trial, track_px) > maxw:
                lines.append(cur)
                cur = w
            else:
                cur = trial
        lines.append(cur)
    return lines


def _prep(ctx, it, s, width):
    u = ctx.u
    if it.get("row"):
        size = it["size"] * u * s
        segs = it["row"]
        def total(sz):
            tot = 0
            for sg in segs:
                f = font_at(sg.get("font", it["font"]), sz)
                txt = sg["text"].upper() if it.get("upper") else sg["text"]
                tot += _tw(f, txt, it.get("track", 0) * sz)
            return tot
        wtot = total(size)
        if wtot > width:
            size *= width / wtot * 0.995
        lh = size * it.get("ls", 1.15)
        return dict(it=it, size=size, lh=lh, h=lh, over=False, lines=None)
    size = max(it.get("min", 0.02) * u, it["size"] * u * s)
    if it.get("fixed"):
        size = it["size"] * u
    f = font_at(it["font"], size)
    txt = it["text"].upper() if it.get("upper") else it["text"]
    track = it.get("track", 0) * size
    lines = _wrap(txt, f, width - 2 * it.get("hpad", 0) * u, track)
    over = any(_tw(f, ln, track) > width - 2 * it.get("hpad", 0) * u + 1 for ln in lines)
    lh = size * it.get("ls", 1.18)
    return dict(it=it, size=size, f=f, lines=lines, lh=lh, h=lh * len(lines), over=over, track=track)


def _fit(ctx, items, w, h):
    s = 1.0
    while True:
        preps = [_prep(ctx, it, s, w) for it in items]
        tot = sum(p["h"] + p["it"].get("pad", 0.012) * ctx.u * (0.5 + 0.5 * s) for p in preps[:-1]) + (preps[-1]["h"] if preps else 0)
        if (tot <= h and not any(p["over"] for p in preps)) or s < 0.2:
            return s, preps, tot
        s *= 0.96


def _emit_line(ctx, field, line, f, x, y, track, color, fill_extra, it):
    """Draw one line and register words+line boxes. Returns the line width."""
    d = ctx.d
    t, b = f.getbbox("Hg")[1], f.getbbox("Hg")[3]
    lw = _tw(f, line, track)
    pad = f.size * 0.18
    if it.get("hl"):
        d.rectangle([x - pad, y + t - pad * 0.4, x + lw + pad, y + b + pad * 0.4], fill=it["hl"])
    sh = it.get("shadow")
    kw = {}
    if it.get("stroke"):
        kw = dict(stroke_width=max(1, int(f.size * 0.06)), stroke_fill=it["stroke"])
    if track:
        cx = x
        for ch in line:
            if sh:
                d.text((cx + f.size * 0.05, y + f.size * 0.05), ch, font=f, fill=sh, anchor="la")
            d.text((cx, y), ch, font=f, fill=color, anchor="la", **kw)
            cx += f.getlength(ch) + track
    else:
        if sh:
            d.text((x + f.size * 0.05, y + f.size * 0.05), line, font=f, fill=sh, anchor="la")
        d.text((x, y), line, font=f, fill=color, anchor="la", **kw)
    # word boxes
    idx = 0
    xs, ys = [], []
    for wd in line.split(" "):
        if wd:
            if track:
                x0 = x + _tw(f, line[:idx], track) + (track if idx else 0)
            else:
                x0 = x + f.getlength(line[:idx])
            x1 = x0 + _tw(f, wd, track)
            ctx.words.append(dict(text=wd, bbox=[x0, y + t, x1, y + b], label=field))
            xs += [x0, x1]
        idx += len(wd) + 1
    if xs:
        ctx.lines.append(dict(text=line, bbox=[min(xs), y + t, max(xs), y + b], label=field))
    return lw


def _draw_prepped(ctx, p, x, y, w, align):
    it = p["it"]
    if it.get("row"):
        size = p["size"]
        segs = it["row"]
        items = []
        total = 0
        for sg in segs:
            f = font_at(sg.get("font", it["font"]), size)
            txt = sg["text"].upper() if it.get("upper") else sg["text"]
            tr = it.get("track", 0) * size
            items.append((sg, f, txt, tr))
            total += _tw(f, txt, tr)
        cx = x + {"left": 0, "center": (w - total) / 2, "right": w - total}[align]
        for sg, f, txt, tr in items:
            sub = dict(it)
            sub.update(sg)
            _emit_line(ctx, sg["field"], txt, f, cx, y, tr, sg.get("color", it["color"]), None, sub)
            cx += _tw(f, txt, tr)
        return
    for ln in p["lines"]:
        lw = _tw(p["f"], ln, p["track"])
        lx = x + {"left": 0, "center": (w - lw) / 2, "right": w - lw}[align]
        _emit_line(ctx, it["field"], ln, p["f"], lx, y, p["track"], it["color"], None, it)
        y += p["lh"]


def flow(ctx, items, box, valign="top", align=None, draw=True):
    """Lay out items top-to-bottom inside box=(x,y,w,h), shrinking to fit. Returns (y_end, used_h, scale)."""
    x, y, w, h = box
    align = align or ctx.th["align"]
    alts = None
    for it in items:
        if it.get("alts"):
            alts = it
    if alts:
        chosen = None
        for alt in alts["alts"]:
            trial = [dict(i, text=alt) if i is alts else i for i in items]
            s, preps, tot = _fit(ctx, trial, w, h)
            if s >= 0.66 or alt == alts["alts"][-1]:
                chosen = (s, preps, tot)
                break
    else:
        chosen = _fit(ctx, items, w, h)
    s, preps, tot = chosen
    if not draw:
        return y + tot, tot, s
    if valign == "center":
        y += max(0, (h - tot) / 2)
    elif valign == "bottom":
        y += max(0, h - tot)
    for k, p in enumerate(preps):
        _draw_prepped(ctx, p, x, y, w, (p["it"].get("align") or align))
        y += p["h"] + (p["it"].get("pad", 0.012) * ctx.u * (0.5 + 0.5 * s) if k < len(preps) - 1 else 0)
    return y, tot, s


# ----------------------------------------------------------------------------- item builders
def title_item(ctx, color, size=0.085, **kw):
    th = ctx.th
    it = T("title", ctx.ev["title"], th["title_font"], size, color, upper=th["upper"], track=th["track"], ls=1.08, pad=0.02, min=0.03)
    pal = th["pal"]
    if th["effect"] == "shadow":
        it["shadow"] = mix(color, (0, 0, 0), 0.7) if lum(color) > 0.4 else mix(color, (255, 255, 255), 0.7)
    elif th["effect"] == "stroke" and lum(color) > 0.5:
        it["stroke"] = mix(pal["dark_ink"], (0, 0, 0), 0.5)
    elif th["effect"] == "hl":
        it["hl"] = pal["accent"]
        it["color"] = ink_on(pal, pal["accent"])
    it.update(kw)
    return it


def desc_item(ctx, color, size=0.032, **kw):
    sents = ctx.ev["description_sentences"]
    alts = []
    for k in range(len(sents), 0, -1):
        a = " ".join(sents[:k])
        if a not in alts:
            alts.append(a)
    th = ctx.th
    font = th["body_i"] if ctx.r.random() < 0.15 else th["body"]
    it = T("description", alts[0], font, size, color, ls=1.3, pad=0.02, alts=alts, min=0.023)
    it.update(kw)
    return it


def day_text(ctx, stacked_ok=False):
    ev = ctx.ev
    if stacked_ok and ev["day_stacked"]:
        return "\n".join(ev["day_stacked"])
    return ev["day"]


def info_items(ctx, color, kcolor, which=("day", "time", "location"), size=0.05, row=False, kick=None, align=None,
               stacked_day=False):
    th, ev, pal = ctx.th, ctx.ev, ctx.th["pal"]
    kick = th["kickers"] if kick is None else kick
    out = []
    vals = {"day": day_text(ctx, stacked_day), "time": ev["time"], "location": ev["location"]}
    fonts = {"day": th["day_font"], "time": th["day_font"], "location": th["body_b"]}
    sizes = {"day": size, "time": size, "location": size * 0.72}
    if row and "day" in which and "time" in which:
        sep = ctx.r.choice(["  ·  ", "  |  ", "  —  ", "   •   ", "   /   "])
        out.append(T("day", "", th["day_font"], size, color, row=[
            dict(field="day", text=vals["day"], color=color), dict(field="other", text=sep, color=kcolor, font=th["body"]),
            dict(field="time", text=vals["time"], color=color)], pad=0.014, upper=th["upper"] and th["track"] == 0, ls=1.1, align=align))
        which = [k for k in which if k not in ("day", "time")]
    for k in which:
        if kick:
            lbl = ctx.r.choice(C.KICKERS[k])
            out.append(T("other", lbl, th["kick_font"], 0.02, kcolor, upper=True, track=0.14, pad=0.003, min=0.014, align=align))
        out.append(T(k, vals[k], fonts[k], sizes[k], color, pad=0.018 if kick else 0.012, ls=1.12 if k != "location" else 1.22,
                     upper=(th["upper"] and k != "location" and th["track"] == 0), align=align, min=0.022))
    return out


def footer_items(ctx, color, align=None):
    ev = ctx.ev
    th = ctx.th
    out = []
    for ex in ev["extras"]:
        out.append(T("other", ex, th["body"], 0.022, color, pad=0.006, min=0.015, align=align))
    out.append(T("contact", ev["contact"], th["body_b"], 0.024, color, pad=0.006, min=0.016, align=align))
    return out


# ----------------------------------------------------------------------------- layouts
def hero(ctx, cx, cy, size, disc=True):
    pal = ctx.th["pal"]
    ch = ctx.r.choice(ctx.ev["emoji"])
    draw_emoji(ctx, ch, cx, cy, size, disc=(mix(pal["bg"], pal["accent"], 0.35) if disc and ctx.r.random() < 0.7 else None))


def layout_stack(ctx):
    W, H, u, th, pal, r = ctx.W, ctx.H, ctx.u, ctx.th, ctx.th["pal"], ctx.r
    m = max(u * 0.07, ctx.border_m + u * 0.03)
    ink, acc = pal["ink"], pal["accent"]
    top = m
    if r.random() < 0.7:
        es = u * (0.13 if H >= W else 0.1)
        hero(ctx, W / 2 if th["align"] == "center" else (m + es * 0.7 if th["align"] == "left" else W - m - es * 0.7), m + es * 0.7, es)
        top = m + es * 1.6
    items = [title_item(ctx, ink, 0.09), desc_item(ctx, ink, 0.032)]
    split_y = None
    rowmode = r.random() < 0.4
    items += info_items(ctx, ink, acc, size=0.05, row=rowmode)
    items += footer_items(ctx, mix(ink, pal["bg"], 0.25))
    # title/description group then info group with a divider between
    bw = W - 2 * m
    flow(ctx, items, (m, top, bw, H - top - m), valign="center")


def layout_banner(ctx):
    W, H, u, th, pal, r = ctx.W, ctx.H, ctx.u, ctx.th, ctx.th["pal"], ctx.r
    portrait = H >= W * 0.95
    band_c = pal["panel"] if pal["panel"] != pal["bg"] else pal["accent"]
    pink = ink_on(pal, band_c)
    bh = H * (0.3 if portrait else 0.36)
    ctx.d.rectangle([0, 0, W, bh], fill=band_c)
    m = u * 0.06
    es = u * 0.1
    tw = W - 2 * m
    left_e = r.random() < 0.5
    if portrait is False or r.random() < 0.4:
        hero(ctx, m + es / 2 if left_e else W - m - es / 2, bh / 2, es * 0.9, disc=False)
        bx = m + (es * 1.2 if left_e else 0)
        tw -= es * 1.2
    else:
        bx = m
    it = title_item(ctx, pink, 0.085)
    if th["effect"] == "hl":
        it["effect"] = None
        it.pop("hl", None)
        it["color"] = pink
    flow(ctx, [it], (bx, bh * 0.08, tw, bh * 0.84), valign="center", align="left" if th["align"] != "center" else "center")
    ink = pal["ink"]
    pad = u * 0.04
    if portrait:
        dy = bh + pad
        yb = flow(ctx, [desc_item(ctx, ink, 0.032)], (m, dy, W - 2 * m, H * 0.17), valign="top")[0]
        cy0 = yb + pad * 0.6
        ch = (H - cy0 - H * 0.1) / 3 - pad * 0.5
        panel2 = mix(pal["bg"], ink, 0.12 if pal["dark"] else 0.07)
        for i, k in enumerate(("day", "time", "location")):
            y0 = cy0 + i * (ch + pad * 0.5)
            ctx.d.rounded_rectangle([m, y0, W - m, y0 + ch], radius=u * 0.02, fill=panel2, outline=pal["accent"], width=max(2, int(u * 0.004)))
            lbl = T("other", r.choice(C.KICKERS[k]), th["kick_font"], 0.02, pal["accent"], upper=True, track=0.14, pad=0.003, min=0.014)
            val = info_items(ctx, ink, pal["accent"], which=(k,), kick=False, size=0.052)[0]
            flow(ctx, [lbl, val], (m + pad * 0.6, y0 + pad * 0.2, W - 2 * m - pad * 1.2, ch - pad * 0.4), valign="center", align="left")
        flow(ctx, footer_items(ctx, mix(ink, pal["bg"], 0.2)), (m, H - H * 0.095, W - 2 * m, H * 0.075), valign="center", align="center")
    else:
        y0 = bh + pad
        flow(ctx, [desc_item(ctx, ink, 0.03)], (m, y0, W - 2 * m, H * 0.2), valign="top")
        cy = y0 + H * 0.22
        ch = H - cy - H * 0.12
        cw = (W - 2 * m - 2 * pad) / 3
        panel2 = mix(pal["bg"], ink, 0.12 if pal["dark"] else 0.07)
        for i, k in enumerate(("day", "time", "location")):
            x0 = m + i * (cw + pad)
            ctx.d.rounded_rectangle([x0, cy, x0 + cw, cy + ch], radius=u * 0.02, fill=panel2, outline=pal["accent"], width=max(2, int(u * 0.004)))
            lbl = T("other", r.choice(C.KICKERS[k]), th["kick_font"], 0.018, pal["accent"], upper=True, track=0.14, pad=0.003, min=0.013)
            val = info_items(ctx, ink, pal["accent"], which=(k,), kick=False, size=0.045)[0]
            flow(ctx, [lbl, val], (x0 + pad * 0.5, cy + pad * 0.3, cw - pad, ch - pad * 0.6), valign="center", align="center")
        flow(ctx, footer_items(ctx, mix(ink, pal["bg"], 0.2)), (m, H - H * 0.1, W - 2 * m, H * 0.08), valign="center", align="center")


def layout_split(ctx):
    W, H, u, th, pal, r = ctx.W, ctx.H, ctx.u, ctx.th, ctx.th["pal"], ctx.r
    pc = pal["panel"] if pal["panel"] != pal["bg"] else pal["accent"]
    pink, ink = ink_on(pal, pc), pal["ink"]
    m = u * 0.055
    side_first = r.random() < 0.5
    if W >= H * 0.95:
        pw = W * r.uniform(0.38, 0.46)
        px0 = 0 if side_first else W - pw
        ctx.d.rectangle([px0, 0, px0 + pw, H], fill=pc)
        ox0 = pw if side_first else 0
        ow = W - pw
        es = min(pw * 0.35, u * 0.12)
        hero(ctx, px0 + pw / 2, H * 0.17, es, disc=False)
        it = title_item(ctx, pink, 0.075)
        it.pop("hl", None)
        flow(ctx, [it], (px0 + m, H * 0.28, pw - 2 * m, H * 0.62), valign="center", align="left" if th["align"] != "center" else "center")
        items = [desc_item(ctx, ink, 0.03)] + info_items(ctx, ink, pal["accent"], size=0.044, row=False, kick=True) + footer_items(ctx, mix(ink, pal["bg"], 0.25))
        flow(ctx, items, (ox0 + m, m, ow - 2 * m, H - 2 * m), valign="center", align="left")
    else:
        ph = H * r.uniform(0.36, 0.44)
        py0 = 0 if side_first else H - ph
        ctx.d.rectangle([0, py0, W, py0 + ph], fill=pc)
        oy0 = ph if side_first else 0
        oh = H - ph
        es = u * 0.1
        hero(ctx, W - m - es * 0.6, py0 + m + es * 0.6, es, disc=False)
        it = title_item(ctx, pink, 0.09)
        it.pop("hl", None)
        flow(ctx, [it], (m, py0 + m, W - 2 * m - es * 0.5, ph - 2 * m), valign="center", align="left")
        items = [desc_item(ctx, ink, 0.032)] + info_items(ctx, ink, pal["accent"], size=0.05, row=r.random() < 0.4, kick=True) + footer_items(ctx, mix(ink, pal["bg"], 0.25))
        flow(ctx, items, (m, oy0 + m, W - 2 * m, oh - 2 * m), valign="center", align="left")


def layout_datebadge(ctx):
    W, H, u, th, pal, r = ctx.W, ctx.H, ctx.u, ctx.th, ctx.th["pal"], ctx.r
    ink, acc = pal["ink"], pal["accent"]
    m = max(u * 0.07, ctx.border_m + u * 0.03)
    bs = u * (0.26 if H >= W else 0.3)
    left = r.random() < 0.5
    bx = m if left else W - m - bs
    by = m
    shape = r.choice(["circle", "square", "rounded"])
    box = [bx, by, bx + bs, by + bs]
    if shape == "circle":
        ctx.d.ellipse(box, fill=acc)
    elif shape == "square":
        ctx.d.rectangle(box, fill=acc)
    else:
        ctx.d.rounded_rectangle(box, radius=bs * 0.18, fill=acc)
    bink = ink_on(pal, acc)
    stacked = ctx.ev["day_stacked"]
    txt = day_text(ctx, True)
    bf = th["title_font"]
    inner = bs * (0.72 if shape == "circle" else 0.84)
    di = T("day", txt, bf, 0.07 if stacked else 0.04, bink, ls=1.0, pad=0, upper=True, min=0.02, align="center")
    flow(ctx, [di], (bx + (bs - inner) / 2, by + (bs - inner) / 2, inner, inner), valign="center", align="center")
    tx = m if not left else bx + bs + u * 0.04
    tw = W - 2 * m - bs - u * 0.04
    it = title_item(ctx, ink, 0.08)
    flow(ctx, [it], (tx, by, tw, bs), valign="center", align="left" if th["align"] != "right" else "right")
    ytop = by + bs + u * 0.05
    divider(ctx, W / 2, ytop - u * 0.025, (W - 2 * m) * 0.5, acc)
    items = [desc_item(ctx, ink, 0.034)] + info_items(ctx, ink, acc, which=("time", "location"), size=0.055, kick=True) + footer_items(ctx, mix(ink, pal["bg"], 0.25))
    flow(ctx, items, (m, ytop, W - 2 * m, H - ytop - m), valign="center", align="left" if th["align"] != "center" else "center")
    if r.random() < 0.6:
        hero(ctx, bx + bs / 2 if False else (W - m - u * 0.05 if left else m + u * 0.05), by + bs + u * 0.01, u * 0.05, disc=False) if False else None


def layout_frame(ctx):
    W, H, u, th, pal, r = ctx.W, ctx.H, ctx.u, ctx.th, ctx.th["pal"], ctx.r
    ink, acc = pal["ink"], pal["accent"]
    m = u * 0.045
    t = max(2, int(u * 0.004))
    ctx.d.rectangle([m, m, W - m, H - m], outline=acc, width=t)
    ctx.d.rectangle([m * 1.7, m * 1.7, W - m * 1.7, H - m * 1.7], outline=acc, width=max(1, t // 2))
    for cx_, cy_ in ((m, m), (W - m, m), (m, H - m), (W - m, H - m)):
        s = u * 0.012
        ctx.d.polygon([(cx_, cy_ - s), (cx_ + s, cy_), (cx_, cy_ + s), (cx_ - s, cy_)], fill=acc)
    pad = m * 3
    es = u * 0.08
    y = pad
    if r.random() < 0.6:
        hero(ctx, W / 2, pad + es * 0.5, es, disc=False)
        y += es * 1.4
    pre = T("other", r.choice(["You are cordially invited", "Join us for", "Presenting", "Save the date", "An evening of", "Please join us", "Announcing"]),
            th["body_i"], 0.026, acc, pad=0.014, min=0.015)
    ttl = title_item(ctx, ink, 0.085)
    ttl["upper"] = th["upper"]
    items = [pre, ttl, desc_item(ctx, ink, 0.03, font=th["body_i"])]
    items += info_items(ctx, ink, acc, size=0.045, row=r.random() < 0.5, kick=True, align="center")
    items += footer_items(ctx, mix(ink, pal["bg"], 0.2), align="center")
    flow(ctx, items, (pad, y, W - 2 * pad, H - y - pad), valign="center", align="center")


def layout_poster(ctx):
    W, H, u, th, pal, r = ctx.W, ctx.H, ctx.u, ctx.th, ctx.th["pal"], ctx.r
    pc = pal["panel"] if pal["panel"] != pal["bg"] else pal["accent"]
    pink, ink = ink_on(pal, pc), pal["ink"]
    m = u * 0.06
    title_top = r.random() < 0.5
    bh = H * r.uniform(0.38, 0.46)
    by0 = 0 if title_top else H - bh
    ctx.d.rectangle([0, by0, W, by0 + bh], fill=pc)
    it = title_item(ctx, pink, 0.11)
    it.pop("hl", None)
    flow(ctx, [it], (m, by0 + m, W - 2 * m, bh - 2 * m), valign="center", align="left" if th["align"] == "left" else "center")
    oy0 = bh if title_top else 0
    oh = H - bh
    es = u * 0.12
    items = [desc_item(ctx, ink, 0.031)] + info_items(ctx, ink, pal["accent"], size=0.062, row=r.random() < 0.5, kick=th["kickers"]) + footer_items(ctx, mix(ink, pal["bg"], 0.25))
    yy = oy0 + m
    if r.random() < 0.7 and oh > es * 3:
        hero(ctx, W - m - es * 0.6, yy + es * 0.6, es, disc=False)
    flow(ctx, items, (m, oy0 + m, W - 2 * m - (es * 0.7 if False else 0), oh - 2 * m), valign="center", align="left" if th["align"] != "center" else "center")


def layout_ticket(ctx):
    W, H, u, th, pal, r = ctx.W, ctx.H, ctx.u, ctx.th, ctx.th["pal"], ctx.r
    tc = pal["panel"] if pal["panel"] != pal["bg"] else mix(pal["bg"], pal["ink"], 0.12)
    tink = ink_on(pal, tc)
    sc = pal["accent"]
    sink = ink_on(pal, sc)
    mo = u * 0.05
    x0, y0, x1, y1 = mo, mo, W - mo, H - mo
    ctx.d.rounded_rectangle([x0, y0, x1, y1], radius=u * 0.03, fill=tc)
    landscape = W > H
    notch = u * 0.03
    if landscape:
        sx = x1 - (x1 - x0) * 0.32
        ctx.d.rectangle([sx, y0, x1, y1], fill=sc)
        ctx.d.rounded_rectangle([sx - 20, y0, x1, y1], radius=u * 0.03, fill=sc)
        ctx.d.rectangle([sx - 20, y0, sx + 10, y1], fill=tc)
        ctx.d.rectangle([sx + 10, y0, sx + 12, y1], fill=sc)
        for yy in range(int(y0 + notch), int(y1 - notch), int(u * 0.03)):
            ctx.d.line([(sx, yy), (sx, yy + u * 0.015)], fill=mix(tc, tink, 0.5), width=2)
        ctx.d.ellipse([sx - notch, y0 - notch, sx + notch, y0 + notch], fill=pal["bg"])
        ctx.d.ellipse([sx - notch, y1 - notch, sx + notch, y1 + notch], fill=pal["bg"])
        pm = u * 0.05
        main = [title_item(ctx, tink, 0.075), desc_item(ctx, tink, 0.028)]
        main[0].pop("hl", None)
        main += info_items(ctx, tink, sc if contrast(sc, tc) > 2.5 else tink, which=("location",), size=0.05, kick=th["kickers"])
        flow(ctx, main, (x0 + pm, y0 + pm, sx - x0 - 2 * pm, y1 - y0 - 2 * pm), valign="center", align="left")
        side = info_items(ctx, sink, sink, which=("day", "time"), size=0.05, kick=False, align="center") + footer_items(ctx, sink, align="center")
        flow(ctx, side, (sx + pm * 0.7, y0 + pm, x1 - sx - pm * 1.4, y1 - y0 - 2 * pm), valign="center", align="center")
    else:
        sy = y1 - (y1 - y0) * 0.3
        ctx.d.rounded_rectangle([x0, sy - 20, x1, y1], radius=u * 0.03, fill=sc)
        ctx.d.rectangle([x0, sy - 20, x1, sy + 6], fill=tc)
        for xx in range(int(x0 + notch), int(x1 - notch), int(u * 0.03)):
            ctx.d.line([(xx, sy), (xx + u * 0.015, sy)], fill=mix(tc, tink, 0.5), width=2)
        ctx.d.ellipse([x0 - notch, sy - notch, x0 + notch, sy + notch], fill=pal["bg"])
        ctx.d.ellipse([x1 - notch, sy - notch, x1 + notch, sy + notch], fill=pal["bg"])
        pm = u * 0.055
        es = u * 0.09
        hero(ctx, x1 - pm - es * 0.5, y0 + pm + es * 0.5, es, disc=False)
        main = [title_item(ctx, tink, 0.085), desc_item(ctx, tink, 0.03)]
        main[0].pop("hl", None)
        main += info_items(ctx, tink, sc if contrast(sc, tc) > 2.5 else tink, which=("location",), size=0.05, kick=th["kickers"])
        flow(ctx, main, (x0 + pm, y0 + pm + es * 1.1, x1 - x0 - 2 * pm, sy - y0 - 2 * pm - es * 1.1), valign="center", align="left")
        side = info_items(ctx, sink, sink, which=("day", "time"), size=0.05, kick=False, row=True, align="center") + footer_items(ctx, sink, align="center")
        flow(ctx, side, (x0 + pm, sy + pm * 0.4, x1 - x0 - 2 * pm, y1 - sy - pm * 0.9), valign="center", align="center")


def layout_columns(ctx):
    W, H, u, th, pal, r = ctx.W, ctx.H, ctx.u, ctx.th, ctx.th["pal"], ctx.r
    ink, acc = pal["ink"], pal["accent"]
    m = max(u * 0.06, ctx.border_m + u * 0.02)
    t = max(2, int(u * 0.005))
    mh = H * (0.3 if H >= W else 0.34)
    ctx.d.rectangle([m, m, W - m, m + t * 2], fill=ink)
    it = title_item(ctx, ink, 0.1)
    it["upper"] = True if r.random() < 0.6 else it.get("upper")
    flow(ctx, [it], (m, m + t * 4, W - 2 * m, mh - t * 8), valign="center", align="center")
    ctx.d.rectangle([m, m + mh, W - m, m + mh + t], fill=ink)
    gap = u * 0.05
    cw = (W - 2 * m - gap) / 2
    cy = m + mh + gap * 0.7
    ch = H - cy - m - H * 0.09
    if H >= W:
        lw = cw * 0.95
        flow(ctx, [desc_item(ctx, ink, 0.032)], (m, cy, lw, ch), valign="top", align="left")
    else:
        flow(ctx, [desc_item(ctx, ink, 0.03)], (m, cy, cw, ch), valign="top", align="left")
    ctx.d.line([(m + cw + gap / 2, cy), (m + cw + gap / 2, cy + ch)], fill=acc, width=t)
    flow(ctx, info_items(ctx, ink, acc, size=0.05, kick=True), (m + cw + gap, cy, cw, ch), valign="top", align="left")
    ctx.d.rectangle([m, H - m - H * 0.085, W - m, H - m - H * 0.085 + t], fill=acc)
    flow(ctx, footer_items(ctx, mix(ink, pal["bg"], 0.2)), (m, H - m - H * 0.075, W - 2 * m, H * 0.075), valign="center", align="center")


LAYOUTS = {"stack": layout_stack, "banner": layout_banner, "split": layout_split, "datebadge": layout_datebadge,
           "frame": layout_frame, "poster": layout_poster, "ticket": layout_ticket, "columns": layout_columns}
W_PORTRAIT = {"stack": 3, "banner": 2, "split": 2, "datebadge": 2, "frame": 1.5, "poster": 2, "ticket": 1.5, "columns": 1.5}
W_LAND = {"stack": 1.5, "banner": 2, "split": 3, "datebadge": 1.5, "frame": 1, "poster": 0.4, "ticket": 2, "columns": 2}
SIZES = [((800, 1100), 4), ((900, 1200), 3), ((1000, 1000), 2), ((1080, 1350), 2), ((1000, 1500), 1.5), ((1200, 800), 1.5), ((1280, 720), 1)]


# ----------------------------------------------------------------------------- post-processing / camera effects
def homography(src, dst):
    A, b = [], []
    for (x, y), (X, Y) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -X * x, -X * y])
        A.append([0, 0, 0, x, y, 1, -Y * x, -Y * y])
        b += [X, Y]
    h = np.linalg.solve(np.array(A, float), np.array(b, float))
    return np.append(h, 1).reshape(3, 3)


def apply_h(Hm, pts):
    out = []
    for x, y in pts:
        v = Hm @ np.array([x, y, 1.0])
        out.append((v[0] / v[2], v[1] / v[2]))
    return out


def box_corners(b):
    return [(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])]


def make_backdrop(r, size):
    W, H = size
    kind = r.choice(["wall", "wood", "cork", "brick", "concrete", "color"])
    rng = np.random.default_rng(r.randint(0, 10 ** 9))
    base = {"wall": hsv(r.random(), r.uniform(0, 0.15), r.uniform(0.6, 0.92)), "wood": hsv(0.07, 0.5, r.uniform(0.35, 0.6)),
            "cork": hsv(0.09, 0.45, 0.65), "brick": hsv(0.03, 0.55, 0.5), "concrete": hsv(0.6, 0.05, r.uniform(0.4, 0.7)),
            "color": hsv(r.random(), r.uniform(0.2, 0.6), r.uniform(0.3, 0.8))}[kind]
    arr = np.ones((H, W, 3)) * np.array(base, float)
    if kind == "wood":
        stripes = np.sin(np.arange(H)[:, None] / 6.0 + rng.normal(0, 0.3, (H, 1)).cumsum(0) * 0.2) * 10
        arr += stripes[..., None]
    if kind == "brick":
        for y in range(0, H, 40):
            arr[y:y + 3, :, :] *= 0.6
            off = 0 if (y // 40) % 2 else 40
            for x in range(off, W, 80):
                arr[y:y + 40, x:x + 3, :] *= 0.6
    arr += rng.normal(0, 7, (H, W, 1))
    img = Image.fromarray(np.clip(arr, 0, 255).astype("uint8"), "RGB").convert("RGBA")
    return img.filter(ImageFilter.GaussianBlur(0.8)), kind


CAPTURE = "photo"  # "photo" (mixed clean/scan/scene) or "digital" (no warping)


def finish(ctx, r):
    """Optionally warp the flyer into a photo-like scene. Returns (RGB image, H matrix or None, mode)."""
    flyer = ctx.img.convert("RGB")
    w, h = flyer.size
    mode = "clean" if CAPTURE == "digital" else r.choices(["clean", "scan", "scene"], [0.4, 0.25, 0.35])[0]
    if mode == "clean":
        return flyer, None, mode, None
    if mode == "scan":
        out = (int(w * 1.08), int(h * 1.06))
        back = Image.new("RGBA", out, mix((240, 238, 232), (200, 200, 200), r.uniform(0, 0.4)) + (255,))
        scale, rot, jit, bk = 1 / 1.08, r.uniform(-2.0, 2.0), 0.0, "paper"
    else:
        s = r.uniform(1.15, 1.4)
        out = (int(w * s), int(h * s * r.uniform(0.95, 1.05)))
        back, bk = make_backdrop(r, out)
        scale, rot, jit = r.uniform(0.62, 0.8), r.uniform(-7, 7), 0.045
    fs = scale * min(out[0] / w, out[1] / h)
    cx, cy = out[0] / 2 + r.uniform(-0.02, 0.02) * out[0], out[1] / 2 + r.uniform(-0.02, 0.02) * out[1]
    hw, hh = w * fs / 2, h * fs / 2
    ang = math.radians(rot)
    dst = []
    for (px, py), (jx, jy) in zip([(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)], [(r.uniform(-1, 1), r.uniform(-1, 1)) for _ in range(4)]):
        x = px * math.cos(ang) - py * math.sin(ang) + jx * jit * w * fs
        y = px * math.sin(ang) + py * math.cos(ang) + jy * jit * h * fs
        dst.append((cx + x, cy + y))
    src = [(0, 0), (w, 0), (w, h), (0, h)]
    Hm = homography(src, dst)
    inv = np.linalg.inv(Hm)
    coeffs = tuple((inv / inv[2, 2]).flatten()[:8])
    warped = flyer.convert("RGBA").transform(out, Image.PERSPECTIVE, coeffs, Image.BICUBIC)
    alpha = warped.split()[3].point(lambda v: 255 if v > 128 else 0)
    warped.putalpha(alpha)
    if mode == "scene":
        sh = Image.new("RGBA", out, (0, 0, 0, 0))
        sh.putalpha(alpha.point(lambda v: int(v * 0.45)))
        sh = Image.merge("RGBA", (Image.new("L", out, 0),) * 3 + (sh.split()[3],)).filter(ImageFilter.GaussianBlur(10))
        shifted = Image.new("RGBA", out, (0, 0, 0, 0))
        shifted.alpha_composite(sh, (int(8 * r.uniform(0.5, 1.5)), int(10 * r.uniform(0.5, 1.5))))
        back = Image.alpha_composite(back, shifted)
        # soft lighting gradient
        yy, xx = np.mgrid[0:out[1], 0:out[0]]
        light = 1.0 + 0.18 * (1 - np.hypot(xx - out[0] * r.uniform(0.3, 0.7), yy - out[1] * r.uniform(0.2, 0.6)) / np.hypot(*out)) - 0.1
        arrw = np.array(warped.convert("RGB"), float) * light[..., None]
        warped = Image.fromarray(np.clip(arrw, 0, 255).astype("uint8"), "RGB").convert("RGBA")
        warped.putalpha(alpha)
    back = Image.alpha_composite(back, warped)
    return back.convert("RGB"), Hm, mode, bk


def degrade(img, r):
    ops = []
    if CAPTURE == "digital":  # email-style: only client-side resizing (JPEG recompression happens on save)
        if r.random() < 0.3:
            sc = r.uniform(0.5, 0.85)
            w, h = img.size
            img = img.resize((int(w * sc), int(h * sc)), Image.LANCZOS)
            return img, [f"downscale{sc:.2f}"], sc
        return img, ops, 1.0
    if r.random() < 0.25:
        rad = r.uniform(0.4, 1.3)
        img = img.filter(ImageFilter.GaussianBlur(rad))
        ops.append(f"blur{rad:.1f}")
    arr = None
    if r.random() < 0.4:
        sig = r.uniform(2, 8)
        arr = np.array(img, float) + np.random.default_rng(r.randint(0, 10 ** 9)).normal(0, sig, (img.height, img.width, 1))
        ops.append(f"noise{sig:.0f}")
    if r.random() < 0.3:
        arr = (np.array(img, float) if arr is None else arr)
        arr = (arr - 128) * r.uniform(0.85, 1.15) + 128 + r.uniform(-18, 18)
        ops.append("tone")
    if arr is not None:
        img = Image.fromarray(np.clip(arr, 0, 255).astype("uint8"), "RGB")
    scale = 1.0
    if r.random() < 0.15:
        sc = r.uniform(0.45, 0.7)
        w, h = img.size
        img = img.resize((int(w * sc), int(h * sc)), Image.BILINEAR)
        ops.append(f"downscale{sc:.2f}")
        scale = sc
    return img, ops, scale


def render_flyer(seed, allow_cats=None):
    import random
    r = random.Random(seed)
    ev = C.make_event(r, allow_cats)
    (W, H) = r.choices([s for s, _ in SIZES], [w for _, w in SIZES])[0]
    th = make_theme(r, ev, W, H)
    ctx = Ctx()
    ctx.r, ctx.ev, ctx.th, ctx.W, ctx.H = r, ev, th, W, H
    ctx.u = math.sqrt(W * H)
    ctx.words, ctx.lines = [], []
    draw_background(ctx)
    table = W_LAND if W > H * 1.1 else W_PORTRAIT
    name = r.choices(list(table), list(table.values()))[0]
    LAYOUTS[name](ctx)
    img, Hm, mode, bk = finish(ctx, r)
    for lst in (ctx.words, ctx.lines):
        for e in lst:
            pts = apply_h(Hm, box_corners(e["bbox"])) if Hm is not None else box_corners(e["bbox"])
            e["quad"] = [list(p) for p in pts]
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            e["bbox"] = [min(xs), min(ys), max(xs), max(ys)]
    img, ops, sc = degrade(img, r)
    if sc != 1.0:
        for lst in (ctx.words, ctx.lines):
            for e in lst:
                e["bbox"] = [v * sc for v in e["bbox"]]
                e["quad"] = [[p[0] * sc, p[1] * sc] for p in e["quad"]]
    return dict(img=img, ctx=ctx, layout=name, mode=mode, backdrop=bk, ops=ops, size=(W, H))
