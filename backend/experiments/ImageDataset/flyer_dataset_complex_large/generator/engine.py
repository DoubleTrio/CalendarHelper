"""Engine for the 'complex flyers' generator.

Scene   : an RGB canvas that records every piece of text it draws (words + lines) with exact corner quads,
          whether the text is straight, rotated, sheared, or set along a curve.
art_*   : procedural illustrations (sparkles, blobs, wavy rings, pine tree, cocktail glass, balloons, ...)
photo_* : procedural 'photographs' (concert bokeh, landscape, abstract, portrait avatar)
"""
import functools
import math
import os
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import backend.experiments.ImageDataset.flyer_dataset_complex_large.generator.render as R

FD = R.FD
EXTRA_FONTS = []          # absolute paths added with --extra-fonts


@functools.lru_cache(maxsize=4096)
def get_font(path, size):
    p = path if os.path.isabs(path) else FD + path
    return ImageFont.truetype(p, max(6, int(round(size))))


@functools.lru_cache(maxsize=65536)
def char_bbox(path, size, ch):
    b = get_font(path, size).getbbox(ch, anchor="ls")
    if b[3] == b[1] and ch.strip():          # some CFF/.otf fonts report zero-height boxes: fall back to a cap-height estimate
        return (b[0], -0.72 * size, max(b[2], size * 0.5), 0)
    return b


def rgba(c, a=255):
    return tuple(int(v) for v in c[:3]) + (a,)


def aabb(pts):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


# ----------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, W, H, r):
        self.W, self.H, self.r = W, H, r
        self.u = math.sqrt(W * H)
        self.img = Image.new("RGB", (W, H), (255, 255, 255))
        self.words, self.lines = [], []
        self._lid = 0

    # ------------------------------------------------------------------ measuring
    def measure(self, text, font, size, track=0.0, upper=False, vext=None):
        t = text.upper() if upper else text
        f = get_font(font, size)
        tr = track * size
        xs = [f.getlength(t[:i]) + tr * i for i in range(len(t))]
        L, Rr, T, B = 1e9, -1e9, 1e9, -1e9
        for ch, x in zip(t, xs):
            if ch == " ":
                continue
            bl, bt, br, bb = char_bbox(font, int(round(size)), ch)
            L, Rr, T, B = min(L, x + bl), max(Rr, x + br), min(T, bt), max(B, bb)
        if L > Rr:
            L, Rr, T, B = 0, f.getlength(t), -size * 0.7, 0
        if vext:
            T, B = vext
        return dict(text=t, font=font, size=size, f=f, xs=xs, tr=tr, l=L, r=Rr, T=T, B=B, w=Rr - L, h=B - T)

    def text_width(self, text, font, size, track=0.0, upper=False, xscale=1.0):
        return self.measure(text, font, size, track, upper)["w"] * xscale

    # ------------------------------------------------------------------ rendering one layer
    def _render(self, m, color, fx):
        fx = fx or {}
        size = m["size"]
        ext = int(size * 0.12 * (1 + 2 * bool(fx.get("shadow"))) + fx.get("outline", (0, 0))[1] * 2 + fx.get("bold", 0) + fx.get("extrude", (0, 0, 0, 0))[1] * 1.5)
        pad = int(size * 0.25) + ext + 4
        w, h = int(math.ceil(m["w"])) + 2 * pad, int(math.ceil(m["h"])) + 2 * pad
        ox, oy = pad - m["l"], pad - m["T"]
        f, t = m["f"], m["text"]

        def draw_text(dr, dx, dy, fill, sw=0, sf=None):
            if m["tr"] == 0:
                dr.text((ox + dx, oy + dy), t, font=f, fill=fill, anchor="ls", stroke_width=sw, stroke_fill=sf)
            else:
                for ch, x in zip(t, m["xs"]):
                    if ch != " ":
                        dr.text((ox + x + dx, oy + dy), ch, font=f, fill=fill, anchor="ls", stroke_width=sw, stroke_fill=sf)

        out = Image.new("RGBA", (w, h), rgba(color, 0))
        if fx.get("shadow"):
            sc, dx, dy, bl = fx["shadow"]
            sl = Image.new("RGBA", (w, h), rgba(sc, 0))
            draw_text(ImageDraw.Draw(sl), dx, dy, rgba(sc, 255), fx.get("bold", 0), rgba(sc, 255))
            if bl:
                sl = sl.filter(ImageFilter.GaussianBlur(bl))
            out = Image.alpha_composite(out, sl)
        if fx.get("extrude"):
            ec, depth, dx, dy = fx["extrude"]
            el = Image.new("RGBA", (w, h), rgba(ec, 0))
            d = ImageDraw.Draw(el)
            for k in range(int(depth), 0, -1):
                draw_text(d, dx * k / depth * depth, dy * k / depth * depth, rgba(ec, 255), fx.get("bold", 0), rgba(ec, 255))
            out = Image.alpha_composite(out, el)
        ml = Image.new("RGBA", (w, h), rgba(color, 0))
        osw = fx.get("outline", (None, 0))
        sw = max(osw[1], fx.get("bold", 0))
        sf = rgba(osw[0], 255) if osw[1] else rgba(color, 255)
        draw_text(ImageDraw.Draw(ml), 0, 0, rgba(color, 255), sw, sf)
        out = Image.alpha_composite(out, ml)
        return out, pad, ox, oy

    # ------------------------------------------------------------------ geometry
    @staticmethod
    def _matrix(angle, xscale, shear, pivot, dest):
        c, s = math.cos(angle), math.sin(angle)
        A = np.array([[c, -s], [s, c]]) @ np.array([[1, shear], [0, 1]]) @ np.array([[xscale, 0], [0, 1]])
        t = np.array(dest) - A @ np.array(pivot)
        return A, t

    def _paste(self, layer, A, t):
        w, h = layer.size
        corners = [A @ np.array(p) + t for p in [(0, 0), (w, 0), (w, h), (0, h)]]
        x0, y0 = int(math.floor(min(c[0] for c in corners))), int(math.floor(min(c[1] for c in corners)))
        x1, y1 = int(math.ceil(max(c[0] for c in corners))), int(math.ceil(max(c[1] for c in corners)))
        if abs(A[0, 0] - 1) < 1e-9 and abs(A[1, 1] - 1) < 1e-9 and abs(A[0, 1]) < 1e-9 and abs(A[1, 0]) < 1e-9:
            out = layer
            x0, y0 = int(round(t[0])), int(round(t[1]))
            t = np.array([x0, y0], float)
        else:
            inv = np.linalg.inv(A)
            in0 = inv @ (np.array([x0, y0]) - t)
            out = layer.transform((x1 - x0, y1 - y0), Image.AFFINE, (inv[0, 0], inv[0, 1], in0[0], inv[1, 0], inv[1, 1], in0[1]), Image.BICUBIC)
        self.img.paste(out.convert("RGB"), (x0, y0), out.getchannel("A"))
        return t

    def _bg_mean(self, box):
        x0, y0, x1, y1 = [int(v) for v in box]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(self.W, x1), min(self.H, y1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return (128, 128, 128)
        a = np.asarray(self.img.crop((x0, y0, x1, y1)).resize((8, 8), Image.BILINEAR), float).reshape(-1, 3)
        return tuple(a.mean(0))

    def fix_color(self, color, box, target=3.4):
        """Make sure text colour contrasts with whatever is already painted under it."""
        bg = self._bg_mean(box)
        if R.contrast(color, bg) >= target:
            return color
        cand = [(250, 248, 242), (16, 16, 20)]
        best = max(cand, key=lambda c: R.contrast(c, bg))
        # prefer a nudged version of the intended colour so palettes stay recognisable
        nudged = R.ensure_contrast(color, bg, target)
        return nudged if R.contrast(nudged, bg) >= target else best

    # ------------------------------------------------------------------ text: straight / rotated line
    def text_line(self, text, font, size, color, pos, anchor="lt", label="other", angle=0.0, xscale=1.0, shear=0.0,
                  track=0.0, upper=False, fx=None, register=True, group=None, vext=None, autocolor=True, fit=True, max_w=None):
        m = self.measure(text, font, size, track, upper, vext)
        if fit and abs(angle) < 3:                      # shrink lines that would run off the canvas
            ha = anchor[0]
            avail = {"l": self.W * 0.975 - pos[0], "r": pos[0] - self.W * 0.025, "c": 2 * min(pos[0], self.W - pos[0]) - self.W * 0.05}[ha]
            if avail > 40 and m["w"] * xscale > avail:
                size = size * avail / (m["w"] * xscale) * 0.99
                m = self.measure(text, font, size, track, upper, vext)
        if max_w and m["w"] * xscale > max_w:
            size = size * max_w / (m["w"] * xscale) * 0.99
            m = self.measure(text, font, size, track, upper, vext)
        w, h = m["w"] * xscale, m["h"]
        h_a, v_a = anchor[0], anchor[1]
        cx = pos[0] + {"l": w / 2, "c": 0, "r": -w / 2}[h_a]
        cy = pos[1] + {"t": h / 2, "m": 0, "b": -h / 2, "s": -(m["T"] + m["B"]) / 2}[v_a]
        ang = math.radians(angle)
        if autocolor:
            rad = math.hypot(w, h) / 2
            color = self.fix_color(color, (cx - (abs(math.cos(ang)) * w + abs(math.sin(ang)) * h) / 2, cy - (abs(math.sin(ang)) * w + abs(math.cos(ang)) * h) / 2,
                                           cx + (abs(math.cos(ang)) * w + abs(math.sin(ang)) * h) / 2, cy + (abs(math.sin(ang)) * w + abs(math.cos(ang)) * h) / 2))
        if fx and fx.get("outline") and fx["outline"][1]:
            pass
        layer, pad, ox, oy = self._render(m, color, fx)
        pivot = (pad + m["w"] / 2, pad + h / 2)
        A, t = self._matrix(ang, xscale, shear, pivot, (cx, cy))
        self._paste(layer, A, t)
        if not register or label is None:
            return aabb([A @ np.array(p) + t for p in [(pad, pad), (pad + m["w"], pad), (pad + m["w"], pad + h), (pad, pad + h)]])

        def q(x0, x1):
            return [list(map(float, A @ np.array(p) + t)) for p in [(x0, pad), (x1, pad), (x1, pad + h), (x0, pad + h)]]

        words, idx = [], 0
        for wd in m["text"].split(" "):
            if wd:
                i0, i1 = idx, idx + len(wd) - 1
                x0 = ox + m["xs"][i0] + char_bbox(font, int(round(size)), wd[0])[0]
                x1 = ox + m["xs"][i1] + char_bbox(font, int(round(size)), wd[-1])[2]
                words.append((wd, q(x0, x1)))
            idx += len(wd) + 1
        lq = q(pad, pad + m["w"])
        self._register(label, words, lq, False, group)
        return aabb(lq)

    def _register(self, label, words, line_quad, curved, group=None):
        self._lid += 1
        gid = group if group is not None else self._lid
        for it in words:
            wd, qd = it[0], it[1]
            poly = it[2] if len(it) > 2 else qd
            chars = it[3] if len(it) > 3 else None
            self.words.append(dict(text=wd, quad=qd, poly=poly, chars=chars, bbox=aabb(poly), label=label, group=gid, curved=curved))
        if curved:    # a curved line has no single box: one 'line' per word, same group
            for it in words:
                wd, qd = it[0], it[1]
                poly = it[2] if len(it) > 2 else qd
                chars = it[3] if len(it) > 3 else None
                self._lid += 1
                self.lines.append(dict(id=self._lid, group=gid, text=wd, quad=qd, poly=poly, chars=chars, bbox=aabb(poly), label=label, curved=True))
        else:
            self.lines.append(dict(id=self._lid, group=gid, text=" ".join(w[0] for w in words), quad=line_quad, poly=line_quad, bbox=aabb(line_quad), label=label, curved=False))

    # ------------------------------------------------------------------ text along a path (arc / wave / circle)
    def path_text(self, text, font, size, color, path_fn, label="other", track=0.0, upper=False, fx=None, xscale=1.0,
                  vext=None, group=None, centre_s=0.0):
        """path_fn(s) -> (x, y, theta): point on the baseline and rotation (radians, clockwise on screen) at arc-length s
        measured from the middle of the text."""
        m = self.measure(text, font, size, track, upper, vext)
        t = m["text"]
        f = m["f"]
        total = (f.getlength(t) + m["tr"] * (len(t) - 1)) * xscale
        T, B = m["T"], m["B"]
        pts_all = []
        for i, ch in enumerate(t):
            if ch == " ":
                continue
            adv = f.getlength(ch) * xscale
            s = (m["xs"][i] * xscale + adv / 2) - total / 2 + centre_s
            pts_all.append(path_fn(s))
        if not pts_all:
            return None
        xs_, ys_ = [p[0] for p in pts_all], [p[1] for p in pts_all]
        rr = size * 1.3
        if color is not None:
            color = self.fix_color(color, (min(xs_) - rr, min(ys_) - rr, max(xs_) + rr, max(ys_) + rr))
        glyph_quads = {}
        for i, ch in enumerate(t):
            if ch == " ":
                continue
            adv = f.getlength(ch) * xscale
            s = (m["xs"][i] * xscale + adv / 2) - total / 2 + centre_s
            x, y, th = path_fn(s)
            gm = self.measure(ch, font, size, 0, False, (T, B))
            layer, pad, ox, oy = self._render(gm, color, fx)
            bl, _, br, _ = char_bbox(font, int(round(size)), ch)
            pivot = (ox + f.getlength(ch) / 2, oy)           # baseline centre of the glyph advance
            A, tt = self._matrix(th, xscale, 0.0, pivot, (x, y))
            self._paste(layer, A, tt)
            box = [(ox + bl, oy + T), (ox + br, oy + T), (ox + br, oy + B), (ox + bl, oy + B)]
            glyph_quads[i] = [A @ np.array(p) + tt for p in box]
        words, idx = [], 0
        for wd in t.split(" "):
            if wd:
                pts = np.array([p for i in range(idx, idx + len(wd)) if i in glyph_quads for p in glyph_quads[i]], np.float32)
                rect = cv2.boxPoints(cv2.minAreaRect(pts))
                hull = cv2.convexHull(pts)[:, 0, :]
                chars = [[list(map(float, p)) for p in glyph_quads[i]] for i in range(idx, idx + len(wd)) if i in glyph_quads]
                words.append((wd, [list(map(float, p)) for p in rect], [list(map(float, p)) for p in hull], chars))
            idx += len(wd) + 1
        if label is not None:
            self._register(label, words, None, True, group)
        return aabb([p for it in words for p in it[1]])

    # arcs ---------------------------------------------------------------------------------------
    @staticmethod
    def arc_up(cx, cy_centre, radius):
        """text on top of a circle centred (cx, cy_centre): reads left->right, glyph tops point outwards."""
        return lambda s: (cx + radius * math.sin(s / radius), cy_centre - radius * math.cos(s / radius), s / radius)

    @staticmethod
    def arc_down(cx, cy_centre, radius):
        """text along the bottom of a circle (a 'smile'): glyph tops point towards the centre."""
        return lambda s: (cx + radius * math.sin(s / radius), cy_centre + radius * math.cos(s / radius), -s / radius)

    @staticmethod
    def wave(cx, cy, amp, wavelength, phase=0.0):
        def fn(s):
            k = 2 * math.pi / wavelength
            return (cx + s, cy + amp * math.sin(k * s + phase), math.atan(amp * k * math.cos(k * s + phase)))
        return fn

    # ------------------------------------------------------------------ paragraphs / fitting
    def wrap(self, text, font, size, max_w, track=0.0, upper=False, xscale=1.0):
        lines = []
        for para in text.split("\n"):
            cur = ""
            for wd in para.split():
                trial = (cur + " " + wd).strip()
                if cur and self.text_width(trial, font, size, track, upper, xscale) > max_w:
                    lines.append(cur)
                    cur = wd
                else:
                    cur = trial
            lines.append(cur)
        return lines

    def paragraph(self, text, font, size, color, x, y, w, align="l", leading=1.25, label="other", xscale=1.0, track=0.0, upper=False,
                  fx=None, angle=0.0, shear=0.0, group=None, line_colors=None):
        """Place a wrapped paragraph; y = top of first line's em box. Returns bottom y."""
        lines = self.wrap(text, font, size, w, track, upper, xscale)
        gid = group if group is not None else None
        yy = y + size * 0.85
        for k, ln in enumerate(lines):
            if not ln:
                yy += size * leading
                continue
            px = {"l": x, "c": x + w / 2, "r": x + w}[align]
            col = line_colors[k % len(line_colors)] if line_colors else color
            self.text_line(ln, font, size, col, (px, yy), anchor=align + "s", label=label, xscale=xscale, track=track, upper=upper,
                           fx=fx, angle=angle, shear=shear)
            yy += size * leading
        return yy - size * 0.85 + size * (leading - 0.0) * 0.0 + (size * 0.85 - size * 0.85)

    def fit_paragraph(self, text, font, color, box, max_size, min_size, **kw):
        """Largest size in [min,max] where the wrapped paragraph fits box=(x,y,w,h). Returns (bottom, size) or None."""
        x, y, w, h = box
        leading = kw.get("leading", 1.25)
        size = max_size
        while size >= min_size:
            lines = self.wrap(text, font, size, w, kw.get("track", 0.0), kw.get("upper", False), kw.get("xscale", 1.0))
            if len(lines) * size * leading <= h * 1.0 + size * 0.25 and all(
                    self.text_width(l, font, size, kw.get("track", 0.0), kw.get("upper", False), kw.get("xscale", 1.0)) <= w * 1.001 for l in lines):
                bottom = self.paragraph(text, font, size, color, x, y, w, **kw)
                return bottom, size
            size *= 0.94
        return None

    def best_split(self, text, font, max_w, max_h, max_size, min_size, max_lines=3, track=0.0, upper=False, xscale=1.0, leading=1.0):
        """Split a short text (a title) into 1..max_lines balanced lines; returns (lines, size) with the biggest size that fits."""
        words = text.split()
        best = None
        n = len(words)
        for k in range(1, min(max_lines, n) + 1):
            for cuts in _combos(n, k):
                parts = [" ".join(words[a:b]) for a, b in zip((0,) + cuts, cuts + (n,))]
                size = max_size
                while size >= min_size:
                    wmax = max(self.text_width(p, font, size, track, upper, xscale) for p in parts)
                    if wmax <= max_w and len(parts) * size * leading <= max_h:
                        break
                    size *= 0.95
                else:
                    continue
                score = size - 0.02 * size * (k - 1)
                if best is None or score > best[0]:
                    best = (score, parts, size)
        if best:
            return best[1], best[2]
        if min_size > 12:                                   # nothing fit: retry allowing much smaller type
            return self.best_split(text, font, max_w, max_h, min_size, min_size * 0.45, max_lines, track, upper, xscale, leading) or ([text], min_size * 0.45)
        return [text], min_size

    # ------------------------------------------------------------------ images / layers
    def paste_rgba(self, layer, cx, cy, rot=0.0, scale=1.0):
        if scale != 1.0:
            layer = layer.resize((max(1, int(layer.width * scale)), max(1, int(layer.height * scale))), Image.LANCZOS)
        if rot:
            layer = layer.rotate(-rot, expand=True, resample=Image.BICUBIC)
        self.img.paste(layer.convert("RGB"), (int(cx - layer.width / 2), int(cy - layer.height / 2)), layer.getchannel("A"))

    def shadow_under(self, mask_img, x, y, blur=12, off=(8, 10), alpha=90):
        """soft drop shadow for an L-mode mask whose top-left is at (x, y)"""
        pad = blur * 3
        sh = Image.new("L", (mask_img.width + 2 * pad, mask_img.height + 2 * pad), 0)
        sh.paste(mask_img.point(lambda v: v * alpha // 255), (pad, pad))
        sh = sh.filter(ImageFilter.GaussianBlur(blur))
        black = Image.new("RGB", sh.size, (0, 0, 0))
        self.img.paste(black, (x - pad + off[0], y - pad + off[1]), sh)

    def paste_photo(self, photo, x, y, shape="circle", border=None, shadow=True, rot=0.0):
        """photo: RGB image already sized (w,h); shape mask applied; (x,y)=top-left."""
        w, h = photo.size
        k = 3
        m = Image.new("L", (w * k, h * k), 0)
        d = ImageDraw.Draw(m)
        if shape == "circle":
            d.ellipse([0, 0, w * k - 1, h * k - 1], fill=255)
        elif shape == "arch":
            d.rectangle([0, h * k // 2, w * k, h * k], fill=255)
            d.ellipse([0, 0, w * k - 1, h * k * 0.9], fill=255)
            d.ellipse([0, 0, w * k - 1, w * k - 1], fill=255)
            d.rectangle([0, w * k // 2, w * k, h * k], fill=255)
        elif shape == "rounded":
            d.rounded_rectangle([0, 0, w * k - 1, h * k - 1], radius=min(w, h) * k * 0.12, fill=255)
        elif shape == "rect":
            d.rectangle([0, 0, w * k, h * k], fill=255)
        elif shape == "blob":
            pts = blob_pts(w * k / 2, h * k / 2, min(w, h) * k * 0.46, self.r, 0.12)
            d.polygon(pts, fill=255)
        m = m.resize((w, h), Image.LANCZOS)
        if rot:
            m2 = Image.new("L", (w, h), 0)
            ph = photo.convert("RGBA")
            ph.putalpha(m)
            ph = ph.rotate(-rot, expand=True, resample=Image.BICUBIC)
            x -= (ph.width - w) // 2
            y -= (ph.height - h) // 2
            m = ph.getchannel("A")
            photo = ph.convert("RGB")
        if shadow:
            self.shadow_under(m, x, y)
        if border:
            bw = border[1]
            big = Image.new("L", (m.width + 2 * bw, m.height + 2 * bw), 0)
            big.paste(m, (bw, bw))
            big = big.filter(ImageFilter.MaxFilter(2 * bw + 1)) if bw < 12 else big.filter(ImageFilter.GaussianBlur(bw / 2)).point(lambda v: 255 if v > 30 else 0)
            self.img.paste(Image.new("RGB", big.size, border[0]), (x - bw, y - bw), big)
        self.img.paste(photo, (x, y), m)


def _combos(n, k):
    """all ways to cut n words into k contiguous groups -> tuples of cut indices"""
    import itertools
    return [c for c in itertools.combinations(range(1, n), k - 1)]


# ----------------------------------------------------------------------------------------------
# procedural illustrations
# ----------------------------------------------------------------------------------------------
def blob_pts(cx, cy, rad, r, irr=0.25, n=140, phases=None):
    ph = phases or [r.uniform(0, 6.28) for _ in range(3)]
    am = [irr * a for a in (0.6, 0.45, 0.3)]
    pts = []
    for i in range(n):
        th = i / n * 2 * math.pi
        rr = rad * (1 + sum(a * math.sin((k + 2) * th + p) for k, (a, p) in enumerate(zip(am, ph))))
        pts.append((cx + rr * math.cos(th), cy + rr * math.sin(th)))
    return pts


def _ss(w, h, k=2):
    return Image.new("RGBA", (w * k, h * k), (0, 0, 0, 0)), k


def _done(layer, k):
    return layer.resize((layer.width // k, layer.height // k), Image.LANCZOS)


def art_blob(sc, cx, cy, rad, color, alpha=255, irr=0.22, rot=0.0):
    s = int(rad * 2.6)
    layer, k = _ss(s, s)
    ImageDraw.Draw(layer).polygon(blob_pts(s * k / 2, s * k / 2, rad * k, sc.r, irr), fill=rgba(color, alpha))
    sc.paste_rgba(_done(layer, k), cx, cy, rot)


def art_wavy_rings(sc, cx, cy, rad, color, n=9, width=None, rot=0.0):
    s = int(rad * 2.8)
    layer, k = _ss(s, s)
    d = ImageDraw.Draw(layer)
    ph = [sc.r.uniform(0, 6.28) for _ in range(3)]
    width = width or max(3, int(rad * 0.035))
    for i in range(n):
        f = 1 - i / (n + 0.5) * 0.9
        pts = blob_pts(s * k / 2, s * k / 2, rad * f * k, sc.r, 0.3, phases=ph)
        d.line(pts + [pts[0]], fill=rgba(color), width=width * k, joint="curve")
    sc.paste_rgba(_done(layer, k), cx, cy, rot)


def art_sparkle(sc, cx, cy, size, color, points=4, rot=0.0, pinch=0.18):
    s = int(size * 1.2)
    layer, k = _ss(s, s)
    pts = []
    for i in range(points * 2):
        th = i * math.pi / points - math.pi / 2
        rr = size / 2 * (1 if i % 2 == 0 else pinch)
        pts.append((s * k / 2 + rr * k * math.cos(th), s * k / 2 + rr * k * math.sin(th)))
    ImageDraw.Draw(layer).polygon(pts, fill=rgba(color))
    sc.paste_rgba(_done(layer, k), cx, cy, rot)


def art_snowflake(sc, cx, cy, size, color, rot=0.0, alpha=255):
    s = int(size * 1.1)
    layer, k = _ss(s, s)
    d = ImageDraw.Draw(layer)
    c = s * k / 2
    w = max(2, int(size * 0.03)) * k
    for a in range(6):
        th = a * math.pi / 3
        ex, ey = c + math.cos(th) * size * k / 2, c + math.sin(th) * size * k / 2
        d.line([(c, c), (ex, ey)], fill=rgba(color, alpha), width=w)
        for f in (0.45, 0.7):
            bx, by = c + math.cos(th) * size * k / 2 * f, c + math.sin(th) * size * k / 2 * f
            for sgn in (-1, 1):
                t2 = th + sgn * 0.7
                d.line([(bx, by), (bx + math.cos(t2) * size * k * 0.14, by + math.sin(t2) * size * k * 0.14)], fill=rgba(color, alpha), width=w)
    sc.paste_rgba(_done(layer, k), cx, cy, rot)


def art_squiggle(sc, x, y, w, color, amp=None, width=None, rot=0.0):
    amp = amp or w * 0.06
    width = width or max(3, int(w * 0.03))
    layer, k = _ss(int(w + 2 * amp + 10), int(2 * amp + 20))
    d = ImageDraw.Draw(layer)
    pts = [(5 * k + i, (amp + 10) * k + amp * k * math.sin(i / (w * k) * 5 * 2 * math.pi)) for i in range(0, int(w * k), 2)]
    d.line(pts, fill=rgba(color), width=width * k, joint="curve")
    sc.paste_rgba(_done(layer, k), x + w / 2, y, rot)


def art_dots(sc, x, y, w, h, color, spacing, rad, alpha=255):
    layer, k = _ss(int(w), int(h))
    d = ImageDraw.Draw(layer)
    for j in range(int(h // spacing) + 1):
        for i in range(int(w // spacing) + 1):
            cx, cy = i * spacing * k, j * spacing * k
            d.ellipse([cx - rad * k, cy - rad * k, cx + rad * k, cy + rad * k], fill=rgba(color, alpha))
    sc.paste_rgba(_done(layer, k), x + w / 2, y + h / 2)


def art_confetti(sc, n, palette, size_range, region=None, rot=True):
    x0, y0, x1, y1 = region or (0, 0, sc.W, sc.H)
    for _ in range(n):
        s = sc.r.uniform(*size_range)
        cx, cy = sc.r.uniform(x0, x1), sc.r.uniform(y0, y1)
        col = sc.r.choice(palette)
        layer, k = _ss(int(s * 2), int(s * 2))
        d = ImageDraw.Draw(layer)
        kind = sc.r.choice(["circle", "rect", "tri", "ring"])
        c = s * k
        if kind == "circle":
            d.ellipse([c - s * k / 2, c - s * k / 2, c + s * k / 2, c + s * k / 2], fill=rgba(col))
        elif kind == "rect":
            d.rectangle([c - s * k / 2, c - s * k / 5, c + s * k / 2, c + s * k / 5], fill=rgba(col))
        elif kind == "tri":
            d.polygon([(c, c - s * k / 2), (c + s * k / 2, c + s * k / 2), (c - s * k / 2, c + s * k / 2)], fill=rgba(col))
        else:
            d.ellipse([c - s * k / 2, c - s * k / 2, c + s * k / 2, c + s * k / 2], outline=rgba(col), width=max(2, int(s * k / 6)))
        sc.paste_rgba(_done(layer, k), cx, cy, sc.r.uniform(0, 360) if rot else 0)


def art_emoji(sc, ch, cx, cy, size, rot=0.0, sticker=False, shadow=False):
    im = R.emoji_img(ch)
    kk = size / max(im.size)
    im = im.resize((max(1, int(im.width * kk)), max(1, int(im.height * kk))), Image.LANCZOS)
    if sticker:
        bw = max(3, int(size * 0.05))
        a = im.getchannel("A")
        big = Image.new("L", (a.width + 4 * bw, a.height + 4 * bw), 0)
        big.paste(a, (2 * bw, 2 * bw))
        big = big.filter(ImageFilter.MaxFilter(2 * bw + 1)).filter(ImageFilter.GaussianBlur(1))
        st = Image.new("RGBA", big.size, (255, 255, 255, 0))
        st.putalpha(big)
        st.alpha_composite(im, (2 * bw, 2 * bw))
        im = st
    if shadow:
        a = im.getchannel("A")
        sh = Image.new("RGBA", (im.width + 40, im.height + 40), (0, 0, 0, 0))
        blk = Image.new("RGBA", im.size, (0, 0, 0, 255))
        blk.putalpha(a.point(lambda v: v * 90 // 255))
        sh.alpha_composite(blk, (20 + 6, 20 + 8))
        sh = sh.filter(ImageFilter.GaussianBlur(8))
        sh.alpha_composite(im, (20, 20))
        im = sh
    sc.paste_rgba(im, cx, cy, rot)


def art_pine(sc, cx, base_y, height, colors, ornaments=True, rot=0.0, trunk=(120, 85, 50)):
    w = int(height * 0.62)
    layer, k = _ss(w + 20, int(height) + 20)
    d = ImageDraw.Draw(layer)
    n = 6
    top = 10
    for i in range(n):
        y0 = top + i * height * 0.14
        y1 = y0 + height * (0.30 + 0.04 * i)
        half = w / 2 * (0.25 + 0.75 * (i + 1) / n)
        pts = [(w / 2 + 10, y0)]
        steps = 7
        for s_ in range(steps + 1):
            f = s_ / steps
            pts.append((w / 2 + 10 + half * f + sc.r.uniform(-3, 3), y0 + (y1 - y0) * f ** 0.85 + (6 if s_ % 2 else 0)))
        for s_ in range(steps + 1):
            f = 1 - s_ / steps
            pts.append((w / 2 + 10 - half * f + sc.r.uniform(-3, 3), y0 + (y1 - y0) * f ** 0.85 + (6 if s_ % 2 else 0)))
        d.polygon([(x * k, y * k) for x, y in pts], fill=rgba(colors[i % len(colors)]))
    d.rectangle([(w / 2 + 10 - height * 0.04) * k, (top + height * 0.82) * k, (w / 2 + 10 + height * 0.04) * k, (height + 10) * k], fill=rgba(trunk))
    if ornaments:
        for _ in range(12):
            oy = top + height * sc.r.uniform(0.2, 0.8)
            half = w / 2 * (0.25 + 0.75 * (oy - top) / height) * 0.8
            ox = w / 2 + 10 + sc.r.uniform(-half, half)
            rr = height * 0.022
            d.ellipse([(ox - rr) * k, (oy - rr) * k, (ox + rr) * k, (oy + rr) * k], fill=rgba(sc.r.choice([(240, 225, 190), (200, 60, 60), (230, 190, 70), (250, 250, 245)])))
    ps = [(w / 2 + 10, top - 6)]
    pts = []
    for i in range(10):
        th = i * math.pi / 5 - math.pi / 2
        rr = height * 0.045 * (1 if i % 2 == 0 else 0.45)
        pts.append(((w / 2 + 10 + rr * math.cos(th)) * k, (top + 4 + rr * math.sin(th)) * k))
    d.polygon(pts, fill=rgba((240, 210, 90)))
    lay = _done(layer, k).filter(ImageFilter.GaussianBlur(0.6))
    sc.paste_rgba(lay, cx, base_y - lay.height / 2, rot)


def art_glass(sc, cx, cy, size, liquid, outline, rot=0.0, garnish=(250, 200, 0)):
    layer, k = _ss(int(size), int(size))
    d = ImageDraw.Draw(layer)
    s = size * k
    lw = int(s * 0.035)
    top_l, top_r, bot_l, bot_r = (s * 0.18, s * 0.25), (s * 0.82, s * 0.25), (s * 0.26, s * 0.85), (s * 0.74, s * 0.85)
    d.polygon([top_l, top_r, bot_r, bot_l], fill=rgba(liquid))
    d.line([top_l, bot_l, bot_r, top_r], fill=rgba(outline), width=lw, joint="curve")
    d.line([(s * 0.18, s * 0.25), (s * 0.82, s * 0.25)], fill=rgba(outline), width=lw)
    d.rectangle([s * 0.2, s * 0.85, s * 0.8, s * 0.9], outline=rgba(outline), width=lw)
    d.line([(s * 0.55, s * 0.6), (s * 0.62, s * 0.08), (s * 0.78, s * 0.0)], fill=rgba(garnish), width=int(lw * 1.6))
    d.pieslice([s * 0.04, s * 0.14, s * 0.3, s * 0.4], 180, 360, fill=rgba(garnish))
    sc.paste_rgba(_done(layer, k), cx, cy, rot)


def art_balloons(sc, cx, cy, size, colors, rot=0.0):
    layer, k = _ss(int(size), int(size * 1.3))
    d = ImageDraw.Draw(layer)
    s = size * k
    for i, col in enumerate(colors[:3]):
        bx = s * (0.3 + 0.2 * i)
        by = s * (0.3 + 0.08 * (i % 2))
        rx, ry = s * 0.17, s * 0.21
        d.line([(bx, by + ry), (s * 0.5, s * 1.2)], fill=rgba((90, 90, 90)), width=max(2, int(s * 0.008)))
        d.polygon([(bx, by + ry), (bx - s * 0.02, by + ry + s * 0.03), (bx + s * 0.02, by + ry + s * 0.03)], fill=rgba(col))
        d.ellipse([bx - rx, by - ry, bx + rx, by + ry], fill=rgba(col))
        d.ellipse([bx - rx * 0.55, by - ry * 0.65, bx - rx * 0.2, by - ry * 0.3], fill=rgba((255, 255, 255), 90))
    sc.paste_rgba(_done(layer, k), cx, cy, rot)


def art_moon(sc, cx, cy, size, color, bg_hint=None, rot=0.0):
    layer, k = _ss(int(size), int(size))
    s = size * k
    d = ImageDraw.Draw(layer)
    d.ellipse([s * 0.1, s * 0.1, s * 0.9, s * 0.9], fill=rgba(color))
    m = Image.new("L", layer.size, 0)
    ImageDraw.Draw(m).ellipse([s * 0.3, s * 0.02, s * 1.0, s * 0.72], fill=255)
    layer.putalpha(Image.fromarray(np.minimum(np.array(layer.getchannel("A")), 255 - np.array(m))))
    sc.paste_rgba(_done(layer, k), cx, cy, rot)


def art_sun(sc, cx, cy, size, color, rays=14, rot=0.0):
    layer, k = _ss(int(size), int(size))
    s = size * k
    d = ImageDraw.Draw(layer)
    for i in range(rays):
        th = i / rays * 2 * math.pi
        d.polygon([(s / 2 + math.cos(th - 0.07) * s * 0.3, s / 2 + math.sin(th - 0.07) * s * 0.3), (s / 2 + math.cos(th) * s * 0.5, s / 2 + math.sin(th) * s * 0.5),
                   (s / 2 + math.cos(th + 0.07) * s * 0.3, s / 2 + math.sin(th + 0.07) * s * 0.3)], fill=rgba(color))
    d.ellipse([s * 0.22, s * 0.22, s * 0.78, s * 0.78], fill=rgba(color))
    sc.paste_rgba(_done(layer, k), cx, cy, rot)


def art_flower(sc, cx, cy, size, petal, centre, n=7, rot=0.0):
    layer, k = _ss(int(size), int(size))
    s = size * k
    for i in range(n):
        pl = Image.new("RGBA", layer.size, (0, 0, 0, 0))
        ImageDraw.Draw(pl).ellipse([s * 0.38, s * 0.04, s * 0.62, s * 0.5], fill=rgba(petal))
        layer.alpha_composite(pl.rotate(i * 360 / n, center=(s / 2, s / 2), resample=Image.BICUBIC))
    ImageDraw.Draw(layer).ellipse([s * 0.38, s * 0.38, s * 0.62, s * 0.62], fill=rgba(centre))
    sc.paste_rgba(_done(layer, k), cx, cy, rot)


def art_bunting(sc, y, colors, n=9, sag=0.04, size=None, x0=0, x1=None):
    x1 = x1 or sc.W
    size = size or (x1 - x0) / n * 0.8
    layer, k = _ss(int(x1 - x0), int(size * 2 + sag * sc.H + 20))
    d = ImageDraw.Draw(layer)
    sg = sag * sc.H
    pts = [(i, 10 + sg * math.sin(i / (x1 - x0) * math.pi)) for i in range(0, int(x1 - x0) + 1, 4)]
    d.line([(a * k, b * k) for a, b in pts], fill=rgba((80, 70, 60)), width=2 * k)
    for i in range(n):
        px = (i + 0.5) / n * (x1 - x0)
        py = 10 + sg * math.sin(px / (x1 - x0) * math.pi)
        d.polygon([((px - size / 2) * k, py * k), ((px + size / 2) * k, py * k), (px * k, (py + size) * k)], fill=rgba(colors[i % len(colors)]))
    lay = _done(layer, k)
    sc.img.paste(lay.convert("RGB"), (int(x0), int(y)), lay.getchannel("A"))


def art_mountains(sc, y_base, colors, height, x0=0, x1=None):
    x1 = x1 or sc.W
    for li, col in enumerate(colors):
        pts = [(x0, sc.H)]
        n = 14
        base = y_base - li * height * 0.12
        prev = sc.r.uniform(0.3, 0.7)
        for i in range(n + 1):
            prev = min(1, max(0.1, prev + sc.r.uniform(-0.35, 0.35)))
            pts.append((x0 + (x1 - x0) * i / n, base - height * prev * (1 - 0.2 * li)))
        pts.append((x1, sc.H))
        ImageDraw.Draw(sc.img).polygon(pts, fill=col)


# ----------------------------------------------------------------------------------------------
# procedural 'photographs'
# ----------------------------------------------------------------------------------------------
def _grad(w, h, c1, c2, vertical=True):
    t = (np.linspace(0, 1, h)[:, None] if vertical else np.linspace(0, 1, w)[None, :]) * np.ones((h, w))
    return (np.array(c1, float) * (1 - t[..., None]) + np.array(c2, float) * t[..., None])


def _finish_photo(arr, r, noise=6, vig=0.35, blur=0.0, mono=False):
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    v = np.hypot(xx - w / 2, yy - h / 2) / np.hypot(w / 2, h / 2)
    arr = arr * (1 - vig * v[..., None] ** 2)
    arr = arr + np.random.default_rng(r.randint(0, 10 ** 9)).normal(0, noise, arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype("uint8"), "RGB")
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    if mono:
        img = img.convert("L").convert("RGB")
    return img


def photo_bokeh(w, h, r, hue=None, mono=False):
    hue = r.random() if hue is None else hue
    arr = _grad(w, h, R.hsv(hue, 0.6, 0.12), R.hsv(hue + 0.08, 0.5, 0.35))
    img = Image.fromarray(arr.astype("uint8"), "RGB").convert("RGBA")
    lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    for _ in range(r.randint(3, 6)):                    # light beams
        x = r.uniform(0.1, 0.9) * w
        spread = r.uniform(0.08, 0.2) * w
        tx = x + r.uniform(-0.3, 0.3) * w
        d.polygon([(x, 0), (x + 6, 0), (tx + spread, h * 0.9), (tx - spread, h * 0.9)], fill=R.hsv(hue + r.uniform(-0.1, 0.1), 0.25, 1.0) + (r.randint(25, 60),))
    lay = lay.filter(ImageFilter.GaussianBlur(w * 0.012))
    img.alpha_composite(lay)
    lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    for _ in range(r.randint(25, 60)):                  # bokeh discs
        rr = r.uniform(0.01, 0.06) * w
        x, y = r.uniform(0, w), r.uniform(0, h * 0.7)
        d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=R.hsv(hue + r.uniform(-0.15, 0.15), r.uniform(0.1, 0.6), 1.0) + (r.randint(30, 110),))
    img.alpha_composite(lay.filter(ImageFilter.GaussianBlur(2)))
    d = ImageDraw.Draw(img)
    for i in range(r.randint(10, 18)):                  # crowd silhouettes + raised arms
        x = (i + r.uniform(-0.3, 0.3)) / 14 * w
        hy = h * r.uniform(0.74, 0.88)
        hr = w * r.uniform(0.04, 0.065)
        d.ellipse([x - hr, hy - hr, x + hr, hy + hr], fill=(6, 6, 8, 255))
        d.ellipse([x - hr * 1.9, hy + hr * 0.9, x + hr * 1.9, hy + hr * 5], fill=(6, 6, 8, 255))
        if r.random() < 0.5:
            d.line([(x + hr, hy + hr * 2), (x + hr * r.uniform(1.5, 3), hy - hr * r.uniform(2, 4))], fill=(6, 6, 8, 255), width=int(hr * 0.5))
    return _finish_photo(np.array(img.convert("RGB"), float), r, 5, 0.4, 1.0, mono)


def photo_landscape(w, h, r, mono=False):
    h1 = r.uniform(0.02, 0.12)
    sky = _grad(w, h, R.hsv(h1 + 0.55, 0.5, 0.75), R.hsv(h1 + 0.05, 0.45, 1.0))
    img = Image.fromarray(sky.astype("uint8"), "RGB").convert("RGBA")
    lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sx, sy, sr = r.uniform(0.2, 0.8) * w, r.uniform(0.3, 0.55) * h, w * r.uniform(0.07, 0.13)
    ImageDraw.Draw(lay).ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(255, 240, 200, 230))
    img.alpha_composite(lay.filter(ImageFilter.GaussianBlur(sr * 0.5)))
    d = ImageDraw.Draw(img)
    for li in range(4):
        base = h * (0.6 + 0.08 * li)
        pts = [(0, h)]
        prev = r.uniform(0.3, 0.8)
        for i in range(13):
            prev = min(1, max(0.1, prev + r.uniform(-0.35, 0.35)))
            pts.append((w * i / 12, base - h * 0.28 * prev * (1 - 0.18 * li)))
        pts.append((w, h))
        d.polygon(pts, fill=R.mix(R.hsv(h1 + 0.6, 0.35, 0.6), R.hsv(h1 + 0.6, 0.5, 0.12), li / 3) + (255,))
    return _finish_photo(np.array(img.convert("RGB"), float), r, 5, 0.3, 0.6, mono)


def photo_abstract(w, h, r, mono=False):
    hue = r.random()
    arr = _grad(w, h, R.hsv(hue, 0.6, 0.9), R.hsv(hue + 0.15, 0.6, 0.5), r.random() < 0.5)
    img = Image.fromarray(arr.astype("uint8"), "RGB").convert("RGBA")
    d = ImageDraw.Draw(img)
    for _ in range(r.randint(4, 9)):
        cx, cy, rad = r.uniform(0, w), r.uniform(0, h), w * r.uniform(0.1, 0.4)
        d.polygon(blob_pts(cx, cy, rad, r, 0.3), fill=R.hsv(hue + r.uniform(-0.2, 0.2), r.uniform(0.3, 0.8), r.uniform(0.4, 1.0)) + (r.randint(60, 160),))
    img = img.filter(ImageFilter.GaussianBlur(w * 0.01)).convert("RGB")
    return _finish_photo(np.array(img, float), r, 6, 0.2, 0.0, mono)


SKIN = [(236, 190, 160), (214, 160, 120), (176, 120, 85), (120, 80, 56), (90, 58, 40), (245, 210, 185)]
HAIR = [(30, 24, 22), (70, 45, 30), (140, 100, 60), (190, 160, 100), (200, 200, 200), (90, 30, 20)]
CLOTH = [(40, 50, 90), (120, 30, 50), (30, 30, 30), (200, 200, 205), (60, 100, 80), (180, 120, 40), (90, 60, 120)]


def photo_avatar(s, r):
    """a stylised head-and-shoulders portrait: studio background, soft focus, grain"""
    hue = r.random()
    bgs = [R.hsv(hue, 0.25, 0.55), R.hsv(hue, 0.2, 0.85), (70, 72, 78), (200, 190, 175)]
    bgc = r.choice(bgs)
    arr = _grad(s, s, bgc, R.mix(bgc, (0, 0, 0), 0.35))
    img = Image.fromarray(arr.astype("uint8"), "RGB").convert("RGBA")
    d = ImageDraw.Draw(img)
    skin, hair, cloth = r.choice(SKIN), r.choice(HAIR), r.choice(CLOTH)
    cx = s * 0.5 + r.uniform(-0.04, 0.04) * s
    d.ellipse([cx - s * 0.42, s * 0.72, cx + s * 0.42, s * 1.5], fill=cloth + (255,))                  # shoulders
    d.polygon([(cx - s * 0.1, s * 0.72), (cx + s * 0.1, s * 0.72), (cx, s * 0.9)], fill=R.mix(skin, (0, 0, 0), 0.15) + (255,))
    d.rectangle([cx - s * 0.075, s * 0.6, cx + s * 0.075, s * 0.76], fill=R.mix(skin, (0, 0, 0), 0.2) + (255,))   # neck
    fr = s * r.uniform(0.17, 0.2)
    fy = s * 0.43
    style = r.choice(["short", "long", "bald", "beard"])
    if style == "long":
        d.ellipse([cx - fr * 1.35, fy - fr * 1.3, cx + fr * 1.35, fy + fr * 2.0], fill=hair + (255,))
    d.ellipse([cx - fr * 0.9, fy - fr * 1.15, cx + fr * 0.9, fy + fr * 1.2], fill=skin + (255,))        # face
    if style in ("short", "beard", "long"):
        d.pieslice([cx - fr * 1.0, fy - fr * 1.35, cx + fr * 1.0, fy + fr * 0.55], 180, 360, fill=hair + (255,))
    if style == "beard":
        d.pieslice([cx - fr * 0.9, fy - fr * 0.2, cx + fr * 0.9, fy + fr * 1.35], 0, 180, fill=hair + (255,))
    if r.random() < 0.4:                                                                               # glasses
        for sx in (-1, 1):
            d.ellipse([cx + sx * fr * 0.42 - fr * 0.3, fy - fr * 0.1, cx + sx * fr * 0.42 + fr * 0.3, fy + fr * 0.4], outline=(30, 30, 30, 255), width=max(2, int(s * 0.008)))
        d.line([(cx - fr * 0.12, fy + fr * 0.1), (cx + fr * 0.12, fy + fr * 0.1)], fill=(30, 30, 30, 255), width=max(2, int(s * 0.008)))
    for sx in (-1, 1):
        d.ellipse([cx + sx * fr * 0.42 - fr * 0.07, fy + fr * 0.12, cx + sx * fr * 0.42 + fr * 0.07, fy + fr * 0.26], fill=(25, 25, 25, 255))
    d.arc([cx - fr * 0.3, fy + fr * 0.45, cx + fr * 0.3, fy + fr * 0.8], 20, 160, fill=(120, 50, 50, 255), width=max(2, int(s * 0.007)))
    return _finish_photo(np.array(img.convert("RGB"), float), r, 4, 0.25, 1.4)


PHOTO_FNS = {"bokeh": photo_bokeh, "landscape": photo_landscape, "abstract": photo_abstract}
