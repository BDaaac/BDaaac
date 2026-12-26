"""Draws the last year of GitHub activity as a shelf of tapes on an old TV: one tape per week, taller means more work.

Usage: python activity.py <user> <output.webp>
Needs the GitHub CLI (`gh`) signed in, or GH_TOKEN set.
Private contributions are counted only if the user shows them on the profile.
"""
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
PAPER, INK, BONE, DIM = (231, 222, 200), (28, 25, 24), (236, 233, 225), (164, 162, 157)
INKS = [(74, 168, 188), (216, 92, 76), (98, 172, 132), (228, 160, 62), (150, 124, 214), (208, 104, 164)]

QUERY = """query($login: String!) { user(login: $login) {
  contributionsCollection { contributionCalendar { totalContributions
    weeks { contributionDays { date contributionCount } } } }
  repositories(first: 10, privacy: PUBLIC, ownerAffiliations: OWNER, isFork: false, orderBy: {field: PUSHED_AT, direction: DESC}) {
    nodes { name pushedAt } } } }"""


def fetch(login):
    run = subprocess.run(["gh", "api", "graphql", "-f", f"query={QUERY}", "-f", f"login={login}"], capture_output=True, check=True)
    return json.loads(run.stdout)["data"]["user"]


def font(name, size, weight=None):
    f = ImageFont.truetype(str(HERE / "fonts" / f"{name}.ttf"), size)
    if weight:
        axes = f.get_variation_axes()
        f.set_variation_by_axes([weight if "eight" in (a["name"].decode() if isinstance(a["name"], bytes) else a["name"]) else a["default"] for a in axes])
    return f


def noise(h, w, cell, seed, octaves=3):
    r, out, amp, tot = np.random.default_rng(seed), np.zeros((h, w), np.float32), 1.0, 0.0
    for _ in range(octaves):
        g = r.random((max(2, int(h / cell) + 2), max(2, int(w / cell) + 2)), np.float32)
        out += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        tot, amp, cell = tot + amp, amp / 2, max(1, cell / 2)
    return out / tot


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def age(im, seed, wear=1.0):
    """Turns a flat drawing into old print: mottled ink, scuffs, grain and a worn edge."""
    a = np.asarray(im.convert("RGB"), np.float32) / 255
    h, w = a.shape[:2]
    big, rough = noise(h, w, 90, seed), noise(h, w, 3, seed + 1, 2)
    a = a * (.92 + .08 * big + .08 * rough)[..., None] * (1 + np.random.default_rng(seed).normal(0, .022, (h, w)))[..., None]
    scuff = (smooth(.70, .79, noise(h, w, 9, seed + 2, 2)) * .30 * wear)[..., None]
    a = a * (1 - scuff) + np.array(PAPER) / 255 * .97 * scuff
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    edge = np.minimum(np.minimum(xs, w - 1 - xs), np.minimum(ys, h - 1 - ys)) - 1 - 2.2 * wear * smooth(.5, .8, noise(h, w, 11, seed + 3))
    a = a * (1 - .10 * np.exp(-np.maximum(edge, 0) / 9))[..., None]
    out = np.dstack([a, smooth(-.5, 1.2, edge)])
    return Image.fromarray((np.clip(out, 0, 1) * 255 + .5).astype(np.uint8), "RGBA")


class Crt:
    """Curved glass, beam lines, colour bleed and grain."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        px, py = xs / (w - 1) * 2 - 1, ys / (h - 1) * 2 - 1
        self.mx, self.my = (px * (1 + .045 * py ** 2) * .5 + .5) * (w - 1), (py * (1 + .045 * px ** 2) * .5 + .5) * (h - 1)
        self.off = 1.0 + 1.5 * (px ** 2 + py ** 2)
        rad, m = 34, 9
        qx, qy = np.abs(xs - (w - 1) / 2) - (w / 2 - m - rad), np.abs(ys - (h - 1) / 2) - (h / 2 - m - rad)
        d = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - rad
        self.glass, self.rim = 1 - smooth(-1.5, .5, d), np.exp(-(d / 1.6) ** 2) * .17
        self.outer = 1 - smooth(-1, .5, d - m + 1)
        self.vig = np.clip(1.06 - .34 * (px ** 2 * .8 + py ** 2 * .8) ** 1.4, 0, 1)
        self.sheen = np.exp(-((px / .7) ** 2 + ((py + 1.05) / .5) ** 2)) * .035
        self.lines = .84 + .16 * np.cos(ys * 2 * np.pi / 3)
        self.y = ys[:, 0]

    def __call__(self, im, noise_at=None):
        """noise_at: height (0..1) of the strip of tape noise, or None."""
        w, h, y = self.w, self.h, self.y
        img = np.asarray(im.convert("RGB"), np.float32) / 255
        r = np.random.default_rng(4)
        prof = np.exp(-((y - noise_at * h) / 13) ** 2) if noise_at is not None else y * 0
        shift = prof * (7 + 5 * np.sin(y * .9)) + np.sin(y * .021) * .5 + np.exp(-(h - y) / 7) * 16
        src = img * .90 + cv2.GaussianBlur(img, (0, 0), 9) * .30 + cv2.GaussianBlur(img, (0, 0), 2) * .18
        out = np.empty_like(src)
        for i, s in enumerate((1, 0, -1)):
            out[..., i] = cv2.remap(src[..., i], (self.mx + shift[:, None] + self.off * s).astype(np.float32), self.my.astype(np.float32), cv2.INTER_LINEAR)
        grain = cv2.resize(r.normal(0, 1, (h // 2, w // 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        out = out * self.lines[..., None] + grain[..., None] * (.010 + .10 * prof[:, None, None])
        out += (prof[:, None] * .035)[..., None] + .020 + self.sheen[..., None]
        out = out * (self.vig * self.glass)[..., None] + self.rim[..., None]
        return Image.fromarray((np.clip(np.dstack([out, self.outer]), 0, 1) * 255 + .5).astype(np.uint8), "RGBA")


def spaced(d, x, y, s, f, fill, gap, right=False):
    if right:
        x -= sum(f.getlength(c) + gap for c in s) - gap
    for c in s:
        d.text((x, y), c, font=f, fill=fill, anchor="ls")
        x += f.getlength(c) + gap


def day(iso):
    d = date.fromisoformat(iso[:10])
    return f"{d.day} {d:%b}"


def draw(user, login):
    W, H = 1080, 640
    cal = user["contributionsCollection"]["contributionCalendar"]
    weeks = [(date.fromisoformat(w["contributionDays"][0]["date"]), sum(c["contributionCount"] for c in w["contributionDays"])) for w in cal["weeks"]]
    n, top = len(weeks), max(1, max(c for _, c in weeks))
    im = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(im)
    small, bold = font("jbm", 21, 600), font("jbm", 24, 800)

    num, total = font("handjet", 136, 700), str(cal["totalContributions"])
    d.text((52, 154), total, font=num, fill=INKS[3], anchor="ls")
    x = 52 + num.getlength(total) + 24
    d.text((x, 108), "contributions", font=font("jbm", 30, 800), fill=BONE, anchor="ls")
    d.text((x, 148), "in the last year", font=font("jbm", 27, 600), fill=DIM, anchor="ls")

    # tapes are drawn on their own layer, aged like printed cardboard, then set on the dark shelf
    tapes, mask = Image.new("RGB", (W, H), PAPER), Image.new("L", (W, H), 0)
    td, md = ImageDraw.Draw(tapes), ImageDraw.Draw(mask)
    x0, step, floor = 52, (W - 104) / n, 458
    r = np.random.default_rng(5)
    last, peak = None, max(range(n), key=lambda i: weeks[i][1])
    for i, (first, count) in enumerate(weeks):
        x, w = x0 + i * step, step - 2.4
        c = INKS[(first.month - 1) % 6]
        if first.month != last:
            if (last is not None or first.day < 8) and i < n - 2:
                d.text((x, floor + 44), f"{first:%b}".upper(), font=small, fill=DIM, anchor="ls")
            last = first.month
        if not count:
            d.line([x + 3, floor - 3, x + w - 3, floor - 3], fill=(70, 69, 68), width=3)
            continue
        h = 52 + 200 * (count / top) ** .5  # square root, so one record week does not flatten the rest
        y = floor - h
        md.rectangle([x, y, x + w, floor], fill=255)
        td.rectangle([x, y, x + w, floor], fill=c)
        k = y + 8 + h * r.uniform(.14, .28)
        for a_, b_ in ((y + 6, y + 9), (k, k + 4), (floor - 11, floor - 8)):
            td.rectangle([x, a_, x + w, b_], fill=INK)
        td.ellipse([x + w / 2 - 3.5, floor - 27, x + w / 2 + 3.5, floor - 20], fill=INK)
        if i == peak:
            left = x > W / 2
            d.text((x - 14 if left else x + w + 14, y + 22), f"best week: {count}", font=bold, fill=BONE, anchor="rs" if left else "ls")
    im.paste(age(tapes, 11).convert("RGB"), (0, 0), mask)
    d.rectangle([44, floor + 1, W - 44, floor + 9], fill=(150, 147, 140))

    spaced(d, 52, 552, "LAST WORKED ON", font("jbm", 20, 800), INKS[3], 1)
    spaced(d, W - 52, 552, f"UPDATED {day(date.today().isoformat()).upper()}", font("jbm", 20, 700), DIM, 1, right=True)
    x, f = 52, font("jbm", 29, 800)
    for repo in [q for q in user["repositories"]["nodes"] if q["name"].lower() != login.lower()][:3]:
        s, when = repo["name"] if len(repo["name"]) < 17 else repo["name"][:15] + "…", day(repo["pushedAt"])
        d.text((x, 592), s, font=f, fill=BONE, anchor="ls")
        x += f.getlength(s) + 12
        d.text((x, 592), when, font=small, fill=DIM, anchor="ls")
        x += small.getlength(when) + 40
    return Crt(W, H)(im)


if __name__ == "__main__":
    who, out = sys.argv[1], Path(sys.argv[2])
    draw(fetch(who), who).save(out, quality=88, method=6)
    print(out, out.stat().st_size // 1024, "KB")
