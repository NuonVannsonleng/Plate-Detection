"""Make training plates for the reader: drawn plates with known text, made to look like small camera crops.

    python world/reader_data.py COUNT SEED        writes data/reader/*.npy
"""
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import compose
import plates
from plates import _font
from reader import CHARS, COUNTRIES, HEIGHT, REGIONS, SLOTS, WIDTH

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/reader"
SHARES = [27, 31, 22, 15, 5]                             # Japan has the most to learn: 138 offices and 43 kana


def encode(text):
    codes = [CHARS.index(c) + 1 for c in text[:SLOTS]]
    return codes + [0] * (SLOTS - len(codes))


def foreign(r):
    """Random plates of no particular country, so that the reader learns to say "country unknown"."""
    letters, digits = "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789"
    parts = ["".join(r.choice(p) for _ in range(r.randint(1, 4))) for p in r.sample([letters, digits, letters, digits], r.randint(2, 3))]
    text = r.choice([" ", "-", ""]).join(parts)[:10].strip(" -")
    bg, fg = r.choice([((240, 240, 240), (20, 20, 20)), ((240, 240, 240), (20, 20, 20)), ((245, 200, 40), (20, 20, 20)), ((25, 25, 28), (235, 235, 235)),
                       ((235, 238, 245), (30, 50, 120)), ((40, 110, 60), (240, 240, 240)), ((235, 235, 235), (170, 30, 30))])
    two = r.random() < .25 and len(text) > 5
    img = Image.new("RGB", (420, 230) if two else (620, 140), bg)
    d = ImageDraw.Draw(img)
    if r.random() < .7:
        d.rectangle([3, 3, img.width - 4, img.height - 4], outline=fg, width=4)
    left = 20
    if not two and r.random() < .35:
        d.rectangle([5, 5, 56, 134], fill=(30, 60, 160)); left = 70
        d.text((16, 90), r.choice(["D", "F", "I", "IND", "GB", "PL", "NL", "E"]), (250, 250, 250), font=_font("arialbd.ttf", 22))
    face = _font(r.choice(["arialbd.ttf", "ARIALNB.TTF", "consolab.ttf", "tahomabd.ttf", "bahnschrift.ttf", "impact.ttf", "calibrib.ttf"]), 110)
    lines = [text[:len(text) // 2], text[len(text) // 2:]] if two else [text]
    for n, line in enumerate(lines):
        x0, y0, x1, y1 = face.getbbox(line)
        m = Image.new("L", (max(1, x1 - x0), max(1, y1 - y0)), 0)
        ImageDraw.Draw(m).text((-x0, -y0), line, 255, font=face)
        h = 80 if two else 92
        w = min(int(m.width * h / m.height), img.width - left - 20)
        m = m.resize((max(1, w), h), Image.LANCZOS)
        img.paste(Image.new("RGB", m.size, fg), (left + (img.width - left - 20 - w) // 2, 24 + n * 100), m)
    return img, text.replace(" ", "").replace("-", "")[:9], "", ""


def metal(plate, r):
    """Stamped letters have a light and a dark edge. Many plates also sit in a frame, or have small marks at the sides."""
    img = plate.astype(np.float32)
    h, w = img.shape[:2]
    if r.random() < .5:
        grey, n = cv2.GaussianBlur(img, (0, 0), .8).mean(2), r.choice([1, 2, 2, 3])
        moved = cv2.warpAffine(grey, np.float32([[1, 0, r.choice([-n, 0, n])], [0, 1, r.choice([-n, n])]]), (w, h), borderMode=cv2.BORDER_REPLICATE)
        img = img + r.uniform(.15, .6) * (moved - grey)[..., None]
    if r.random() < .3:                                      # dirt and scratches
        spots = cv2.resize(np.random.default_rng(r.randrange(2 ** 32)).normal(0, 1, (h // 3, w // 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        img = img + spots[..., None] * r.uniform(3, 16)
    img = np.clip(img, 0, 255).astype(np.uint8)
    ink = r.choice([(25, 25, 28), (70, 70, 74), (150, 150, 155)])
    if r.random() < .25:
        for x in (r.randint(2, 7), w - r.randint(3, 8)):
            y = r.randint(h // 5, h // 2)
            cv2.line(img, (x, y), (x, min(h - 4, y + r.randint(h // 6, h // 2))), ink, r.choice([1, 2, 3]))
    if r.random() < .35:
        t, colour = r.randint(3, 14), r.choice([(22, 22, 25), (60, 60, 64), (170, 172, 176), (225, 226, 228), (30, 32, 90)])
        img = cv2.copyMakeBorder(img, t, r.randint(t, 2 * t), t, t, cv2.BORDER_CONSTANT, value=colour)
        if r.random() < .5:
            y = img.shape[0] - r.randint(2, max(3, t))
            cv2.line(img, (0, y), (img.shape[1], y), (215, 216, 218), r.choice([1, 2, 3]))
    return img


def camera(plate, background, r):
    """Tilt a flat plate, cut it out the way a detector would, and add blur, noise and bad light."""
    rng = np.random.default_rng(r.randrange(2 ** 32))
    h, w = plate.shape[:2]
    turn = np.deg2rad(r.gauss(0, 5) if r.random() < .88 else r.uniform(-38, 38))
    q = np.float32([[0, 0], [w, 0], [w, h], [0, h]]) - np.float32([w / 2, h / 2])
    q[:, 0] *= r.uniform(.6, 1.1)
    k, j = r.uniform(-.16, .16), r.uniform(-.06, .06)
    q[[0, 3], 1] *= 1 + k; q[[1, 2], 1] *= 1 - k; q[[0, 1], 0] *= 1 + j; q[[2, 3], 0] *= 1 - j
    q[:, 0] += q[:, 1] * r.gauss(0, .1)
    q = q @ np.float32([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
    lo, hi = q.min(0), q.max(0)
    size = hi - lo
    lo, hi = lo - size * [r.uniform(-.02, .18), r.uniform(-.02, .22)], hi + size * [r.uniform(-.02, .18), r.uniform(-.02, .22)]
    q = ((q - lo) / (hi - lo) * [WIDTH, HEIGHT]).astype(np.float32)
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), q)
    img = cv2.resize(background, (WIDTH, HEIGHT)).astype(np.float32)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)[..., None] / 255.
    img = img * (1 - mask) + cv2.warpPerspective(plate, M, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR).astype(np.float32) * mask
    return degrade(img, r, rng, float(size[0] / size[1]))


def degrade(img, r, rng, shape):
    """Bad light, blur, noise, and only as many pixels as the plate had in the photo. Shape is its width divided by its height."""
    if r.random() < .12:                                    # washed out by the sun or a flash
        img = img * r.uniform(1.2, 1.9) + r.uniform(0, 50)
    if r.random() < .3:
        img = 255 * (np.clip(img, 0, 255) / 255) ** r.uniform(.55, 2.2)
    img = img * r.uniform(.45, 1.15) + r.uniform(-15, 25)
    img = img * np.float32([r.uniform(.85, 1.15) for _ in range(3)])
    if r.random() < .15:                                    # shadow edge across the plate
        a, x = r.uniform(.45, .8), r.uniform(0, WIDTH)
        side = (np.arange(WIDTH)[None] + np.arange(HEIGHT)[:, None] * r.uniform(-1.5, 1.5)) > x
        img = np.where(side[..., None], img * a, img)
    img = np.clip(img, 0, 255).astype(np.float32)
    if r.random() < .25:
        n = r.choice([3, 5, 7])
        line = np.zeros((n, n), np.float32); cv2.line(line, (0, r.randrange(n)), (n - 1, r.randrange(n)), 1)
        img = cv2.filter2D(img, -1, line / line.sum())
    seen = int(np.exp(r.uniform(np.log(26), np.log(190)))) if r.random() < .55 else r.randint(95, 215)   # how many pixels wide the plate was in the photo
    tall = min(HEIGHT * 2, max(9, round(seen / shape)))      # a wide plate has few pixels from top to bottom
    img = cv2.resize(img, (seen, tall), interpolation=cv2.INTER_AREA)
    if r.random() < .35:                                    # a dashcam: soft lens, colours smeared by the video format, then strong sharpening
        img = cv2.GaussianBlur(img, (0, 0), r.uniform(.5, 1.1))
        light = img.mean(2, keepdims=True)
        img = light + cv2.GaussianBlur(img - light, (0, 0), r.uniform(1, 3))
        img = img + r.uniform(1, 3.5) * (img - cv2.GaussianBlur(img, (0, 0), r.uniform(1, 2.2)))
        img = np.clip(img, 0, 255)
    elif r.random() < .5:
        img = cv2.GaussianBlur(img, (0, 0), r.uniform(.25, .75))
    if r.random() < .4:                                     # phones and cameras sharpen every picture
        img = img + r.uniform(.3, 2.2) * (img - cv2.GaussianBlur(img, (0, 0), r.uniform(.7, 1.8)))
    img = np.clip(img + rng.normal(0, r.uniform(0, 7), img.shape), 0, 255).astype(np.uint8)
    if r.random() < .8:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, r.randint(35, 95)])[1], 1)
    return cv2.resize(img, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)


@lru_cache(maxsize=1)
def street_photos():
    """Training photos of the Kaggle dataset, used only as surroundings."""
    files = sorted((ROOT / "data/processed/base/images/train").iterdir())
    return [cv2.imread(str(f)) for f in files[::3]]


def sample(n, seed=0):
    r = random.Random(seed * 10 ** 7 + n)
    country = r.choices(COUNTRIES, SHARES)[0]
    img, number, region, _ = plates.DRAW[country](r) if country else foreign(r)
    flat = cv2.cvtColor(np.asarray(img.resize((320, int(320 * img.height / img.width)), Image.BILINEAR)), cv2.COLOR_RGB2BGR)
    photo = r.choice(street_photos()); H, W = photo.shape[:2]
    s = r.randint(30, 200); x, y = r.randrange(max(1, W - s)), r.randrange(max(1, H - s))
    picture = camera(metal(compose.weather(flat, r), r), photo[y:y + s, x:x + s], r)
    place = 0 if country == "China" else REGIONS.index(region + " " if country == "South Korea" and region else region)
    return picture, [*encode(number), place, COUNTRIES.index(country)]


def batch(job):
    cv2.setNumThreads(1)
    start, count, seed = job
    rows = [sample(n, seed) for n in range(start, start + count)]
    return start, np.stack([r[0] for r in rows]), np.array([r[1] for r in rows], np.int64)


def main(count, seed):
    OUT.mkdir(parents=True, exist_ok=True)
    pictures = np.lib.format.open_memmap(OUT / "pictures.npy", "w+", np.uint8, (count, HEIGHT, WIDTH, 3))
    answers = np.zeros((count, SLOTS + 2), np.int64)
    with ProcessPoolExecutor(max(1, min(12, (os.cpu_count() or 2) - 4))) as pool:
        for start, x, y in pool.map(batch, [(s, min(250, count - s), seed) for s in range(0, count, 250)]):
            pictures[start:start + len(x)] = x
            answers[start:start + len(x)] = y
    pictures.flush()
    np.save(OUT / "answers.npy", answers)
    print(f"{count} training plates saved")


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
