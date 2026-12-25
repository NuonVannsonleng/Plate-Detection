"""Teach the plate finder what plates of the four countries look like.

    python world/train_detector.py

Training pictures: the Kaggle training photos, plus pictures made from those same photos with drawn plates in them:
single photos, streets full of small cars, and blurred close-ups of one car. Signs without a label teach it what is not a plate.
Validation: the Kaggle validation photos, plus 200 pictures made from them in the same way.
"""
import json
import os
import random
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

import compose
import plates

ROOT = Path(__file__).resolve().parent.parent
KAGGLE, SCENES, OUT = ROOT / "data/processed/base", ROOT / "data/processed/world", ROOT / "outputs/world"
COUNT, CHECKS, SEED, SIZE, EPOCHS = 3600, 200, 42, 800, 22


@lru_cache(maxsize=60)
def photo(split, n):
    file = sorted((KAGGLE / "images" / split).iterdir())[n]
    img = cv2.imread(str(file)); h, w = img.shape[:2]
    boxes = []
    for line in (KAGGLE / "labels" / split / f"{file.stem}.txt").read_text().splitlines():
        _, x, y, a, b = map(float, line.split())
        boxes.append(((x - a / 2) * w, (y - b / 2) * h, (x + a / 2) * w, (y + b / 2) * h))
    return img, boxes


def car(split, r, side=900):
    """A street photo whose plates are replaced by drawn ones."""
    img, boxes = photo(split, r.randrange(len(os.listdir(KAGGLE / "images" / split))))
    s = side / max(img.shape[:2])                            # drawn plates need some room to stay sharp
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    done = []
    for box in boxes:
        box = tuple(v * s for v in box)
        img, true, _ = compose.swap(img, box, r.choice(list(plates.DRAW)), r)
        done.append(true or box)
    return img, done


def single(split, r):
    """One photo with a few more plates and signs."""
    img, done = car(split, r)
    for _ in range(r.choice([0, 1, 1, 2, 3])):
        img, true, _ = compose.scatter(img, r.choice(list(plates.DRAW)), r, done)
        if true:
            done.append(true)
    for _ in range(r.choice([0, 1, 2])):
        img = compose.sign(img, r, done)
    return img, done


def street(split, r):
    """Many cars in one picture, so most plates are only 12 to 60 pixels wide."""
    wide, high, across = 1280, r.choice([720, 960]), r.choice([2, 3, 3, 4, 5])
    down = max(1, round(across * high / wide))
    w, h = wide // across + 1, high // down + 1
    canvas, done = np.full((high, wide, 3), 114, np.uint8), []
    for n in range(across * down):
        img, boxes = car(split, r, 700)
        s = max(w / img.shape[1], h / img.shape[0]) * r.uniform(1, 1.15)
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        x, y = r.randint(0, img.shape[1] - w), r.randint(0, img.shape[0] - h)
        left, top = n % across * w, n // across * h
        part = img[y:y + h, x:x + w][:high - top, :wide - left]
        canvas[top:top + part.shape[0], left:left + part.shape[1]] = part
        for a, b, c, d in boxes:
            e, f, g, i = max(a * s - x, 0), max(b * s - y, 0), min(c * s - x, part.shape[1]), min(d * s - y, part.shape[0])
            if g > e and i > f:
                if (g - e) * (i - f) > .5 * (c - a) * (d - b) * s * s:
                    done.append((e + left, f + top, g + left, i + top))
                else:                                        # only a small rest is visible: hide it
                    canvas[int(f) + top:int(i) + top + 1, int(e) + left:int(g) + left + 1] = 114
    for _ in range(r.choice([1, 2, 3, 4])):
        canvas = compose.sign(canvas, r, done)
    return canvas, done


def close(split, r):
    """One car cut out of a bigger picture. Far cars have few pixels and look blurred."""
    for _ in range(10):
        img, boxes = car(split, r)
        if boxes:
            break
    if not boxes:
        return img, boxes
    H, W = img.shape[:2]
    a, b, c, d = r.choice(boxes)
    w = min(W, (c - a) / r.uniform(.12, .45)); h = min(H, w * r.uniform(.6, 1.05))
    x, y = int(min(max(0, (a + c) / 2 - w * r.uniform(.2, .8)), W - w)), int(min(max(0, (b + d) / 2 - h * r.uniform(.45, .9)), H - h))
    img = img[y:y + int(h), x:x + int(w)].copy()
    boxes = [(max(0, p - x), max(0, q - y), min(img.shape[1], u - x), min(img.shape[0], v - y)) for p, q, u, v in boxes]
    boxes = [q for q in boxes if q[2] - q[0] > 6 and q[3] - q[1] > 3]
    if r.random() < .4:
        img = compose.sign(img, r, boxes)
    s = min(1, np.exp(r.uniform(np.log(60), np.log(600))) / img.shape[1])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img, [tuple(v * s for v in q) for q in boxes]


def scene(job):
    """One training picture. Its name says which split it belongs to."""
    split, n = job
    cv2.setNumThreads(1)
    r = random.Random(f"{SEED} {split} {n}")
    img, done = r.choices([single, street, close], [30, 35, 35])[0](split, r)
    if r.random() < .35:                                     # evening, or a dark camera
        img = (255 * (img / 255.) ** r.uniform(1, 1.7) * r.uniform(.35, .8)).astype(np.uint8)
    img = compose.camera(img, r)
    H, W = img.shape[:2]
    cv2.imwrite(str(SCENES / "images" / split / f"scene_{n:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, r.randint(60, 95)])
    lines = [f"0 {(a + c) / 2 / W:.6f} {(b + d) / 2 / H:.6f} {(c - a) / W:.6f} {(d - b) / H:.6f}" for a, b, c, d in
             ((max(0, a), max(0, b), min(W, c), min(H, d)) for a, b, c, d in done) if c - a > 4 and d - b > 2]
    (SCENES / "labels" / split / f"scene_{n:05d}.txt").write_text("\n".join(lines) + "\n")
    return len(lines)


def save_clean(source, target):
    """YOLO also stores folder names and the last git message in its weights. We keep only what is needed."""
    import torch
    saved = torch.load(source, map_location="cpu", weights_only=False)
    saved["git"] = None
    saved["train_args"].update(model="yolo11n.pt", data="data.yaml", project=None)
    torch.save(saved, target)


def main():
    from ultralytics import YOLO
    if SCENES.exists():
        shutil.rmtree(SCENES)
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            shutil.copytree(KAGGLE / kind / split, SCENES / kind / split)
    with ProcessPoolExecutor(max(1, min(12, (os.cpu_count() or 2) - 4))) as pool:
        drawn = sum(pool.map(scene, [("train", n) for n in range(COUNT)], chunksize=20))
        list(pool.map(scene, [("val", n) for n in range(CHECKS)], chunksize=20))
    (SCENES / "data.yaml").write_text(f"path: {SCENES.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: license_plate\n")
    print(COUNT, "scenes with", drawn, "plates", flush=True)
    start = time.perf_counter()
    run = YOLO(str(ROOT / "weights/yolo11n.pt")).train(data=str(SCENES / "data.yaml"), imgsz=SIZE, epochs=EPOCHS, batch=12, seed=SEED, workers=4,
                                                      project=str(ROOT / "runs/world"), name="detector", exist_ok=True, plots=False, verbose=False)
    OUT.mkdir(parents=True, exist_ok=True)
    save_clean(Path(run.save_dir) / "weights/best.pt", OUT / "detector.pt")
    shutil.copy2(Path(run.save_dir) / "results.csv", OUT / "detector_training.csv")
    (OUT / "detector_settings.json").write_text(json.dumps(dict(start="yolo11n.pt", kaggle_photos=len(list((KAGGLE / "images/train").iterdir())), scenes=COUNT, drawn_plates=drawn,
                                                               size=SIZE, epochs=EPOCHS, seed=SEED, minutes=round((time.perf_counter() - start) / 60, 1)), indent=2))


if __name__ == "__main__":
    main()
