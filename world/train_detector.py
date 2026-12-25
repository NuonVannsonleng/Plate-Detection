"""Teach the plate finder what plates of the four countries look like.

    python world/train_detector.py

Training pictures: the Kaggle training photos, plus scenes made from those same photos with drawn plates in them.
Validation: the Kaggle validation photos, which are never used for scenes.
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

import compose
import plates

ROOT = Path(__file__).resolve().parent.parent
KAGGLE, SCENES, OUT = ROOT / "data/processed/base", ROOT / "data/processed/world", ROOT / "outputs/world"
COUNT, SEED, SIZE, EPOCHS = 1600, 42, 640, 20


@lru_cache(maxsize=60)
def photo(n):
    file = sorted((KAGGLE / "images/train").iterdir())[n]
    img = cv2.imread(str(file)); h, w = img.shape[:2]
    boxes = []
    for line in (KAGGLE / "labels/train" / f"{file.stem}.txt").read_text().splitlines():
        _, x, y, a, b = map(float, line.split())
        boxes.append(((x - a / 2) * w, (y - b / 2) * h, (x + a / 2) * w, (y + b / 2) * h))
    return img, boxes


def scene(n):
    """One training scene: the plates of a photo are replaced by drawn ones, and a few more are added."""
    cv2.setNumThreads(1)
    r = random.Random(SEED * 100_000 + n)
    img, boxes = photo(r.randrange(len(list((KAGGLE / "images/train").iterdir()))))
    s = 900 / max(img.shape[:2])                             # drawn plates need some room to stay sharp
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    done = []
    for box in boxes:
        box = tuple(v * s for v in box)
        img, true, _ = compose.swap(img, box, r.choice(list(plates.DRAW)), r)
        done.append(true or box)
    for _ in range(r.choice([0, 1, 1, 2, 3])):
        img, true, _ = compose.scatter(img, r.choice(list(plates.DRAW)), r, done)
        if true:
            done.append(true)
    img = compose.camera(img, r)
    H, W = img.shape[:2]
    if r.random() < .35:                                     # a smaller copy on grey: plates far away
        k = r.uniform(.45, .8)
        small = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        img = img * 0 + 114
        x, y = r.randrange(W - small.shape[1] + 1), r.randrange(H - small.shape[0] + 1)
        img[y:y + small.shape[0], x:x + small.shape[1]] = small
        done = [(a * k + x, b * k + y, c * k + x, d * k + y) for a, b, c, d in done]
    cv2.imwrite(str(SCENES / "images/train" / f"scene_{n:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    lines = [f"0 {(a + c) / 2 / W:.6f} {(b + d) / 2 / H:.6f} {(c - a) / W:.6f} {(d - b) / H:.6f}" for a, b, c, d in
             ((max(0, a), max(0, b), min(W, c), min(H, d)) for a, b, c, d in done) if c - a > 4 and d - b > 3]
    (SCENES / "labels/train" / f"scene_{n:05d}.txt").write_text("\n".join(lines) + "\n")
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
        drawn = sum(pool.map(scene, range(COUNT), chunksize=20))
    (SCENES / "data.yaml").write_text(f"path: {SCENES.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: license_plate\n")
    print(COUNT, "scenes with", drawn, "plates", flush=True)
    start = time.perf_counter()
    run = YOLO(str(ROOT / "weights/yolo11n.pt")).train(data=str(SCENES / "data.yaml"), imgsz=SIZE, epochs=EPOCHS, batch=16, seed=SEED, workers=4,
                                                      project=str(ROOT / "runs/world"), name="detector", exist_ok=True, plots=False, verbose=False)
    OUT.mkdir(parents=True, exist_ok=True)
    save_clean(Path(run.save_dir) / "weights/best.pt", OUT / "detector.pt")
    shutil.copy2(Path(run.save_dir) / "results.csv", OUT / "detector_training.csv")
    (OUT / "detector_settings.json").write_text(json.dumps(dict(start="yolo11n.pt", kaggle_photos=len(list((KAGGLE / "images/train").iterdir())), scenes=COUNT, drawn_plates=drawn,
                                                               size=SIZE, epochs=EPOCHS, seed=SEED, minutes=round((time.perf_counter() - start) / 60, 1)), indent=2))


if __name__ == "__main__":
    main()
