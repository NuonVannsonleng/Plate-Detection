"""Find license plates from Japan, South Korea, China and the United States in a photo or video, and read them.

    python read_plate.py my_photo.jpg
    python read_plate.py my_video.mp4

The result is saved next to the input as NAME_read.jpg or NAME_read.mp4.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "world"))
from reader import crop_plate, decode, describe, load_reader, probabilities, vote   # noqa: E402

DETECTOR, READER = ROOT / "outputs/world/detector.pt", ROOT / "outputs/reader"
SETTINGS = json.loads((ROOT / "outputs/world/locked_settings.json").read_text())
LOOK, THRESHOLD, CLOSE_THRESHOLD, ALONE_THRESHOLD = SETTINGS["look"], SETTINGS["threshold"], SETTINGS["close_threshold"], SETTINGS["alone_threshold"]
SMALLEST = 14                                                   # narrower boxes are too small to tell a plate from a speck
MARGINS = (.05, .10, .15)                                       # every plate is read three times, with a little more room around it each time
VEHICLES = [2, 3, 5, 7]                                         # car, motorcycle, bus and truck in the COCO list
DARK, MINT, WHITE = (40, 29, 10), (194, 251, 59), (250, 250, 248)
FACES = Path("C:/Windows/Fonts")                                # OpenCV cannot write Korean, Japanese or Chinese
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_models():
    from ultralytics import YOLO
    return YOLO(str(DETECTOR)), load_reader(READER, DEVICE), YOLO(str(ROOT / "weights/yolo11n.pt"))


def _boxes(model, images, size, limit, **more):
    found = model.predict(images, imgsz=size, conf=limit, device=0 if DEVICE == "cuda" else "cpu", verbose=False, **more)
    return [[(*b, c) for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())] for r in found]


def find_vehicles(vehicles, image):
    """The area of every vehicle, with a small margin."""
    H, W = image.shape[:2]
    kept = []
    for q in sorted(_boxes(vehicles, image, LOOK["vehicles"], .12, classes=VEHICLES)[0], key=lambda q: -q[4]):
        if q[2] - q[0] >= 30 and all(iou(q, k) < .7 for k in kept):
            kept.append(q)
    grown = [((q[2] - q[0]) * .06, q) for q in kept]
    return [(int(max(0, q[0] - m)), int(max(0, q[1] - m)), int(min(W, q[2] + m)), int(min(H, q[3] + m))) for m, q in grown]


def find(models, image, street=False):
    """Every plate as (left, top, right, bottom, confidence).

    First look: the whole picture, small for close plates and large for far ones. Second look: every vehicle again,
    enlarged, because the plate of a far car is only a few pixels wide in the whole picture. A plate normally sits on
    a vehicle, but not at its very top, where taxis and buses carry signs. Any other box needs a higher confidence.
    With street=True such a box counts only in the lower half of the picture, because street signs hang high.
    """
    def fits(b, car):
        return _shared(b, car) > .8 * _area(b) and b[2] - b[0] < .6 * (car[2] - car[0]) and (b[1] + b[3]) / 2 > car[1] + .28 * (car[3] - car[1])

    cars = find_vehicles(models[2], image)
    found = []
    for size in LOOK["whole"]:
        for b in _boxes(models[0], image, size, THRESHOLD)[0]:
            alone = ALONE_THRESHOLD["large" if b[2] - b[0] >= .05 * image.shape[1] else "small"]
            if (b[4] >= alone and (not street or b[1] + b[3] > image.shape[0])) or any(fits(b, c) for c in cars):
                found.append(b)
    if cars:
        for car, boxes in zip(cars, _boxes(models[0], [image[c[1]:c[3], c[0]:c[2]] for c in cars], LOOK["close"], CLOSE_THRESHOLD)):
            moved = [(b[0] + car[0], b[1] + car[1], b[2] + car[0], b[3] + car[1], b[4]) for b in boxes]
            found += [b for b in moved if fits(b, car)]
    kept = []                                                  # one plate, one box
    for b in sorted(found, key=lambda b: -b[4]):
        if b[2] - b[0] >= SMALLEST and .8 < (b[2] - b[0]) / max(1, b[3] - b[1]) < 8 and all(inside(b, k) < .5 for k in kept):
            kept.append(b)
    return kept


def read_boxes(reader, image, boxes):
    """What the reader sees in every box, averaged over three cut-outs of slightly different size."""
    seen = [probabilities(reader, [crop_plate(image, b, m) for b in boxes], DEVICE) for m in MARGINS]
    return [np.mean(parts, axis=0) for parts in zip(*seen)]


def _shared(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _area(a):
    return max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))


def inside(a, b):
    return _shared(a, b) / min(_area(a), _area(b))


def iou(a, b):
    s = _shared(a, b)
    return s / (_area(a) + _area(b) - s)


def _face(char, size):
    """A font that has this character."""
    code = ord(char)
    name = "malgunbd.ttf" if 0xAC00 <= code <= 0xD7A3 else "YuGothB.ttc" if 0x3040 <= code <= 0x30FF else "msyhbd.ttc" if code >= 0x4E00 else "arialbd.ttf"
    return ImageFont.truetype(str(FACES / name), size)


def text_width(text, size):
    return sum(_face(c, size).getlength(c) for c in text)


def write(image, items):
    """Write (text, left, baseline, size, colour) items on a picture, in any of the scripts."""
    for text, x, y, size, colour in items:
        w, top = int(text_width(text, size)) + 6, int(y - size * 1.1)
        x0, y0, x1, y1 = max(0, int(x)), max(0, top), min(image.shape[1], int(x) + w), min(image.shape[0], int(y + size * .4))
        if x1 <= x0 or y1 <= y0:
            continue
        part = Image.fromarray(image[y0:y1, x0:x1])
        d, pen = ImageDraw.Draw(part), x - x0
        for c in text:
            f = _face(c, size)
            d.text((pen, y - y0), c, colour, font=f, anchor="ls")
            pen += f.getlength(c)
        image[y0:y1, x0:x1] = np.asarray(part)
    return image


def draw(image, box, reading):
    """Outline the plate and write its number and place above it."""
    H, W = image.shape[:2]
    s = max(.5, W / 1920)
    x0, y0, x1, y1 = [int(round(v)) for v in box[:4]]
    number, place = describe(reading)
    cv2.rectangle(image, (x0, y0), (x1, y1), MINT, max(2, round(3 * s)))
    big, small = round(32 * s), round(21 * s)
    w, h = int(max(text_width(number, big), text_width(place, small)) + 24 * s), int(74 * s)
    left = min(max(0, x0), max(0, W - w))
    top = y0 - h - int(6 * s) if y0 - h - int(6 * s) > 0 else min(H - h, y1 + int(6 * s))
    cv2.rectangle(image, (left, top), (left + w, top + h), MINT, -1)
    return write(image, [(number, left + 11 * s, top + 34 * s, big, DARK), (place, left + 11 * s, top + 61 * s, small, DARK)])


def read_photo(models, image):
    boxes = find(models, image)
    if not boxes:
        return []
    answers = read_boxes(models[1], image, boxes)
    return [(b, decode(*p)) for b, p in zip(boxes, zip(*answers))]


def frames_of(path):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open {path}")
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        yield frame
    capture.release()


def _same(a, b):
    """How likely two boxes in nearby frames are the same plate: above 0 if they are close and of similar size."""
    wide, away = max(a[2] - a[0], b[2] - b[0]), np.hypot(a[0] + a[2] - b[0] - b[2], a[1] + a[3] - b[1] - b[3]) / 2
    return iou(a, b) + 1 - away / wide if away < wide and _area(a) / _area(b) < 2.5 and _area(b) / _area(a) < 2.5 else 0


def fill_gaps(per_frame, tracks):
    """If a plate is missed for a few frames, draw it where it must have been, between the frames before and after."""
    seen = {}
    for n, now in enumerate(per_frame):
        for i, box, one in now:
            if i in seen and n - seen[i][0] > 1:
                m, old, _ = seen[i]
                for k in range(m + 1, n):
                    part = (k - m) / (n - m)
                    per_frame[k].append((i, tuple(p + (q - p) * part for p, q in zip(old, box)), one))
            seen[i] = (n, box, one)
    return per_frame


def follow(models, path, patience=15):
    """Detect and read every frame, and link boxes of the same plate over time.

    Every frame of a plate votes, and wide, sure boxes count more (see vote in world/reader.py).
    Frames the reader can read well count more, so blurred ones do not drown the sharp ones.
    Boxes seen in fewer than 5 frames, or with an average confidence under 0.60, are dropped. Short gaps are filled.
    A text without any digit, such as ONE WAY, is not shown as a plate number.
    """
    tracks, per_frame = [], []
    for n, frame in enumerate(frames_of(path)):
        boxes, now = find(models, frame, street=True), []
        answers = list(zip(*read_boxes(models[1], frame, boxes))) if boxes else []
        free = [t for t in tracks if n - t["last"] <= patience]
        for box, answer in zip(boxes, answers):
            track = max(free, key=lambda t: _same(t["box"], box), default=None)
            if track is None or _same(track["box"], box) <= 0:
                track = dict(id=len(tracks), votes=[], weights=[], sure=0.0, frames=0, first=n)
                tracks.append(track)
            else:
                free.remove(track)
            one = decode(*answer)
            weight = box[4] * min(box[2] - box[0], 200) ** 2 * (one["number_conf"] + .02) ** 2
            track["votes"].append(answer); track["weights"].append(weight)
            track["frames"] += 1; track["sure"] += box[4]
            track.update(box=box, last=n)
            now.append((track["id"], box, one))
        per_frame.append(now)
    for t in tracks:
        t["reading"] = vote(t.pop("votes"), t.pop("weights"))
        t["keep"] = t["frames"] >= 5 and t["sure"] / t["frames"] >= .6
        if not any(c.isdigit() for c in t["reading"]["number"]):
            t["reading"].update(number="", number_conf=0.0, each=[])
    return fill_gaps([[q for q in now if tracks[q[0]]["keep"]] for now in per_frame], tracks), tracks


def write_video(source, target, per_frame, tracks, finish=None, metadata=()):
    """Draw the voted reading of every plate and save an H.264 video without sound."""
    import imageio_ffmpeg
    capture = cv2.VideoCapture(str(source))
    fps, w, h = capture.get(cv2.CAP_PROP_FPS), int(capture.get(3)), int(capture.get(4))
    capture.release()
    unfinished = Path(target).with_name(Path(target).stem + "_unfinished.mp4")
    writer = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                               "-r", str(fps), "-i", "-", "-an", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                               "-pix_fmt", "yuv420p", *metadata, "-movflags", "+faststart", str(unfinished)], stdin=subprocess.PIPE)
    for n, (frame, now) in enumerate(zip(frames_of(source), per_frame)):
        for i, box, _ in now:
            draw(frame, box, tracks[i]["reading"])
        writer.stdin.write((finish(frame, n, len(now)) if finish else frame).tobytes())
    writer.stdin.close()
    if writer.wait():
        raise RuntimeError("FFmpeg did not finish the video.")
    os.replace(unfinished, target)


def main(path):
    path, models = Path(path), load_models()
    if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        found = read_photo(models, image)
        for box, reading in found:
            print(" | ".join(describe(reading)), f"| box confidence {box[4]:.2f}, weakest character {reading['number_conf']:.2f}")
            draw(image, box, reading)
        target = path.with_name(path.stem + "_read.jpg")
        cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(target)
        found or print("No plate found.")
    else:
        per_frame, tracks = follow(models, path)
        target = path.with_name(path.stem + "_read.mp4")
        write_video(path, target, per_frame, tracks)
        for t in (t for t in tracks if t["keep"]):
            print(" | ".join(describe(t["reading"])), f"| seen in {t['frames']} frames, from frame {t['first']}")
    print("Saved", target.name)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
