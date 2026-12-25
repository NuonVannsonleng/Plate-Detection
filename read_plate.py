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
from reader import crop_plate, decode, describe, load_reader, probabilities   # noqa: E402

DETECTOR, READER = ROOT / "outputs/world/detector.pt", ROOT / "outputs/reader"
SETTINGS = json.loads((ROOT / "outputs/world/locked_settings.json").read_text())
SIZE, THRESHOLD, VIDEO_SIZE = SETTINGS["size"], SETTINGS["threshold"], SETTINGS["video_size"]
DARK, MINT, WHITE = (40, 29, 10), (194, 251, 59), (250, 250, 248)
FACES = Path("C:/Windows/Fonts")                                # OpenCV cannot write Korean, Japanese or Chinese
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_models():
    from ultralytics import YOLO
    return YOLO(str(DETECTOR)), load_reader(READER, DEVICE)


def find(detector, image, size=SIZE):
    """Boxes as (left, top, right, bottom, confidence)."""
    r = detector.predict(image, imgsz=size, conf=THRESHOLD, iou=0.7, rect=False, device=0 if DEVICE == "cuda" else "cpu", verbose=False)[0].boxes
    boxes = [(*b, c) for b, c in zip(r.xyxy.tolist(), r.conf.tolist())]
    kept = []                                                  # one plate, one box: drop a box that mostly lies inside a better one
    for b in sorted(boxes, key=lambda b: -b[4]):
        if all(inside(b, k) < .6 for k in kept):
            kept.append(b)
    return kept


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
    boxes = find(models[0], image)
    if not boxes:
        return []
    answers = probabilities(models[1], [crop_plate(image, b) for b in boxes], DEVICE)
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


def follow(models, path, patience=15):
    """Detect and read every frame, and link boxes of the same plate over time.

    Every frame of a plate votes: its log-probabilities are added up, and wide, sure boxes count more.
    Frames the reader can read well count more, so blurred ones do not drown the sharp ones.
    Boxes seen in fewer than 5 frames are dropped.
    """
    tracks, per_frame = [], []
    for n, frame in enumerate(frames_of(path)):
        boxes, now = find(models[0], frame, VIDEO_SIZE), []
        answers = list(zip(*probabilities(models[1], [crop_plate(frame, b) for b in boxes], DEVICE))) if boxes else []
        free = [t for t in tracks if n - t["last"] <= patience]
        for box, answer in zip(boxes, answers):
            track = max(free, key=lambda t: iou(t["box"], box), default=None)
            if track is None or iou(track["box"], box) < .2:
                track = dict(id=len(tracks), votes=[0, 0, 0], weight=0.0, frames=0, first=n)
                tracks.append(track)
            else:
                free.remove(track)
            one = decode(*answer)
            weight = box[4] * min(box[2] - box[0], 200) ** 2 * (one["number_conf"] + .02) ** 2
            track["votes"] = [v + weight * a for v, a in zip(track["votes"], answer)]
            track["weight"] += weight; track["frames"] += 1
            track.update(box=box, last=n)
            now.append((track["id"], box, one))
        per_frame.append(now)
    for t in tracks:
        t["reading"] = decode(*[v / t["weight"] for v in t["votes"]])
    return [[q for q in now if tracks[q[0]]["frames"] >= 5] for now in per_frame], tracks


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
        for t in (t for t in tracks if t["frames"] >= 5):
            print(" | ".join(describe(t["reading"])), f"| seen in {t['frames']} frames, from frame {t['first']}")
    print("Saved", target.name)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
