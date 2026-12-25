"""Make the demo video: street clips from four countries in one video, with every plate we could read.

    python world/demo.py

The source clips go in data/video. Where to get them, and who made them, is in world/clips.json.
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import read_plate as R            # noqa: E402
from reader import describe       # noqa: E402

OUT = ROOT / "My_World_Plate_Demo.mp4"
CLIPS = json.loads((ROOT / "world/clips.json").read_text(encoding="utf-8"))
FF = imageio_ffmpeg.get_ffmpeg_exe()
FPS, WIDE, HIGH, LEFT, TOP = 30, 1376, 774, 32, 150
GREY, AMBER, PANEL = (200, 200, 195), (70, 200, 255), LEFT + WIDE + 32


def cut(clip):
    """The part of a clip that we show, at 30 frames per second."""
    target = ROOT / "data/video" / f"part_{clip['name']}.mp4"
    source, unfinished = ROOT / "data/video" / clip["file"], target.with_name("unfinished.mp4")
    if not target.exists() or target.stat().st_mtime < (ROOT / "world/clips.json").stat().st_mtime:
        subprocess.run([FF, "-y", "-loglevel", "error", "-i", str(source), "-ss", str(clip["start"]), "-t", str(clip["seconds"]), "-an",
                        "-vf", ",".join(v for v in (clip.get("crop"), f"fps={FPS}") if v), "-c:v", "libx264", "-preset", "fast", "-crf", "12", "-pix_fmt", "yuv420p", str(unfinished)], check=True)
        unfinished.replace(target)
    return target


def faces(source):
    """The head area of every person in every frame, also taken from the two frames before and after."""
    from ultralytics import YOLO
    model, heads = YOLO(str(ROOT / "weights/yolo11n.pt")), []
    for frame in R.frames_of(source):
        found = model.predict(frame, imgsz=1280, conf=.2, classes=[0], verbose=False)[0].boxes.xyxy.tolist()
        heads.append([(x0 - (x1 - x0) * .05, y0 - (y1 - y0) * .04, x1 + (x1 - x0) * .05, y0 + max((y1 - y0) * .32, min(y1 - y0, (x1 - x0) * .6))) for x0, y0, x1, y1 in found])
    return [sum(heads[max(0, n - 2):n + 3], []) for n in range(len(heads))]


def blur(frame, area):
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = int(max(0, area[0])), int(max(0, area[1])), int(min(W, area[2])), int(min(H, area[3]))
    if x1 - x0 > 2 and y1 - y0 > 2:
        small = cv2.resize(frame[y0:y1, x0:x1], (4, 4), interpolation=cv2.INTER_AREA)
        frame[y0:y1, x0:x1] = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)


def close_up(frame, box):
    H, W = frame.shape[:2]
    mx, my = (box[2] - box[0]) * .08, (box[3] - box[1]) * .1
    x0, y0, x1, y1 = [int(v) for v in (max(0, box[0] - mx), max(0, box[1] - my), min(W, box[2] + mx), min(H, box[3] + my))]
    part = frame[y0:y1, x0:x1]
    s = min(400 / part.shape[1], 130 / part.shape[0])
    return cv2.resize(part, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)


def readable(track):
    return bool(track["reading"]["country"]) and describe(track["reading"])[0] != "not readable"


def page(title, right):
    canvas = np.full((1080, 1920, 3), R.DARK, np.uint8)
    cv2.rectangle(canvas, (32, 40), (40, 100), R.MINT, -1)
    return R.write(canvas, [(title, 60, 86, 46, R.WHITE), (right, 1888 - R.text_width(right, 28), 80, 28, R.MINT)])


def summary(everything):
    """The last page: the clearest plates that were read, by country."""
    canvas = page("PLATES READ IN THIS VIDEO", "FOUR COUNTRIES, ONE READER")
    for n, (country, cards) in enumerate(everything.items()):
        x = 60 + (n % 2) * 930
        y = 175 + (n // 2) * 430
        R.write(canvas, [(country.upper(), x, y, 34, R.MINT)])
        for k, (number, card) in enumerate(sorted(cards.items(), key=lambda c: (c[0].count("?"), -c[1]["quality"]))[:4]):
            a, b = x + (k % 2) * 450, y + 25 + (k // 2) * 185
            p = card["picture"]; s = min(330 / p.shape[1], 100 / p.shape[0]); p = cv2.resize(p, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            canvas[b:b + p.shape[0], a:a + p.shape[1]] = p
            R.write(canvas, [(number, a, b + 138, 30, R.WHITE), (card["place"].split(", ")[0] if "," in card["place"] else "", a, b + 164, 21, GREY)])
    return R.write(canvas, [("YOLO11n finds the plate, our own network reads it. Clips were chosen because plates are readable, so this is not an accuracy score.", 60, 1048, 22, GREY)])


def main():
    models, everything, log = R.load_models(), {}, []
    temporary = OUT.with_name(OUT.stem + "_unfinished.mp4")
    writer = subprocess.Popen([FF, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x1080", "-r", str(FPS), "-i", "-", "-an",
                               "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-pix_fmt", "yuv420p", "-metadata", "comment=" + " | ".join(c["credit"] for c in CLIPS),
                               "-movflags", "+faststart", str(temporary)], stdin=subprocess.PIPE)
    for clip in CLIPS:
        source = cut(clip)
        per_frame, tracks = R.follow(models, source)
        heads, cards = faces(source), everything.setdefault(clip["country"], {})
        for t in tracks:
            if t["keep"]:
                log.append(dict(clip=clip["name"], second=round(t["first"] / FPS, 1), frames=t["frames"], width=round(t["box"][2] - t["box"][0]), read=describe(t["reading"])[0],
                                place=describe(t["reading"])[1], weakest_character=round(t["reading"]["number_conf"], 2)))
                print(log[-1], flush=True)
        for n, (frame, now) in enumerate(zip(R.frames_of(source), per_frame)):
            for head in heads[n]:
                blur(frame, head)
            s = min(WIDE / frame.shape[1], HIGH / frame.shape[0])
            clean = frame.copy()
            frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            for i, box, one in now:
                x0, y0, x1, y1 = [int(round(v * s)) for v in box[:4]]
                if not readable(tracks[i]):                      # found, but not readable
                    cv2.rectangle(frame, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), AMBER, 2)
                    continue
                shown, place = describe(tracks[i]["reading"])
                final = tracks[i]["reading"]["number"]           # the clearest frame: large, and its text agrees with the final one
                same = sum(a == b for a, b in zip(one["number"], final)) / max(len(one["number"]), len(final))
                quality = same ** 4 * box[4] * (box[2] - box[0]) if len(box) == 5 else 0
                if shown not in cards or quality > cards[shown]["quality"]:
                    cards[shown] = dict(picture=close_up(clean, box), quality=quality, place=place)
                cv2.rectangle(frame, (x0, y0), (x1, y1), R.MINT, 3)
                w = int(R.text_width(shown, 30)) + 20
                left, top = min(max(0, x0), frame.shape[1] - w), y0 - 48 if y0 > 50 else y1 + 6
                cv2.rectangle(frame, (left, top), (left + w, top + 42), R.MINT, -1)
                R.write(frame, [(shown, left + 10, top + 32, 30, R.DARK)])
            canvas = page("LICENSE PLATE READER", clip["place"].upper())
            h, w = frame.shape[:2]
            y, x = TOP + (HIGH - h) // 2, LEFT + (WIDE - w) // 2
            canvas[y:y + h, x:x + w] = frame
            words = [(clip["country"].upper(), LEFT, TOP + HIGH + 62, 44, R.WHITE), (clip["credit"], LEFT, TOP + HIGH + 104, 20, GREY),
                     ("Green: read" + (", only the large digits if the small characters are unclear." if clip["country"] == "Japan" else ", a ? is a character the reader is not sure of.") + "  Yellow: found, but not readable." + (f"  Shown at {clip['speed']} speed." if clip.get("slow", 1) > 1 else ""), LEFT, TOP + HIGH + 134, 20, GREY),
                     ("PLATES READ", PANEL, TOP + 28, 28, R.MINT), (f"PLATES IN VIEW: {len(now)}", LEFT + WIDE - 330, TOP + HIGH + 62, 32, AMBER)]
            for k, (shown, card) in enumerate(list(cards.items())[-4:]):
                b = TOP + 52 + k * 215
                p = card["picture"]
                canvas[b:b + p.shape[0], PANEL:PANEL + p.shape[1]] = p
                words += [(shown, PANEL, b + 166, 34, R.WHITE), (card["place"], PANEL, b + 192, 21, R.MINT)]
            data = R.write(canvas, words).tobytes()
            for _ in range(clip.get("slow", 1)):
                writer.stdin.write(data)
    last = summary(everything)
    cv2.imwrite(str(ROOT / "outputs/world/video_summary.jpg"), cv2.resize(last, (1440, 810), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
    last = last.tobytes()
    for _ in range(5 * FPS):
        writer.stdin.write(last)
    writer.stdin.close()
    if writer.wait():
        raise RuntimeError("FFmpeg did not finish the video.")
    temporary.replace(OUT)
    (ROOT / "outputs/world/video_readings.json").write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")
    print("Saved", OUT.name)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
