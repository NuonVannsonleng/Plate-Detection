"""Test on real photos that were never used for training.

    python world/test.py

world/test_plates.csv has the true text of every test plate, the photo it is on, and who took the photo.
"""
import json
import re
import sys
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "world"))
import read_plate as R                                             # noqa: E402
from reader import partial, read_plates                # noqa: E402

PHOTOS = ROOT / "data/test_photos"


def truth():
    return pd.read_csv(ROOT / "world/test_plates.csv", dtype={"number": str}, keep_default_na=False)


def compare(reader, device):
    """Read every test plate from its labelled box, so only the reading is tested."""
    t = truth()
    got = [read_plates(reader, cv2.imread(str(PHOTOS / p.photo)), [(p.x0, p.y0, p.x1, p.y1)], device)[0] for p in t.itertuples()]
    parts = ["" if g["number_conf"] >= .5 else partial(g) for g in got]
    got = pd.DataFrame(got).drop(columns="each").add_prefix("read_").assign(shown_in_part=parts)
    return pd.concat([t[["photo", "country", "region", "number"]], got], axis=1)


def fits(shown, number):
    """True if every character that is shown is right. A question mark fits anything. Digits alone are the end of a Japanese number."""
    shown = re.sub(r"[\s·・-]", "", shown)
    if shown.isdigit() and len(shown) < len(number) and any("\u3040" <= c <= "\u309f" for c in number):
        return number.endswith(shown)
    return len(shown) == len(number) and all(a in ("?", b) for a, b in zip(shown, number))


def summary(t):
    """Right answers by country."""
    out = {}
    for name, g in [*t.groupby("country", sort=False), ("All four", t)]:
        placed = g[g["region"] != ""]
        right, shown = g["number"] == g["read_number"], (g["read_number_conf"] >= .5) & (g["read_country"] != "")
        out[name] = {"plates": len(g), "whole number right": int(right.sum()), "country right": int((g["country"] == g["read_country"]).sum()),
                     "plates with a region": len(placed), "region right": int((placed["region"] == placed["read_region"]).sum()),
                     "shown on screen": int(shown.sum()), "shown and right": int((shown & right).sum()),
                     "shown in part": int((g["shown_in_part"] != "").sum()), "in part, all of it right": sum(fits(a, b) for a, b in zip(g["shown_in_part"], g["number"]) if a)}
    return pd.DataFrame(out).T


def find_and_read(models):
    """The whole chain on the full photos: how many test plates are found, and found and read right."""
    rows = []
    for photo, plates in truth().groupby("photo", sort=False):
        found = R.read_photo(models, cv2.imread(str(PHOTOS / photo)))
        for p in plates.itertuples():
            best = max(found, key=lambda q: R.iou(q[0], (p.x0, p.y0, p.x1, p.y1)), default=None)
            ok = best is not None and R.iou(best[0], (p.x0, p.y0, p.x1, p.y1)) >= .5
            rows.append(dict(photo=photo, country=p.country, found=ok, found_and_right=ok and best[1]["number"] == p.number, boxes_in_photo=len(found)))
    return pd.DataFrame(rows)


def check_frames(find):
    """Count how many of the plates that a person can see in 20 video frames are found, and how many boxes are not plates.

    world/video_frames.csv lists every plate at least 14 pixels wide. Marks of the kind "unsure" are not counted.
    """
    t, rows = pd.read_csv(ROOT / "world/video_frames.csv"), []
    for (clip, n), marks in t.groupby(["clip", "frame"], sort=False):
        video = cv2.VideoCapture(str(ROOT / f"data/video/part_{clip}.mp4"))
        video.set(cv2.CAP_PROP_POS_FRAMES, n)
        found = find(video.read()[1])
        plates = [q[:4] for q in marks.loc[marks["kind"] == "plate", ["x0", "y0", "x1", "y1"]].itertuples(index=False)]
        unsure = [q[:4] for q in marks.loc[marks["kind"] != "plate", ["x0", "y0", "x1", "y1"]].itertuples(index=False)]
        hit = {k for k, p in enumerate(plates) if any(R.iou(b, p) >= .3 for b in found)}
        wrong = sum(not any(R.iou(b, p) >= .3 for p in plates) and not any(R.inside(b, u) > .3 for u in unsure) for b in found)
        rows.append(dict(clip=clip, frame=n, plates=len(plates), found=len(hit), not_a_plate=wrong))
    return pd.DataFrame(rows)


def check_video():
    """Compare the plates we could read by eye in the clips with the numbers that the video shows."""
    wanted = pd.read_csv(ROOT / "world/video_truth.csv", dtype=str)
    log = pd.DataFrame(json.loads((ROOT / "outputs/world/video_readings.json").read_text(encoding="utf-8")))
    log = log[(log["read"] != "not readable") & (log["place"] != "country unknown")].copy()
    log["plain"] = log["read"].str.replace(r"[\s·・-]", "", regex=True)

    def differences(a, b):                                       # how many characters must change to turn a into b
        row = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            row, old = [i], row
            for j, y in enumerate(b, 1):
                row.append(min(old[j] + 1, row[-1] + 1, old[j - 1] + (.01 if x == "?" else x != y)))
        return row[-1]
    rows = []
    for t in wanted.itertuples():
        texts = [(p[-len(t.number):], r) for p, r in log.loc[log["clip"] == t.clip, ["plain", "read"]].itertuples(index=False)]
        # only the large digits of a Japanese plate are shown: right, but in part
        d, shown = min(((.01 if p.isdigit() and p != t.number and fits(p, t.number) else differences(p, t.number), r) for p, r in texts), default=(99, ""))
        near = d <= len(t.number) // 2                           # more different than that: it is another plate
        rows.append(dict(clip=t.clip, number=t.number, visible=t.visible, shown=shown if near else "", result="right" if d == 0 else "right in part" if d < .5 else "wrong" if near else "not shown"))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    models = R.load_models()
    t = compare(models[1], R.DEVICE)
    chain = find_and_read(models)
    t.to_csv(ROOT / "outputs/reader/test_readings.csv", index=False, encoding="utf-8")
    s = summary(t)
    s["found by YOLO"] = [*(int(chain.loc[chain["country"] == c, "found"].sum()) for c in s.index[:-1]), int(chain["found"].sum())]
    s["found and read right"] = [*(int(chain.loc[chain["country"] == c, "found_and_right"].sum()) for c in s.index[:-1]), int(chain["found_and_right"].sum())]
    (ROOT / "outputs/reader/test_metrics.json").write_text(json.dumps(s.to_dict("index"), indent=1), encoding="utf-8")
    print(s.T.to_string())
    print(t.loc[(t["number"] != t["read_number"]) | ((t["region"] != "") & (t["region"] != t["read_region"])),
                ["photo", "number", "read_number", "read_number_conf", "region", "read_region", "read_country"]].round(2).to_string())
