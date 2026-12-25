"""Test on real photos that were never used for training.

    python world/test.py

world/test_plates.csv has the true text of every test plate, the photo it is on, and who took the photo.
"""
import json
import sys
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "world"))
import read_plate as R                                             # noqa: E402
from reader import read_plates                         # noqa: E402

PHOTOS = ROOT / "data/test_photos"


def truth():
    return pd.read_csv(ROOT / "world/test_plates.csv", dtype={"number": str}, keep_default_na=False)


def compare(reader, device):
    """Read every test plate from its labelled box, so only the reading is tested."""
    t = truth()
    got = [read_plates(reader, cv2.imread(str(PHOTOS / p.photo)), [(p.x0, p.y0, p.x1, p.y1)], device)[0] for p in t.itertuples()]
    got = pd.DataFrame(got).add_prefix("read_")
    return pd.concat([t[["photo", "country", "region", "number"]], got], axis=1)


def summary(t):
    """Right answers by country."""
    out = {}
    for name, g in [*t.groupby("country", sort=False), ("All four", t)]:
        placed = g[g["region"] != ""]
        right, shown = g["number"] == g["read_number"], (g["read_number_conf"] >= .5) & (g["read_country"] != "")
        out[name] = {"plates": len(g), "whole number right": int(right.sum()), "country right": int((g["country"] == g["read_country"]).sum()),
                     "plates with a region": len(placed), "region right": int((placed["region"] == placed["read_region"]).sum()),
                     "shown on screen": int(shown.sum()), "shown and right": int((shown & right).sum())}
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
                row.append(min(old[j] + 1, row[-1] + 1, old[j - 1] + (x != y)))
        return row[-1]
    rows = []
    for t in wanted.itertuples():
        texts = [(p[-len(t.number):], r) for p, r in log.loc[log["clip"] == t.clip, ["plain", "read"]].itertuples(index=False)]
        d, shown = min(((differences(p, t.number), r) for p, r in texts), default=(99, ""))
        near = d <= len(t.number) // 2                           # more different than that: it is another plate
        rows.append(dict(clip=t.clip, number=t.number, visible=t.visible, shown=shown if near else "", result="right" if d == 0 else "wrong" if near else "not shown"))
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
