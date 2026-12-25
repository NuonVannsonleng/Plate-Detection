"""Download the test photos and the source clips from Wikimedia Commons, one at a time.

    python world/get_media.py            photos and clips
    python world/get_media.py photos     only the test photos (about 17 MB)

The site limits how fast files can be downloaded. The script waits when it is told to, which can take 10 minutes or more.
"""
import csv
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AGENT = {"User-Agent": "PlateResearchBot/1.0 (student project)"}


def link(title, width=None):
    """The address of a file on Commons. A width asks for a smaller copy of a photo."""
    ask = dict(action="query", format="json", titles="File:" + title, prop="imageinfo", iiprop="url|size")
    if width:
        ask["iiurlwidth"] = width
    with urllib.request.urlopen(urllib.request.Request("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(ask), headers=AGENT), timeout=30) as r:
        info = next(iter(json.load(r)["query"]["pages"].values()))["imageinfo"][0]
    return info.get("thumburl") or info["url"]


def get(title, target, width=None):
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(link(title, width), headers=AGENT), timeout=60) as r, open(target.with_suffix(".part"), "wb") as out:
                while block := r.read(1 << 20):
                    out.write(block)
            target.with_suffix(".part").replace(target)
            print("saved", target.name, flush=True)
            return time.sleep(1)
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            wait = int(e.headers.get("Retry-After") or 30)
            print(f"The site asks us to wait {wait} seconds.", flush=True)
            time.sleep(wait + 1)
    raise SystemExit(f"Could not download {title}. Please try again later.")


if __name__ == "__main__":
    with open(ROOT / "world/test_plates.csv", encoding="utf-8") as f:
        for photo, title in dict((row["photo"], row["title"]) for row in csv.DictReader(f)).items():
            get(title, ROOT / "data/test_photos" / photo, 1280)
    if sys.argv[1:] != ["photos"]:
        for clip in json.loads((ROOT / "world/clips.json").read_text(encoding="utf-8")):
            get(clip["title"], ROOT / "data/video" / clip["file"])
