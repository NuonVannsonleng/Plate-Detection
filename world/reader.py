"""Our own plate reader: a small network, built from scratch, that reads one cropped plate.

It answers three questions at once: which characters, which office, region or state, and which country.
It was not started from any pre-trained weights.
"""
from itertools import product
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from plates import CHINA, CHINA_END, HANGUL, JAPAN, KANA, KOREA, STATES

WIDTH, HEIGHT, SLOTS = 192, 96, 9                   # crop size and longest plate text
DIGITS, LETTERS = "0123456789", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHARS = DIGITS + LETTERS + "".join(HANGUL) + "".join(KANA) + "".join(CHINA) + "".join(CHINA_END)   # 0 is reserved for "empty slot"
COUNTRIES = ["Japan", "South Korea", "China", "United States", ""]                                  # "" is any other country
REGIONS = [""] + list(JAPAN.values()) + [f"{v} " for v in KOREA.values()] + list(STATES)            # a space keeps Korean names apart from Japanese ones
OF_COUNTRY = {"Japan": range(1, 1 + len(JAPAN)), "South Korea": range(1 + len(JAPAN), 1 + len(JAPAN) + len(KOREA)),
              "United States": range(1 + len(JAPAN) + len(KOREA), len(REGIONS))}
OFFICE = {v: k for k, v in JAPAN.items()}


class Block(nn.Module):
    """Two 3x3 convolutions with a shortcut around them."""
    def __init__(self, a, b, stride=1):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU(),
                                  nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b))
        self.skip = nn.Identity() if a == b and stride == 1 else nn.Sequential(nn.Conv2d(a, b, 1, stride, bias=False), nn.BatchNorm2d(b))

    def forward(self, x):
        return nn.functional.silu(self.body(x) + self.skip(x))


class PlateReader(nn.Module):
    """Convolutions find the strokes. Then 11 learned questions look at the picture: 9 characters, region and country."""
    def __init__(self, dim=192):
        super().__init__()
        self.features = nn.Sequential(Block(3, 32, 2), Block(32, 64, 2), Block(64, 128, 1),
                                      Block(128, 128, 2), Block(128, dim, 1), Block(dim, dim, 1))
        self.places = nn.Parameter(torch.randn(1, (HEIGHT // 8) * (WIDTH // 8), dim) * .02)
        self.questions = nn.Parameter(torch.randn(1, SLOTS + 2, dim) * .02)
        layer = nn.TransformerDecoderLayer(dim, 6, dim * 2, dropout=.1, batch_first=True, norm_first=True)
        self.look = nn.TransformerDecoder(layer, 2)
        self.norm = nn.LayerNorm(dim)
        self.chars, self.region, self.country = nn.Linear(dim, len(CHARS) + 1), nn.Linear(dim, len(REGIONS)), nn.Linear(dim, len(COUNTRIES))

    def forward(self, x):
        seen = self.features(x).flatten(2).transpose(1, 2) + self.places
        out = self.norm(self.look(self.questions.expand(len(x), -1, -1), seen))
        return self.chars(out[:, :SLOTS]), self.region(out[:, SLOTS]), self.country(out[:, SLOTS + 1])


def encode(text):
    codes = [CHARS.index(c) + 1 for c in text[:SLOTS]]
    return codes + [0] * (SLOTS - len(codes))


def crop_plate(image, box, margin=.05):
    """Cut a detector box out of a picture with a small margin, resized for the reader."""
    H, W = image.shape[:2]
    x0, y0, x1, y1 = box[:4]                       # a fifth value, the confidence, is allowed
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    x0, y0, x1, y1 = [int(round(v)) for v in (max(0, x0 - mx), max(0, y0 - my), min(W, x1 + mx), min(H, y1 + my))]
    part = image[y0:max(y1, y0 + 2), x0:max(x1, x0 + 2)]
    # first shrink the sides that are too long, smoothly, then enlarge the rest
    part = cv2.resize(part, (min(part.shape[1], WIDTH), min(part.shape[0], HEIGHT)), interpolation=cv2.INTER_AREA)
    return cv2.resize(part, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)


def to_tensor(crops, device):
    x = torch.from_numpy(np.ascontiguousarray(np.stack(crops))).to(device)
    return x.permute(0, 3, 1, 2).float() / 127.5 - 1


def load_reader(folder, device="cpu"):
    model = PlateReader()
    model.load_state_dict(torch.load(Path(folder) / "plate_reader.pt", map_location=device, weights_only=True))
    return model.to(device).eval()


@torch.no_grad()
def probabilities(model, crops, device="cpu"):
    """Raw log-probabilities for characters, region and country. They can be added up over video frames."""
    return [t.float().log_softmax(-1).cpu().numpy() for t in model(to_tensor(crops, device))]


def _patterns(country):
    """Every shape a number of this country can have. D digit, L letter, X either, K kana, H hangul, P province, E ending.

    Chinese plates do not use the letters I and O, because they look like 1 and 0. C is a letter and N a letter or digit there.
    """
    if country == "Japan":
        return ["D" * a + "K" + "D" * b for a, b in product((3, 2, 1), (4, 3, 2, 1))]
    if country == "South Korea":
        return ["DDHDDDD", "DDDHDDDD"]
    if country == "China":
        return ["PCNNNNN", "PCNNNNE", "PCCNDDDD", "PCDDDDDC"]
    return ["X" * n for n in range(2, 9)]


GROUPS = {"C": LETTERS.replace("I", "").replace("O", ""), "N": DIGITS + LETTERS.replace("I", "").replace("O", ""), "D": DIGITS, "L": LETTERS, "X": DIGITS + LETTERS, "K": "".join(KANA), "H": "".join(HANGUL), "P": "".join(CHINA), "E": "".join(CHINA_END)}
ALLOWED = {}
for _country in COUNTRIES:
    ALLOWED[_country] = []
    for _p in _patterns(_country):
        _m = np.zeros((SLOTS, len(CHARS) + 1), bool)
        for _slot, _g in enumerate(_p.ljust(SLOTS, "_")):
            _m[_slot, [0] if _g == "_" else [CHARS.index(c) + 1 for c in GROUPS[_g]]] = True
        ALLOWED[_country].append(_m)


def decode(chars, region, country):
    """Turn the log-probabilities of one plate into text that fits the format of its country.

    The confidence is that of the weakest character, before the format rule, so the rule cannot make a guess look sure.
    """
    k = int(country.argmax())
    name = COUNTRIES[k]
    limited = max((np.where(m, chars, -40.0) for m in ALLOWED[name]), key=lambda o: o.max(-1).sum())
    best = limited.argmax(-1)
    number = "".join(CHARS[i - 1] for i in best if i)
    sure = float(np.exp(chars[np.arange(SLOTS), best]).min())
    place, place_sure = "", 1.0
    if name == "China":
        place = CHINA.get(number[:1], "")
        place_sure = float(np.exp(chars[0, best[0]]))
    elif name:
        own = [0, *OF_COUNTRY[name]]
        r = own[int(region[own].argmax())]
        place, place_sure = REGIONS[r].strip(), float(np.exp(region[r]))
    return dict(number=number, number_conf=sure, region=place, region_conf=place_sure, country=name, country_conf=float(np.exp(country[k])))


def read_plates(model, image, boxes, device="cpu"):
    """Read every box of one picture."""
    if not len(boxes):
        return []
    return [decode(*p) for p in zip(*probabilities(model, [crop_plate(image, b) for b in boxes], device))]


def pretty(reading):
    """The number the way it is written on the plate."""
    n, country = reading["number"], reading["country"]
    if country == "Japan":
        i = next((i for i, c in enumerate(n) if c in KANA), len(n) - 1)
        serial = n[i + 1:]
        return f"{n[:i]} {n[i:i + 1]} {serial[:2]}-{serial[2:]}" if len(serial) == 4 else f"{n[:i]} {n[i:i + 1]} {serial}"
    if country == "South Korea":
        return f"{n[:-4]} {n[-4:]}"
    return f"{n[:2]}\u00b7{n[2:]}" if country == "China" else n


def describe(reading, min_number=.5, min_region=.5):
    """Two short lines for the screen. Anything the reader is unsure about is left out."""
    number = pretty(reading) if reading["number"] and reading["number_conf"] >= min_number else "not readable"
    place = reading["region"] if reading["region_conf"] >= min_region else ""
    return number, ", ".join(v for v in (place, reading["country"] or "country unknown") if v)
