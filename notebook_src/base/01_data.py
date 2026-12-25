# %% [markdown]
# ## 1. Inspect the source files
# We use the **Car License Plate Detection** dataset from Kaggle (`andrewmvd/car-plate-detection`, licence *CC0: Public Domain*). Each photo is a PNG file. Each photo has an XML file in *Pascal VOC* format that lists the plate boxes in pixels.
#
# **Manual download** (only needed if the folders below are missing):
#
# 1. Sign in to Kaggle and open <https://www.kaggle.com/datasets/andrewmvd/car-plate-detection>.
# 2. Click **Download** and save the zip as `data/downloads/car-plate-detection.zip`.
# 3. In a terminal, in the project folder, unpack it:
#
# ```
# python -m zipfile -e data/downloads/car-plate-detection.zip data/raw/car-plate-detection
# ```
#
# You should then have `data/raw/car-plate-detection/images/` and `data/raw/car-plate-detection/annotations/`. The notebook only reads these originals. It never changes them.

# %%
def by_number(path):
    """Sort Cars2 before Cars10."""
    digits = "".join(c for c in path.stem if c.isdigit())
    return int(digits or 0), path.stem

image_files = {p.stem: p for p in sorted((RAW / "images").glob("*"), key=by_number)}
xml_files = {p.stem: p for p in sorted((RAW / "annotations").glob("*.xml"), key=by_number)}
if not image_files or not xml_files:
    raise FileNotFoundError(f"No dataset in {RAW}. Follow the manual download steps above.")

source_record = {
    "name": "Car License Plate Detection",
    "source": "Kaggle: andrewmvd/car-plate-detection",
    "url": "https://www.kaggle.com/datasets/andrewmvd/car-plate-detection",
    "licence": "CC0: Public Domain",
    "raw_image_files": len(image_files),
    "raw_annotation_files": len(xml_files),
}
print("Image files:", len(image_files), "| XML files:", len(xml_files))

# %% [markdown]
# ### Audit every image and XML pair
# A photo and its XML file share the same *stem* (`Cars0.png` and `Cars0.xml`). For each stem we check that:
#
# - both files exist and can be read
# - the size written in the XML matches the real image
# - every object has the class name we expect (this dataset spells it `licence`)
# - every box has a positive size and stays inside the photo
#
# If one check fails, we leave out the whole photo. Keeping it with a missing box would teach the model that a real plate is background.

# %%
RAW_CLASS = "licence"
records, rejected = [], []      # good photos, and one row per problem found

for stem in sorted(image_files.keys() | xml_files.keys(), key=lambda s: by_number(Path(s))):
    if stem not in image_files or stem not in xml_files:
        missing = "image" if stem not in image_files else "XML"
        rejected.append({"file": stem, "problem": f"missing {missing} file"})
        continue

    problems, boxes = [], []
    pixels = cv2.imread(str(image_files[stem]))
    if pixels is None:
        problems.append("unreadable image")
    try:
        root = ET.parse(xml_files[stem]).getroot()
        xml_size = (int(root.findtext("size/width")), int(root.findtext("size/height")))
        for obj in root.iter("object"):
            box = tuple(float(obj.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax"))
            boxes.append((obj.findtext("name"), box))
    except (ET.ParseError, TypeError, ValueError) as error:
        problems.append(f"unreadable XML: {error}")

    if not problems:
        height, width = pixels.shape[:2]
        if xml_size != (width, height):
            problems.append(f"XML size {xml_size} but image is {(width, height)}")
        for name, (x1, y1, x2, y2) in boxes:
            if name != RAW_CLASS:
                problems.append(f"unexpected class: {name}")
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                problems.append(f"invalid box: {(x1, y1, x2, y2)}")

    if problems:
        rejected += [{"file": stem, "problem": p} for p in problems]
    else:
        records.append({"stem": stem, "image": image_files[stem].name, "width": width, "height": height,
                        "boxes": [box for _, box in boxes],
                        "pixel_id": hashlib.md5(pixels.tobytes() + str(pixels.shape).encode()).hexdigest()})

# %% [markdown]
# **Check.** Images and plates are counted separately, because one photo can show several plates.

# %%
print("Photos that passed:", len(records), "| plates in them:", sum(len(r["boxes"]) for r in records))
print("Problems found:    ", len(rejected))
print("Plates per photo:  ", dict(sorted(Counter(len(r["boxes"]) for r in records).items())))

# %% [markdown]
# ### Compare the labels on identical photos
# Some files are exact copies of the same photo, saved under different names and labelled separately. This gives us a free label check. If one copy marks a plate that another copy misses, the second copy has an incomplete label, so we leave it out.
#
# We compare boxes with **IoU** (intersection over union): the shared area divided by the total area of two boxes. 1 means identical and 0 means no overlap.

# %%
def box_iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / (area(a) + area(b) - w * h)

copies = defaultdict(list)
for r in records:
    copies[r["pixel_id"]].append(r)
copy_sets = [c for c in copies.values() if len(c) > 1]

incomplete = {}
for same_photo in copy_sets:
    for r in same_photo:
        for other in same_photo:
            for plate in other["boxes"]:
                if max((box_iou(plate, mine) for mine in r["boxes"]), default=0) < 0.1:
                    incomplete[r["stem"]] = f"incomplete label: identical photo {other['stem']} marks a plate missing here"

rejected += [{"file": stem, "problem": why} for stem, why in incomplete.items()]
records = [r for r in records if r["stem"] not in incomplete]
rejected_table = pd.DataFrame(rejected, columns=["file", "problem"])
rejected_table.to_csv(OUT / "rejected_records.csv", index=False)

print("Different photos:", len(copies), "| photos saved more than once:", len(copy_sets))
print("Photos kept:", len(records), "| plates kept:", sum(len(r["boxes"]) for r in records),
      "| photos left out:", rejected_table["file"].nunique())
with pd.option_context("display.max_colwidth", None):
    display(rejected_table)

# %% [markdown]
# ## 2. Convert every plate box
# YOLO wants one text file per photo and one row per plate: `class center_x center_y width height`. The four box numbers are fractions of the image size, so they stay correct when the photo is resized. Our class ID is always 0.

# %%
def voc_to_yolo(box, w, h):
    """(xmin, ymin, xmax, ymax) in pixels -> (center_x, center_y, width, height) as fractions."""
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h

# %% [markdown]
# **Check with the worked example.** The cover photo is 1536 × 865 pixels and its box runs from (614, 547) to (934, 618). By hand, the width is (934 − 614) / 1536 = 0.20833. We also check every real box.

# %%
example = [round(v, 5) for v in voc_to_yolo((614, 547, 934, 618), 1536, 865)]
assert example == [0.50391, 0.67341, 0.20833, 0.08208], example
print("Worked example passed:", 0, *example)

for r in records:
    r["yolo"] = [voc_to_yolo(box, r["width"], r["height"]) for box in r["boxes"]]
    for cx, cy, bw, bh in r["yolo"]:
        assert bw > 0 and bh > 0, r["stem"]
        assert min(cx - bw / 2, cy - bh / 2) >= -1e-9 and max(cx + bw / 2, cy + bh / 2) <= 1 + 1e-9, r["stem"]
print("All", sum(len(r["yolo"]) for r in records), "converted boxes are inside their photos.")

# %% [markdown]
# ## 3. Keep the splits independent
# If the same car appears in both training and test photos, the test score looks better than it should. This is called **data leakage**. So we first put related photos in one group, then send each whole group to a single split.
#
# We link photos in two ways:
#
# 1. **Perceptual hash.** `imagehash.phash` turns a photo into 64 bits that describe its rough appearance. Similar photos differ in only a few bits. We link two photos when they differ in 10 bits or fewer.
# 2. **Looking by eye.** A hash misses the same car photographed from another side. We looked at a sheet of all the different photos and wrote down pairs that show the same plate number, or the same car in one photo shoot.
#
# **Union-find** then joins the links into groups: if A links to B and B links to C, all three share a group.

# %%
HASH_LIMIT = 10
SAME_CAR = [("Cars7", "Cars17"), ("Cars24", "Cars123"), ("Cars111", "Cars422"), ("Cars155", "Cars227"),
            ("Cars194", "Cars365"), ("Cars294", "Cars427"), ("Cars360", "Cars384")]

hashes = []
for r in records:
    with Image.open(RAW / "images" / r["image"]) as im:
        hashes.append(imagehash.phash(im.convert("RGB")).hash.ravel())
hashes = np.array(hashes)
bits_apart = (hashes[:, None] != hashes[None]).sum(axis=2)

parent = list(range(len(records)))
def find(i):
    while parent[i] != i:
        i = parent[i]
    return i

first, second = np.triu_indices(len(records), k=1)      # every pair once
pair_bits = bits_apart[first, second]
links = [(i, j) for i, j in zip(first[pair_bits <= HASH_LIMIT], second[pair_bits <= HASH_LIMIT])]
position = {r["stem"]: i for i, r in enumerate(records)}
links += [(position[a], position[b]) for a, b in SAME_CAR if a in position and b in position]
for i, j in links:
    a, b = sorted((find(i), find(j)))
    parent[b] = a

for i, r in enumerate(records):
    r["group"] = f"g_{records[find(i)]['stem']}"        # named after its first photo
group_sizes = Counter(r["group"] for r in records)
multi_groups = sum(n > 1 for n in group_sizes.values())
print("Groups:", len(group_sizes), "| groups with more than one photo:", multi_groups,
      "| largest group:", max(group_sizes.values()))
print("Bits apart, most different linked pair:   ", pair_bits[pair_bits <= HASH_LIMIT].max())
print("Bits apart, most similar pair not linked: ", pair_bits[pair_bits > HASH_LIMIT].min())

# %% [markdown]
# **Check.** A big gap between the last two numbers means the limit of 10 is safe. The sheet shows the most different pairs the hash linked, the most similar pairs it did *not* link, and pairs linked by eye. The middle rows should show different cars.

# %%
order = np.argsort(pair_bits, kind="stable")
linked = [k for k in order if pair_bits[k] <= HASH_LIMIT][::-1]
apart = [k for k in order if pair_bits[k] > HASH_LIMIT]

def distinct_pairs(ks, n):
    """Take n pairs without showing the same photo twice."""
    seen, chosen = set(), []
    for k in ks:
        ids = {records[first[k]]["pixel_id"], records[second[k]]["pixel_id"]}
        if not ids & seen and len(chosen) < n:
            seen |= ids
            chosen.append((first[k], second[k]))
    return chosen

by_eye = [(position[a], position[b]) for a, b in SAME_CAR if a in position and b in position][:6]
sheet = [("hash: linked", p) for p in distinct_pairs(linked, 3)] + \
        [("hash: NOT linked", p) for p in distinct_pairs(apart, 6)] + [("by eye: linked", p) for p in by_eye]
fig, axes = plt.subplots(5, 6, figsize=(15, 11))
for ax in axes.flat:
    ax.axis("off")
for n, (kind, pair) in enumerate(sheet):
    for side, i in enumerate(pair):
        ax = axes.flat[2 * n + side]
        ax.imshow(cv2.cvtColor(cv2.imread(str(RAW / "images" / records[i]["image"])), cv2.COLOR_BGR2RGB))
        ax.set_title(f"{records[i]['stem']}  {kind}, {bits_apart[pair]} bits", fontsize=8)
plt.tight_layout()
plt.savefig(OUT / "group_sheet.png", dpi=100)
plt.show()

# %% [markdown]
# ### Split the groups 70 / 15 / 15
# We shuffle the groups with seed 42, fill the test split to about 15% of the photos, then validation, and give the rest to training. The *manifest* saves which photo went where. Frames from the road video are never added to any split.

# %%
SPLITS = ("train", "val", "test")
group_names = sorted(group_sizes)
random.Random(SEED).shuffle(group_names)

target = round(0.15 * len(records))
split_of, filled = {}, Counter()
for g in group_names:
    split = "test" if filled["test"] < target else "val" if filled["val"] < target else "train"
    split_of[g] = split
    filled[split] += group_sizes[g]

for r in records:
    r["split"] = split_of[r["group"]]
manifest = pd.DataFrame([{"image": r["image"], "group": r["group"], "split": r["split"],
                          "n_plates": len(r["yolo"]), "width": r["width"], "height": r["height"]} for r in records])
manifest.to_csv(MANIFEST, index=False)

# %% [markdown]
# ### Write the YOLO folders and `data.yaml`
# Photos are copied unchanged, and each gets a label file with the same stem. `data.yaml` tells YOLO where the splits are and what class 0 means. Random augmentation is not applied here. YOLO applies it later, only to training photos.

# %%
wanted = set()
for r in records:
    img = DATASET / "images" / r["split"] / r["image"]
    lab = DATASET / "labels" / r["split"] / f"{r['stem']}.txt"
    img.parent.mkdir(parents=True, exist_ok=True)
    lab.parent.mkdir(parents=True, exist_ok=True)
    source = RAW / "images" / r["image"]
    if not img.exists() or img.stat().st_size != source.stat().st_size:
        shutil.copyfile(source, img)
    lab.write_text("".join("0 " + " ".join(f"{v:.6f}" for v in box) + "\n" for box in r["yolo"]))
    wanted |= {img, lab}

# Remove files left from an earlier run with a different split.
for old in [*DATASET.glob("images/*/*"), *DATASET.glob("labels/*/*.txt")]:
    if old not in wanted:
        old.unlink()

DATA_YAML.write_text(
    f"path: {json.dumps((ROOT / DATASET).as_posix(), ensure_ascii=False)}\n"
    "train: images/train\nval: images/val\ntest: images/test\n"
    f"names:\n  0: {CLASS_NAMES[0]}\n", encoding="utf-8")
print(DATA_YAML.read_text(encoding="utf-8"))

# %% [markdown]
# **Check.** No group and no identical photo may appear in two splits. The files on disk must also match the manifest. "Different photos" counts exact copies once, so it shows how much variety each split really has.

# %%
saved = pd.read_csv(MANIFEST)
assert saved["image"].is_unique
assert (saved.groupby("group")["split"].nunique() == 1).all(), "a group is in two splits"
pixel_ids = {s: {r["pixel_id"] for r in records if r["split"] == s} for s in SPLITS}
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    assert not set(saved[saved.split == a].group) & set(saved[saved.split == b].group), (a, b)
    assert not pixel_ids[a] & pixel_ids[b], (a, b)
for s in SPLITS:
    part = saved[saved.split == s]
    label_rows = [line.split() for f in (DATASET / "labels" / s).glob("*.txt") for line in f.read_text().splitlines()]
    assert {p.name for p in (DATASET / "images" / s).iterdir()} == set(part.image)
    assert len(label_rows) == part.n_plates.sum() and all(row[0] == "0" and len(row) == 5 for row in label_rows)

summary = saved.groupby("split").agg(images=("image", "size"), plates=("n_plates", "sum"),
                                     groups=("group", "nunique")).loc[list(SPLITS)]
source_record.update(
    images_used=len(saved), plates_used=int(saved.n_plates.sum()),
    images_excluded=int(rejected_table["file"].nunique()), multi_image_groups=multi_groups,
    splits={s: {k: int(v) for k, v in summary.loc[s].items()} for s in SPLITS})
(OUT / "source_record.json").write_text(json.dumps(source_record, indent=2), encoding="utf-8")

summary["different photos"] = [len(pixel_ids[s]) for s in SPLITS]
summary["% of images"] = (100 * summary["images"] / len(saved)).round(1)
print("All split checks passed.")
display(summary)

# %% [markdown]
# ### Look at six training photos
# We read the saved YOLO label files back and draw them. If the conversion were wrong, the boxes would miss the plates. We draw training photos only, so the test photos do not influence our later choices.
#
# The source labels are not perfect. Some small or background plates have no box, and we did not add any.

# %%
train_rows = saved[saved.split == "train"].drop_duplicates("group")
several = train_rows[train_rows.n_plates > 1].sample(2, random_state=SEED)      # photos with several plates
single = train_rows[train_rows.n_plates == 1].sample(4, random_state=SEED)
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for ax, name in zip(axes.flat, [*several.image, *single.image]):
    photo = cv2.cvtColor(cv2.imread(str(DATASET / "images/train" / name)), cv2.COLOR_BGR2RGB)
    h, w = photo.shape[:2]
    ax.imshow(photo)
    for line in (DATASET / "labels/train" / f"{Path(name).stem}.txt").read_text().splitlines():
        _, cx, cy, bw, bh = map(float, line.split())
        ax.add_patch(plt.Rectangle(((cx - bw / 2) * w, (cy - bh / 2) * h), bw * w, bh * h,
                                   fill=False, edgecolor="lime", linewidth=2))
    ax.set_title(name)
    ax.axis("off")
plt.tight_layout()
plt.savefig(OUT / "label_preview.png", dpi=110)
plt.show()
