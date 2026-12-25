# %% [markdown]
# ## 5. Compare two image sizes and test once
# We now have one trained model, `best.pt`. This section answers the research question in a fixed order:
#
# 1. Check that the test photos stayed separate.
# 2. Run the same model on the same **validation** photos at 416 and 640 pixels. Measure quality and time.
# 3. Choose the size and the display threshold from the validation results, then lock them.
# 4. Evaluate the **test** photos once with the locked settings.
# 5. Look at real mistakes and answer the question.
#
# The order matters. If we looked at test results before choosing, we would be tuning on the test photos and the final score would look better than it should.

# %% [markdown]
# ### Did the test photos stay separate?
# Four things must hold:
#
# - The files in each folder are exactly the ones listed in the split manifest.
# - No group of similar photos appears in two splits.
# - No two splits contain the same file content. We compare a **SHA-256 hash**, a fingerprint of the file's bytes, so a renamed copy is caught too.
# - The model was trained with this same manifest.

# %%
SPLITS = ("train", "val", "test")


def fingerprint(path):
    """SHA-256 hash of a file. The same content always gives the same text."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def label_file(image_path):
    """The YOLO label file that belongs to a processed photo."""
    return DATASET / "labels" / Path(image_path).parent.name / f"{Path(image_path).stem}.txt"


split_files = {s: sorted(p for p in (DATASET / "images" / s).iterdir() if p.is_file()) for s in SPLITS}
image_hashes = {s: {fingerprint(p) for p in split_files[s]} for s in SPLITS}

manifest_table = pd.read_csv(MANIFEST)
manifest_names = {s: {Path(str(n)).stem for n in manifest_table.loc[manifest_table["split"] == s, "image"]} for s in SPLITS}
manifest_groups = {s: set(manifest_table.loc[manifest_table["split"] == s, "group"]) for s in SPLITS}

for s in SPLITS:
    assert split_files[s], f"No photos found in the {s} folder"
    assert {p.stem for p in split_files[s]} == manifest_names[s], f"The {s} folder does not match the manifest"
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    assert not manifest_groups[a] & manifest_groups[b], f"A photo group is in both {a} and {b}"
    assert not image_hashes[a] & image_hashes[b], f"The same file is in both {a} and {b}"
    print(f"{a:5} and {b:4}: shared groups 0, identical files 0")

training_record = OUT / "training_settings.json"
training_info = json.loads(training_record.read_text(encoding="utf-8")) if training_record.exists() else {}
trained_on = training_info.get("split_manifest_sha256")
if trained_on is None:
    print("NOT CHECKED: no record of which manifest the model was trained with.")
else:
    assert trained_on == fingerprint(MANIFEST), "The split changed after training. Set RETRAIN = True and train again."
    print("The model was trained with this same manifest.")

# %% [markdown]
# **Check.** The cell above stops with an error if any test fails. The table shows how many photos, groups and plates each split holds.
#
# Compare the columns `photos` and `different_files`. If `different_files` is smaller, that split contains exact copies of some photos. The copies are kept inside one split, so nothing leaks, but the scores count those photos more than once and the split has less variety than its size suggests.
#
# Different hashes only prove that exact copies are absent. Similar views of one vehicle were grouped in the data section, and that grouping can still miss a pair.

# %%
split_table = manifest_table.groupby("split").agg(photos=("image", "size"), groups=("group", "nunique"),
                                                  plates=("n_plates", "sum")).loc[list(SPLITS)]
split_table.insert(1, "different_files", [len(image_hashes[s]) for s in SPLITS])
display(split_table)

# %% [markdown]
# ### How we score a box
# **Intersection over union (IoU)** is the area shared by two boxes divided by the area they cover together. We used it earlier to compare labels. Now we use it to score predictions. It is 1 for a perfect match and 0 when the boxes do not touch.
#
# Here is a small example. Two boxes are 10 pixels wide and 4 pixels high, and the second is shifted 2 pixels to the right. They share 8 × 4 = 32 square pixels. Together they cover 40 + 40 − 32 = 48. The IoU is 32 / 48, or about 0.667.

# %%
def box_iou(a, b):
    """IoU of two boxes given as (x1, y1, x2, y2)."""
    shared_w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    shared_h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    shared = shared_w * shared_h
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return shared / (area_a + area_b - shared)


print("shifted by 2 px:", round(box_iou((0, 0, 10, 4), (2, 0, 12, 4)), 3))
print("same box:       ", box_iou((0, 0, 10, 4), (0, 0, 10, 4)))
print("far apart:      ", box_iou((0, 0, 10, 4), (50, 50, 60, 54)))
assert abs(box_iou((0, 0, 10, 4), (2, 0, 12, 4)) - 32 / 48) < 1e-9

# %% [markdown]
# ### Precision, recall and mAP
# A predicted box is **correct** if it overlaps a labeled plate with an IoU of at least 0.50 and no other box has already claimed that plate. An extra box is a **false alarm**. A labeled plate with no correct box is **missed**.
#
# - **Precision** = correct boxes ÷ all predicted boxes.
# - **Recall** = labeled plates found ÷ all labeled plates.
#
# Both depend on the confidence we demand. A high confidence limit usually gives fewer false alarms but more missed plates.
#
# **Average precision** removes that choice. It moves the confidence limit from high to low, draws precision against recall, and measures the area under the curve. The m in mAP means the average over classes. We have one class, so here mAP is simply its average precision.
#
# - **mAP50** counts a box as correct at IoU 0.50.
# - **mAP50–95** averages the score at IoU 0.50, 0.55, up to 0.95. Loose boxes fail the stricter levels, so it rewards accurate placement. This is our main score.
#
# The next cell matches boxes to labels. The strongest box chooses first, and each plate can be claimed once.

# %%
MATCH_IOU = 0.50


def match_boxes(boxes, scores, plates):
    """For each box, return the index of the plate it claims, or -1 for a false alarm."""
    claimed = np.full(len(boxes), -1)
    for i in np.argsort(-np.asarray(scores), kind="stable"):
        free = [(box_iou(boxes[i], plate), j) for j, plate in enumerate(plates) if j not in claimed]
        if free and max(free)[0] >= MATCH_IOU:
            claimed[i] = max(free)[1]
    return claimed


def count_results(predictions, truth, threshold):
    """Count correct boxes, false alarms and missed plates over many photos."""
    correct = false_alarms = 0
    for (boxes, scores), plates in zip(predictions, truth):
        keep = scores > threshold
        claimed = match_boxes(boxes[keep], scores[keep], plates)
        correct += int((claimed >= 0).sum())
        false_alarms += int((claimed < 0).sum())
    n_plates = sum(len(plates) for plates in truth)
    precision = correct / (correct + false_alarms) if correct + false_alarms else 0.0
    recall = correct / n_plates if n_plates else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"correct": correct, "false_alarms": false_alarms, "missed": n_plates - correct,
            "precision": precision, "recall": recall, "f1": f1}


# Toy photo: two plates. One good box, one duplicate of it, one box on empty background.
toy_plates = np.array([[0, 0, 10, 4], [50, 50, 60, 54]])
toy_boxes = np.array([[1, 0, 11, 4], [0, 0, 10, 4], [80, 0, 90, 4]])
toy_result = count_results([(toy_boxes, np.array([0.9, 0.8, 0.7]))], [toy_plates], threshold=0.25)
print(toy_result)
assert (toy_result["correct"], toy_result["false_alarms"], toy_result["missed"]) == (1, 2, 1)

# %% [markdown]
# **Check.** In the toy photo, one box of three is correct, so precision is 1/3. One plate of two is found, so recall is 1/2. The duplicate counts as a false alarm.

# %% [markdown]
# ### Keep the comparison fair
# Only the image size changes. Everything else stays the same for both runs:
#
# - same `best.pt`, same validation photos, same device
# - 32-bit numbers (FP32) and one photo at a time
# - the same **non-maximum suppression (NMS)**, the step that removes overlapping duplicate boxes, with the same limits
#
# We also set `rect=False`. Each photo is resized to fit and padded to a full square, so "416" really means 416 × 416 and "640" means 640 × 640. Without this, the library may use a smaller rectangle for wide photos.
#
# The next cell loads the photos into memory and checks the size the network receives.

# %%
def load_photo(path):
    """Read a photo and its labels. Boxes are returned in pixels as (x1, y1, x2, y2)."""
    frame = cv2.imread(str(path))
    assert frame is not None, f"Cannot read {path}"
    h, w = frame.shape[:2]
    text = label_file(path).read_text() if label_file(path).exists() else ""
    rows = np.array([[float(v) for v in line.split()] for line in text.splitlines() if line.strip()]).reshape(-1, 5)
    cx, cy, bw, bh = rows[:, 1] * w, rows[:, 2] * h, rows[:, 3] * w, rows[:, 4] * h
    return frame, np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)


def detect(model, frame, size, confidence=EVAL_CONF):
    """Run the model on one photo in memory. Returns boxes in pixels and their scores."""
    boxes = model.predict(frame, imgsz=size, conf=confidence, iou=NMS_IOU, max_det=MAX_DET,
                          rect=False, batch=1, device=DEVICE, verbose=False)[0].boxes
    return boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()


val_frames, val_truth = map(list, zip(*[load_photo(p) for p in split_files["val"]]))
size_models = {size: YOLO(str(BEST_PT)) for size in SIZES}      # the same file loaded once per size
for size, model in size_models.items():
    assert model.names == CLASS_NAMES, "best.pt has unexpected class names"
    detect(model, val_frames[0], size)
    network_input = model.predictor.preprocess([val_frames[0]])
    assert tuple(network_input.shape) == (1, 3, size, size) and network_input.dtype == torch.float32
    print(f"{size}: network input {tuple(network_input.shape)}, {network_input.dtype}, on {network_input.device}")
print(f"{len(val_frames)} validation photos with {sum(map(len, val_truth))} labeled plates are in memory")

# %% [markdown]
# ### Quality on the validation photos
# Ultralytics calculates mAP by keeping every box with a confidence above `EVAL_CONF`, a very low limit, and sweeping upward.
#
# **Rule for precision and recall in this table.** A box is correct at IoU 0.50 or more. The confidence limit is the point where the smoothed F1 curve is highest, found separately for each size. **F1** is one number that is high only when precision and recall are both high. The column `pr_confidence` shows the limit that was used. This limit is not the display threshold, which we choose later.

# %%
from ultralytics.utils.metrics import smooth


def official_scores(split, size):
    """Ultralytics metrics for one split and one image size."""
    result = YOLO(str(BEST_PT)).val(
        data=str(DATA_YAML), split=split, imgsz=size, batch=1, conf=EVAL_CONF, iou=NMS_IOU, max_det=MAX_DET,
        rect=False, device=DEVICE, workers=0, plots=False, verbose=False,
        project=str((OUT / "eval_runs").resolve()), name=f"{split}_{size}", exist_ok=True)
    box = result.box
    curve = np.atleast_2d(box.f1_curve)
    pr_confidence = float(box.px[smooth(curve.mean(0), 0.1).argmax()]) if curve.size else float("nan")
    return {"map50": float(box.map50), "map50_95": float(box.map), "precision": float(box.mp),
            "recall": float(box.mr), "pr_confidence": pr_confidence}


val_scores = {size: official_scores("val", size) for size in SIZES}
for size, scores in val_scores.items():
    print(size, {name: round(value, 4) for name, value in scores.items()})

# %% [markdown]
# ### Speed on the same photos
# The photos are already in memory, so reading from disk is not timed, and nothing is drawn. The time covers resizing, the network and NMS.
#
# - Each size gets warm-up runs first, because the first few calls are slower.
# - A GPU works in the background, so we call `torch.cuda.synchronize()` before starting and stopping the clock. Otherwise we could stop it too early.
# - We take turns between the sizes, so a slowdown of the computer affects both.
# - We report the **median**, the middle value, because a few slow runs barely move it.
#
# Close other programs that use the GPU before running this cell.

# %%
WARMUP_RUNS, TIMING_ROUNDS = 20, 4


def wait_for_gpu():
    if DEVICE != "cpu":
        torch.cuda.synchronize()


for size in SIZES:
    for i in range(WARMUP_RUNS):
        detect(size_models[size], val_frames[i % len(val_frames)], size)

times_ms = {size: [] for size in SIZES}
for round_number in range(TIMING_ROUNDS):
    for size in (SIZES if round_number % 2 == 0 else SIZES[::-1]):
        for frame in val_frames:
            wait_for_gpu()
            start = time.perf_counter()
            detect(size_models[size], frame, size)
            wait_for_gpu()
            times_ms[size].append((time.perf_counter() - start) * 1000)

for size in SIZES:
    low, middle, high = np.percentile(times_ms[size], [10, 50, 90])
    print(f"{size}: median {middle:.2f} ms per photo, middle 80% of runs {low:.2f} to {high:.2f} ms, {len(times_ms[size])} runs")

# %% [markdown]
# ### Save the comparison
# One row per size goes into `validation_comparison.csv`.

# %%
comparison = pd.DataFrame([{
    "imgsz": size, **val_scores[size], "ms_per_image": float(np.median(times_ms[size])),
    "n_images": len(val_frames), "n_plates": sum(map(len, val_truth)), "timed_runs": len(times_ms[size]),
    "match_iou": MATCH_IOU, "eval_conf": EVAL_CONF, "nms_iou": NMS_IOU, "max_det": MAX_DET, "batch": 1,
    "number_format": "FP32", "device": torch.cuda.get_device_name(0) if DEVICE != "cpu" else "CPU",
} for size in SIZES])
comparison.to_csv(OUT / "validation_comparison.csv", index=False)
display(comparison[["imgsz", "map50_95", "map50", "precision", "recall", "pr_confidence", "ms_per_image"]].round(4))

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), width_ratios=[2, 1])
size_colors = dict(zip(SIZES, ["#257de0", "#f47230"]))
for k, size in enumerate(SIZES):
    row = comparison.iloc[k]
    bars = left.bar(np.arange(2) + (k - 0.5) * 0.34, [row["map50_95"], row["map50"]], 0.32,
                    color=size_colors[size], label=f"{size} pixels")
    left.bar_label(bars, fmt="%.3f", padding=3)
    right.bar_label(right.bar(k, row["ms_per_image"], 0.5, color=size_colors[size]), fmt="%.1f", padding=3)
left.set(title="Quality on validation photos (higher is better)", ylabel="score, 0 to 1", ylim=(0, 1.1))
left.set_xticks([0, 1], ["mAP50–95 (main score)", "mAP50"])
left.legend(loc="upper left", frameon=False)
right.set(title="Speed (lower is better)", ylabel="median ms per photo", ylim=(0, comparison["ms_per_image"].max() * 1.15))
right.set_xticks([0, 1], [f"{size} pixels" for size in SIZES])
for ax in (left, right):
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle(f"Same best.pt, same {len(val_frames)} photos, {comparison['device'][0]}, batch 1, FP32")
fig.tight_layout()
fig.savefig(OUT / "size_comparison.png", dpi=130)
plt.show()

# %% [markdown]
# **Check.** The table has two rows, and the numbers on the bars match it.

# %% [markdown]
# ### Choose the size
# The rule was fixed before looking at the results: take the size with the higher validation mAP50–95, but if the two scores differ by less than 0.01, take the faster size.
#
# Timing changes a little from run to run. If the scores are nearly tied, a rerun could pick the other size and lead to a second look at the test photos. To prevent that, settings already locked for the same checkpoint and data are kept. To choose again on purpose, delete `locked_settings.json`.

# %%
TIE_MARGIN = 0.01


def choose_size(table):
    """Higher mAP50-95 wins, unless the gap is under TIE_MARGIN. Then the faster size wins."""
    best, other = table.sort_values("map50_95", ascending=False).itertuples(index=False)
    gap = best.map50_95 - other.map50_95
    if gap < TIE_MARGIN:
        winner = min(best, other, key=lambda row: row.ms_per_image)
        return int(winner.imgsz), f"the scores differ by {gap:.4f}, under {TIE_MARGIN}, so the faster size wins"
    return int(best.imgsz), f"its mAP50-95 is higher by {gap:.4f}, at least {TIE_MARGIN}"


data_text = "".join(f"{s}/{p.name}:{fingerprint(p)}:{fingerprint(label_file(p)) if label_file(p).exists() else '-'}\n"
                    for s in SPLITS for p in split_files[s])
locked_for = {
    "checkpoint_sha256": fingerprint(BEST_PT),
    "data_sha256": hashlib.sha256(data_text.encode()).hexdigest(),
    "sizes": list(SIZES), "nms_iou": NMS_IOU, "eval_conf": EVAL_CONF, "max_det": MAX_DET,
}
old_lock = json.loads(SETTINGS_JSON.read_text(encoding="utf-8")) if SETTINGS_JSON.exists() else {}
keep_lock = old_lock.get("locked_for") == locked_for

measured_choice, reason = choose_size(comparison)
CHOSEN_SIZE = old_lock["imgsz"] if keep_lock else measured_choice
print(f"This run's measurements pick {measured_choice}: {reason}.")
if keep_lock:
    print(f"Settings were already locked for this checkpoint and data. Keeping {CHOSEN_SIZE}.")
print("CHOSEN_SIZE =", CHOSEN_SIZE)

# %% [markdown]
# ### Choose the display threshold
# On the video we do not want to draw every weak guess. The **display threshold** is the lowest confidence we show. It does not affect mAP.
#
# We try every threshold from 0.05 to 0.95 in steps of 0.01 on the validation photos. A box is correct at IoU 0.50 or more. We take the threshold with the highest F1. If several tie, we take the lowest, because it hides the fewest boxes.
#
# These counts can differ slightly from the table above, which reads precision and recall from a smoothed curve.

# %%
val_predictions = [detect(size_models[CHOSEN_SIZE], frame, CHOSEN_SIZE) for frame in val_frames]
sweep = pd.DataFrame([{"threshold": t, **count_results(val_predictions, val_truth, t)}
                      for t in np.round(np.arange(0.05, 0.951, 0.01), 2)])
sweep.insert(0, "imgsz", CHOSEN_SIZE)
sweep.to_csv(OUT / "threshold_sweep.csv", index=False)
best_sweep_row = sweep.loc[sweep["f1"].idxmax()]        # idxmax returns the first, so the lowest threshold wins a tie
DISPLAY_THRESHOLD = float(old_lock["threshold"] if keep_lock else best_sweep_row["threshold"])

if not keep_lock:
    SETTINGS_JSON.write_text(json.dumps(
        {"imgsz": CHOSEN_SIZE, "threshold": DISPLAY_THRESHOLD, "locked_for": locked_for}, indent=2), encoding="utf-8")

fig, ax = plt.subplots(figsize=(8, 4))
for name, color, style in [("precision", "#257de0", "-"), ("recall", "#f47230", "--"), ("f1", "#00b894", "-.")]:
    ax.plot(sweep["threshold"], sweep[name], style, color=color, lw=2, label="F1" if name == "f1" else name)
ax.axvline(DISPLAY_THRESHOLD, color="#666666", ls=":", label=f"display threshold {DISPLAY_THRESHOLD:.2f}")
ax.set(title=f"Validation photos at {CHOSEN_SIZE} pixels, IoU 0.50", xlabel="confidence threshold", ylabel="score", ylim=(0, 1.05))
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# **Check.** The dotted line should stand where the F1 curve is highest. The settings printed below are read back from the saved file and are now locked.

# %%
locked = json.loads(SETTINGS_JSON.read_text(encoding="utf-8"))
assert (locked["imgsz"], locked["threshold"]) == (CHOSEN_SIZE, DISPLAY_THRESHOLD)
print("Locked:", {"imgsz": locked["imgsz"], "threshold": locked["threshold"]})
display(sweep[np.isclose(sweep["threshold"], DISPLAY_THRESHOLD)].round(4))

# %% [markdown]
# ### Evaluate the test photos once
# The settings are fixed, so we may now use the test photos. The result is saved with the hashes of the checkpoint and data. If you run this cell again with the same checkpoint, data and settings, it loads the saved result and does not evaluate again.
#
# If you retrain or change the settings, the cell must evaluate the test photos again. The file then keeps the earlier scores under `earlier_evaluations`. More than one evaluation means the test photos are no longer completely fresh, and you should say so when you report the result.
#
# **Rule for test precision and recall:** confidence above the locked display threshold, and IoU 0.50 or more. The threshold comes from validation, never from the test photos.

# %%
TEST_JSON = OUT / "test_metrics.json"
test_key = {**locked_for, "imgsz": CHOSEN_SIZE, "threshold": DISPLAY_THRESHOLD}
test_metrics = json.loads(TEST_JSON.read_text(encoding="utf-8")) if TEST_JSON.exists() else {}

if test_metrics.get("evaluated_with") == test_key:
    print("Loaded the saved test result. The test photos were NOT evaluated again.")
else:
    earlier = test_metrics.pop("earlier_evaluations", []) + ([test_metrics] if test_metrics else [])
    test_frames, test_truth = map(list, zip(*[load_photo(p) for p in split_files["test"]]))
    test_scores = official_scores("test", CHOSEN_SIZE)
    test_predictions = [detect(size_models[CHOSEN_SIZE], frame, CHOSEN_SIZE) for frame in test_frames]
    test_metrics = {
        "imgsz": CHOSEN_SIZE, "threshold": DISPLAY_THRESHOLD,
        "map50": test_scores["map50"], "map50_95": test_scores["map50_95"],
        **count_results(test_predictions, test_truth, DISPLAY_THRESHOLD),
        "match_iou": MATCH_IOU, "n_images": len(test_frames), "n_plates": sum(map(len, test_truth)),
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "evaluated_with": test_key,
        "earlier_evaluations": earlier,
    }
    TEST_JSON.write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    print("Evaluated the test photos and saved the result.")

if test_metrics["earlier_evaluations"]:
    print(f"NOTE: the test photos were also evaluated {len(test_metrics['earlier_evaluations'])} time(s) before, with other settings, data or weights.")

# %% [markdown]
# **Check.** Correct plus missed must equal the number of labeled plates. The validation column uses the same rules, for comparison only. The test column is the result to report.
#
# These are small sets. The last line shows how much a single plate changes recall.

# %%
assert test_metrics["correct"] + test_metrics["missed"] == test_metrics["n_plates"]
chosen_row = comparison.set_index("imgsz").loc[CHOSEN_SIZE]
val_counts = count_results(val_predictions, val_truth, DISPLAY_THRESHOLD)
report_rows = ["map50_95", "map50", "precision", "recall", "f1", "correct", "false_alarms", "missed", "n_images", "n_plates"]
val_column = {**chosen_row.to_dict(), **val_counts}
display(pd.DataFrame({"validation": {r: val_column[r] for r in report_rows},
                      "TEST": {r: test_metrics[r] for r in report_rows}}).astype(float).round(4))
print(f"Evaluated at {test_metrics['evaluated_at']}, size {test_metrics['imgsz']}, threshold {test_metrics['threshold']:.2f}")
print(f"One test plate is worth {1 / test_metrics['n_plates']:.3f} of recall.")

# %% [markdown]
# ### What went wrong?
# We study mistakes on the **validation** photos, so the test photos keep their single use. For every labeled plate we measure:
#
# - **width at the network**: how many pixels wide the plate is after the photo is resized to the chosen size
# - **sharpness**: how strong the fine edges are, measured as the variance of the Laplacian after scaling the plate to 96 pixels wide. A low value can mean blur, but also low contrast or too few pixels.
# - **brightness**: the average gray level, from 0 (black) to 255 (white)
#
# We do not measure camera angle, so we make no claim about it.

# %%
def measure_plate(frame, box):
    """Size, sharpness and brightness of one box."""
    h, w = frame.shape[:2]
    x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
    x2, y2 = min(w, max(x1 + 1, int(np.ceil(box[2])))), min(h, max(y1 + 1, int(np.ceil(box[3]))))
    gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    scaled = cv2.resize(gray, (96, max(8, round(96 * gray.shape[0] / gray.shape[1]))))
    return {"width_px": float(box[2] - box[0]), "height_px": float(box[3] - box[1]),
            "network_width": float((box[2] - box[0]) * CHOSEN_SIZE / max(h, w)),
            "sharpness": float(cv2.Laplacian(scaled, cv2.CV_64F).var()), "brightness": float(gray.mean())}


plate_rows, false_alarm_rows = [], []
for photo, (frame, plates, (boxes, scores)) in enumerate(zip(val_frames, val_truth, val_predictions)):
    keep = scores > DISPLAY_THRESHOLD
    boxes, scores = boxes[keep], scores[keep]
    claimed = match_boxes(boxes, scores, plates)
    for j, plate in enumerate(plates):
        i = next(iter(np.flatnonzero(claimed == j)), None)
        plate_rows.append({"photo": photo, "found": i is not None, "confidence": np.nan if i is None else float(scores[i]),
                           "iou": np.nan if i is None else box_iou(boxes[i], plate), "box": plate, **measure_plate(frame, plate)})
    for i in np.flatnonzero(claimed < 0):
        false_alarm_rows.append({"photo": photo, "confidence": float(scores[i]), "box": boxes[i],
                                 "iou": max((box_iou(boxes[i], plate) for plate in plates), default=0.0),
                                 **measure_plate(frame, boxes[i])})

measures = ["width_px", "height_px", "network_width", "sharpness", "brightness"]
plate_table = pd.DataFrame(plate_rows, columns=["photo", "found", "confidence", "iou", "box", *measures])
false_alarm_table = pd.DataFrame(false_alarm_rows, columns=["photo", "confidence", "iou", "box", *measures])
found_plates, missed_plates = plate_table[plate_table["found"]], plate_table[~plate_table["found"]]
assert (len(found_plates), len(missed_plates), len(false_alarm_table)) == tuple(val_counts[k] for k in ("correct", "missed", "false_alarms"))
print(f"Validation at {CHOSEN_SIZE} px, threshold {DISPLAY_THRESHOLD:.2f}: {len(found_plates)} found, {len(missed_plates)} missed, {len(false_alarm_table)} false alarms")
print("Median measurements of each kind:")
display(pd.DataFrame({"found": found_plates[measures].median(), "missed": missed_plates[measures].median(),
                      "false alarm": false_alarm_table[measures].median()}).round(1))

# %% [markdown]
# ### Look at one of each
# The examples are picked by rule, not by hand: the found plate with the middle confidence, the missed plate with the middle width, and the false alarm with the highest confidence. If a kind of mistake did not happen, its panel says so.
#
# Solid green is the human label. Dashed orange is the model's box. The lower row zooms in.

# %%
from matplotlib.patches import Rectangle


def middle_row(table, column):
    return table.sort_values(column).iloc[len(table) // 2] if len(table) else None


examples = {
    "Correct detection": middle_row(found_plates, "confidence"),
    "Missed plate": middle_row(missed_plates, "network_width"),
    "False alarm": false_alarm_table.loc[false_alarm_table["confidence"].idxmax()] if len(false_alarm_table) else None,
}
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for column, (kind, example) in enumerate(examples.items()):
    for ax in axes[:, column]:
        ax.set_axis_off()
    if example is None:
        axes[0, column].set_title(kind)
        axes[0, column].text(0.5, 0.5, "none observed on the\nvalidation photos", ha="center", va="center", transform=axes[0, column].transAxes)
        continue
    photo = example["photo"]
    frame, (boxes, scores) = val_frames[photo], val_predictions[photo]
    for ax in axes[:, column]:
        ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        for x1, y1, x2, y2 in val_truth[photo]:
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="#0aac23", lw=2.5))
        for (x1, y1, x2, y2), score in zip(boxes, scores):
            if score > DISPLAY_THRESHOLD:
                ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="#f47230", lw=2, ls="--"))
                ax.text(x1, y1 - 4, f"{score:.2f}", color="white", fontsize=9, backgroundcolor="#a8430f", clip_on=True)
    x1, y1, x2, y2 = example["box"]
    margin = 0.8 * max(x2 - x1, y2 - y1)
    axes[1, column].set_xlim(max(0, x1 - margin), min(frame.shape[1], x2 + margin))
    axes[1, column].set_ylim(min(frame.shape[0], y2 + margin), max(0, y1 - margin))
    axes[0, column].set_title(f"{kind}\n{split_files['val'][photo].name}")
fig.legend(handles=[Rectangle((0, 0), 1, 1, fill=False, ec="#0aac23", lw=2.5, label="human label"),
                    Rectangle((0, 0), 1, 1, fill=False, ec="#f47230", lw=2, ls="--", label="model box and confidence")],
           loc="lower center", ncols=2, frameon=False)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(OUT / "error_examples.png", dpi=120)
plt.show()

# %% [markdown]
# ### What do the measurements support?
# The next cell compares each example with the plates the model did find. It names a possible cause only if the example is in the lowest quarter for width or sharpness, or is darker or brighter than nine in ten found plates. This is a link, not proof: other things may also have played a part.
#
# For a false alarm it checks the overlap with the nearest label. A box that partly covers a label is a placement problem. A box far from any label may be background, or a real plate that nobody labeled. Look at the picture to decide.

# %%
def possible_causes(example, found):
    """Compare one example with the found plates and describe only what stands out."""
    if len(found) < 8:
        return "Too few found plates for a comparison."
    share = {name: float((found[name] < example[name]).mean()) for name in measures}
    clues = []
    if share["network_width"] <= 0.25:
        clues.append(f"it is narrower than {1 - share['network_width']:.0%} of the found plates, so size or distance may have played a part")
    if share["sharpness"] <= 0.25:
        clues.append(f"it has weaker fine edges than {1 - share['sharpness']:.0%} of them, so blur, low contrast or few pixels may have played a part")
    if share["brightness"] <= 0.10:
        clues.append(f"it is darker than {1 - share['brightness']:.0%} of them, so lighting may have played a part")
    if share["brightness"] >= 0.90:
        clues.append(f"it is brighter than {share['brightness']:.0%} of them, so lighting may have played a part")
    return ("Compared with found plates, " + "; ".join(clues) + ".") if clues else \
        "Its size, sharpness and brightness are not unusual, so these measurements do not explain the miss."


for kind, example in examples.items():
    print(f"{kind.upper()}")
    if example is None:
        print("  None observed on the validation photos at the locked settings.\n")
        continue
    print(f"  Photo {split_files['val'][example['photo']].name}: box {example['width_px']:.0f} x {example['height_px']:.0f} px in the photo, "
          f"{example['network_width']:.0f} px wide at the network, sharpness {example['sharpness']:.0f}, brightness {example['brightness']:.0f}")
    if kind == "Correct detection":
        print(f"  Confidence {example['confidence']:.2f}, IoU with the label {example['iou']:.2f}.")
    elif kind == "Missed plate":
        print("  " + possible_causes(example, found_plates))
        boxes, scores = val_predictions[example["photo"]]
        weak = [float(s) for b, s in zip(boxes, scores) if s <= DISPLAY_THRESHOLD and box_iou(b, example["box"]) >= MATCH_IOU]
        print(f"  The model did place a box here, but its confidence was only {max(weak):.3f}, not above the threshold." if weak
              else "  The model placed no box with IoU 0.50 or more here below the threshold either.")
    else:
        overlap = ("it does not touch any label" if example["iou"] == 0 else
                   f"it partly covers a label, but IoU {example['iou']:.2f} is under 0.50" if example["iou"] < MATCH_IOU else
                   f"it overlaps a label with IoU {example['iou']:.2f}, but a stronger box had already claimed that plate")
        print(f"  Confidence {example['confidence']:.2f}; {overlap}.")
    print()

# %% [markdown]
# ### Why the road video cannot tell us the accuracy
# Precision, recall and mAP all compare predictions with labels made by a person. `Road_Traffic.mp4` has no labels, so:
#
# - we cannot count missed plates, because nothing records which plates were really there
# - we cannot confirm that a drawn box is correct, except by looking at it
# - a high confidence is the model's own score, not evidence that it is right
#
# Neighboring frames also show almost the same scene, so even labeled frames would not be independent examples. The video is a **demonstration**. The test photos provide the accuracy numbers.

# %% [markdown]
# ### Answer to the research question
# *Does running the same trained detector at 640 pixels instead of 416 improve plate localization enough to justify the extra processing time?*
#
# The text below is written by code from the values measured in this run. "Enough" means our rule: an improvement of at least 0.01 in validation mAP50–95.

# %%
small, large = (comparison.set_index("imgsz").loc[size] for size in SIZES)
score_gain = large["map50_95"] - small["map50_95"]
extra_ms = large["ms_per_image"] - small["ms_per_image"]

if score_gain >= TIE_MARGIN:
    verdict = f"Yes, by our rule. {SIZES[1]} pixels improved localization by at least {TIE_MARGIN}."
elif score_gain <= -TIE_MARGIN:
    verdict = f"No. {SIZES[1]} pixels scored lower than {SIZES[0]} pixels."
else:
    verdict = f"No, by our rule. The scores differ by less than {TIE_MARGIN}, which is too little to count as an improvement."

lines = [
    verdict,
    f"Validation mAP50-95 was {small['map50_95']:.3f} at {SIZES[0]} and {large['map50_95']:.3f} at {SIZES[1]}, a change of {score_gain:+.3f}.",
    f"Median time was {small['ms_per_image']:.1f} ms and {large['ms_per_image']:.1f} ms per photo, a change of {extra_ms:+.1f} ms "
    f"({large['ms_per_image'] / small['ms_per_image']:.2f} times) on {comparison['device'][0]}.",
    f"One frame of a 25 fps video lasts 40 ms. " + " ".join(
        f"At {size}, detection alone {'fits' if row['ms_per_image'] < 40 else 'does not fit'} in that time."
        for size, row in zip(SIZES, (small, large))),
    f"Locked settings: {CHOSEN_SIZE} pixels and display threshold {DISPLAY_THRESHOLD:.2f}.",
    f"With them, test mAP50-95 was {test_metrics['map50_95']:.3f} and mAP50 was {test_metrics['map50']:.3f} on {test_metrics['n_images']} photos.",
]
if training_info.get("run_type", "full run") != "full run":
    lines.insert(0, "WARNING: this model comes from a short trial, not a full training run. Do not treat this as the final answer.")
if CHOSEN_SIZE != measured_choice:
    lines.append(f"Note: this run's measurements pick {measured_choice}, but the earlier locked choice was kept.")
print("\n".join(lines))

# %% [markdown]
# **Limits of this answer.** It comes from one training run, one small set of validation photos and one computer. The model was trained at 640 pixels, so 416 is a size it did not practice on, and a model trained at 416 might behave differently. The test photos were used only for the locked size, so they do not compare the two sizes.
#
# The labels also set a limit. When exact copies of a photo were labeled separately, their boxes may differ. The next cell measures how well those labels agree on validation photos with one plate. If two labels for the same plate do not reach a high IoU with each other, no model can match both, and mAP50–95 stays below 1 even for a very good detector.

# %%
labels_by_photo = defaultdict(list)
for path, plates in zip(split_files["val"], val_truth):
    if len(plates) == 1:
        labels_by_photo[fingerprint(path)].append(plates[0])
label_agreement = [box_iou(a, b) for labels in labels_by_photo.values() for k, a in enumerate(labels) for b in labels[k + 1:]]
print(f"Validation: {len(split_files['val'])} photos, {len(image_hashes['val'])} different files. "
      f"Test: {len(split_files['test'])} photos, {len(image_hashes['test'])} different files.")
if label_agreement:
    print(f"{len(label_agreement)} pairs of identical one-plate validation photos: "
          f"median IoU between their labels {np.median(label_agreement):.2f}, lowest {min(label_agreement):.2f}")
else:
    print("There are no identical one-plate validation photos, so label agreement was not measured.")

# %% [markdown]
# **Check.** All six result files should be listed below.

# %%
for name in ("validation_comparison.csv", "size_comparison.png", "threshold_sweep.csv", SETTINGS_JSON.name, "test_metrics.json", "error_examples.png"):
    assert (OUT / name).exists(), f"Missing {name}"
    print("saved", (OUT / name).as_posix())
