# %% [markdown]
# ## 6. Road video demo
# The trained model now runs on `Road_Traffic.mp4`, a street clip that was never used for training, validation or testing. For every frame we:
#
# 1. find the plates,
# 2. cover each predicted plate with a dark mask, then draw its box and score,
# 3. write the frame to the new video, even when nothing was found.
#
# We count boxes per frame and nothing else. No plate text is read and no plate crops are saved.
#
# The size and threshold come from the settings that were locked on the validation images.

# %%
import re
import imageio_ffmpeg
from IPython.display import Markdown

MODEL_LABEL = "YOLO11N  /  COURSE MODEL"   # shown in the video header
VIDEO_FRAME_LIMIT = None                   # e.g. 25 for a quick trial, None for the full clip
CREDIT = "Traffic on a cobbled street - soundscape / Sounds of Changes / CC BY 3.0"

for needed in (BEST_PT, SETTINGS_JSON, VIDEO_IN):
    if not Path(needed).is_file():
        raise FileNotFoundError(f"{needed} is missing. Run the earlier sections first.")

video_settings = json.loads(SETTINGS_JSON.read_text(encoding="utf-8"))
VIDEO_SIZE, VIDEO_THRESHOLD = int(video_settings["imgsz"]), float(video_settings["threshold"])
print("Checkpoint:", BEST_PT)
print("Input size:", VIDEO_SIZE, "pixels | display threshold:", VIDEO_THRESHOLD)

# %% [markdown]
# ### 6.1 Find the plates in one frame
# `detect_plates` returns one row per plate: the confidence score and the corners of the box in pixels. An empty list means the model found nothing in that frame. The frame is padded to a square input (`rect=False`), the same as in the validation runs.

# %%
def load_plate_model(weights):
    """Load a checkpoint and make sure it detects our plate class."""
    model = YOLO(str(weights))
    if dict(model.names) != CLASS_NAMES:
        raise ValueError(f"Expected classes {CLASS_NAMES}, but the checkpoint has {model.names}")
    return model


def detect_plates(model, frame, imgsz, threshold):
    """Return a list of (score, left, top, right, bottom)."""
    result = model.predict(frame, imgsz=imgsz, conf=threshold, iou=NMS_IOU, max_det=MAX_DET,
                           rect=False, classes=[0], device=DEVICE, verbose=False)[0]
    return [(float(score), *map(round, box)) for score, box in
            zip(result.boxes.conf.tolist(), result.boxes.xyxy.tolist())]


plate_model = load_plate_model(BEST_PT)
print("Classes in this checkpoint:", plate_model.names)

# %% [markdown]
# ### 6.2 Draw the box and hide the plate
# The bright outline is the model's box. The dark mask is slightly larger than the box, so characters at the edge are covered too. The header names the model, because every demo should say which model made it.

# %%
DARK, MINT, WHITE = (40, 29, 10), (194, 251, 59), (250, 250, 248)   # blue, green, red order
FONT = cv2.FONT_HERSHEY_SIMPLEX


def put_text(frame, text, x, y, scale, color, weight=2, align="left"):
    """Write one line of text. With align="right", x is where the text ends."""
    if align == "right":
        x -= cv2.getTextSize(text, FONT, scale, weight)[0][0]
    cv2.putText(frame, text, (x, y), FONT, scale, color, weight, cv2.LINE_AA)


def annotate(frame, boxes, index, fps, label):
    """Mask every predicted plate, then draw boxes, scores, header and credit."""
    H, W = frame.shape[:2]

    # Masks first, so that no mask can cover another plate's label.
    for _, x1, y1, x2, y2 in boxes:
        pad_x, pad_y = max(3, round(0.05 * (x2 - x1))), max(3, round(0.10 * (y2 - y1)))
        cv2.rectangle(frame, (x1 - pad_x, y1 - pad_y), (x2 + pad_x, y2 + pad_y), DARK, -1)
    for score, x1, y1, x2, y2 in boxes:
        cv2.rectangle(frame, (x1, y1), (x2, y2), MINT, 4)
        text = f"PLATE  {score:.2f}"
        length = cv2.getTextSize(text, FONT, 0.72, 2)[0][0] + 22
        left, top = max(0, min(x1, W - length)), max(80, y1 - 41)
        cv2.rectangle(frame, (left, top), (left + length, top + 38), MINT, -1)
        put_text(frame, text, left + 11, top + 27, 0.72, DARK)

    cv2.rectangle(frame, (0, 0), (W, 80), DARK, -1)
    cv2.rectangle(frame, (30, 22), (37, 58), MINT, -1)
    put_text(frame, "LICENSE PLATE DETECTION", 60, 53, 1.10, WHITE)
    put_text(frame, label, 690, 52, 0.90, MINT)
    put_text(frame, f"{len(boxes)} FOUND   /   {index / fps:05.2f} s", W - 32, 51, 0.78, WHITE, align="right")
    cv2.rectangle(frame, (0, H - 49), (W, H), DARK, -1)
    put_text(frame, CREDIT, 32, H - 16, 0.67, WHITE, 1)
    put_text(frame, "Silent excerpt   /   Predicted regions masked", W - 32, H - 16, 0.67, WHITE, 1, "right")
    return frame

# %% [markdown]
# ### 6.3 Process every frame and write the MP4
# OpenCV reads the frames. FFmpeg writes them as H.264, a format that browsers and slide software can play. The `faststart` option puts the index at the front of the file, so playback can begin right away. The credit for the original clip is stored inside the file as well.

# %%
CREDIT_METADATA = {
    "title": "Traffic on a cobbled street - soundscape | Plate detection",
    "artist": "Sounds of Changes",
    "copyright": "CC BY 3.0 https://creativecommons.org/licenses/by/3.0/",
}
SOURCE_PAGE = "https://commons.wikimedia.org/wiki/File:Traffic_on_a_cobbled_street_-_soundscape.webm"


def export_video(model, video_in, video_out, imgsz, threshold, label, frame_limit=None, keep=()):
    """Annotate a clip. Returns a table with boxes per frame, and the boxes of the frames in `keep`."""
    capture = cv2.VideoCapture(str(video_in))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open {video_in}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if (width, height) != (1920, 1080):
        capture.release()
        raise ValueError("The header and footer are laid out for the original 1920 x 1080 clip.")

    video_out = Path(video_out)
    unfinished = video_out.with_name(video_out.stem + "_unfinished.mp4")   # renamed once complete
    metadata = dict(CREDIT_METADATA, comment=f"{CREDIT} | {SOURCE_PAGE} | Trimmed, muted, annotated. Model: {label}")
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
               "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]
    for key, value in metadata.items():
        command += ["-metadata", f"{key}={value}"]
    command += ["-movflags", "+faststart", str(unfinished)]

    rows, kept, start = [], {}, time.perf_counter()
    writer = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        while frame_limit is None or len(rows) < frame_limit:
            ok, frame = capture.read()
            if not ok:
                break
            index = len(rows)
            boxes = detect_plates(model, frame, imgsz, threshold)
            if index in keep:
                kept[index] = boxes
            writer.stdin.write(annotate(frame, boxes, index, fps, label).tobytes())
            rows.append({"frame": index, "time_s": round(index / fps, 2), "boxes": len(boxes)})
            if len(rows) % 50 == 0:
                print("Frames processed:", len(rows))
    finally:
        capture.release()
        writer.stdin.close()
        status = writer.wait()
    if status != 0 or not rows:
        raise RuntimeError("FFmpeg did not finish the video.")
    os.replace(unfinished, video_out)   # on Windows this fails if the old video is open in a player
    print(f"Wrote {video_out.name}: {len(rows)} frames in {time.perf_counter() - start:.0f} s of processing")
    return pd.DataFrame(rows), kept


CAR_FRAME, VAN_FRAME = 68, 192             # 2.72 s and 7.68 s at 25 frames per second
frame_counts, still_boxes = export_video(plate_model, VIDEO_IN, VIDEO_OUT, VIDEO_SIZE, VIDEO_THRESHOLD,
                                         MODEL_LABEL, VIDEO_FRAME_LIMIT, keep=(CAR_FRAME, VAN_FRAME))
frame_counts.to_csv(OUT / "video_counts.csv", index=False)
print("Frames with at least one box:", int((frame_counts["boxes"] > 0).sum()), "of", len(frame_counts))
print("Most boxes in one frame:", int(frame_counts["boxes"].max()))

# %% [markdown]
# These counts say how often the model drew a box, not how often it was right. The clip has no hand-made labels, so it cannot give us an accuracy score. The same car is also counted again in each frame.
#
# ### 6.4 Check the exported file
# We open the finished file again and decode all of it. The full clip should have 270 frames of 1920 × 1080 at 25 frames per second, which is 10.8 seconds.

# %%
def verify_video(path, frames, size=(1920, 1080), fps=25.0):
    """Decode the whole file and compare it with what we expect."""
    capture = cv2.VideoCapture(str(path))
    found_fps, decoded, sizes = capture.get(cv2.CAP_PROP_FPS), 0, set()
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        decoded += 1
        sizes.add((frame.shape[1], frame.shape[0]))
    capture.release()

    # FFmpeg lists the codec, the duration and the stored credit.
    info = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(path)],
                          capture_output=True, text=True, encoding="utf-8", errors="replace").stderr
    codec = re.search(r"Video: (\w+)", info)
    clock = re.search(r"Duration: (\d+):(\d+):([\d.]+)", info)
    seconds = sum(float(part) * unit for part, unit in zip(clock.groups(), (3600, 60, 1))) if clock else None
    data = Path(path).read_bytes()

    checks = pd.DataFrame([
        ("frames decoded", frames, decoded),
        ("frame size", {size}, sizes),
        ("frames per second", fps, round(found_fps, 3)),
        ("duration in seconds", round(frames / fps, 2), seconds),
        ("codec", "h264", codec.group(1) if codec else None),
        ("credit stored in file", True, CREDIT in info),
        ("index before the frames", True, 0 < data.find(b"moov") < data.find(b"mdat")),
    ], columns=["check", "expected", "found"])
    checks["ok"] = [e == f for e, f in zip(checks["expected"], checks["found"])]
    return checks


video_checks = verify_video(VIDEO_OUT, frames=VIDEO_FRAME_LIMIT or 270)
display(video_checks)
if not video_checks["ok"].all():
    raise RuntimeError("The exported video differs from what we expected. See the table above.")
print(f"All checks passed. File size: {VIDEO_OUT.stat().st_size / 1e6:.1f} MB")

# %% [markdown]
# ### 6.5 Watch the result
# The player links to the MP4 next to this notebook, which keeps the notebook file small. If you move the notebook, move the video with it. Before presenting, also open the MP4 in your normal media player with the internet turned off.

# %%
display(Video(VIDEO_OUT.as_posix(), embed=False, width=820, html_attributes="controls muted"))

# %% [markdown]
# Two moments to look at: the silver car near 2.7 seconds and the van near 7.7 seconds. These stills are taken from the exported file.

# %%
def read_frames(path, indexes):
    """Return {index: frame} for the requested frames of a video."""
    wanted, frames, index = set(indexes), {}, 0
    capture = cv2.VideoCapture(str(path))
    while len(frames) < len(wanted):
        ok, frame = capture.read()
        if not ok:
            break
        if index in wanted:
            frames[index] = frame
        index += 1
    capture.release()
    return frames


def show_jpeg(image, width):
    """Show a compressed picture so that the notebook stays small."""
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    display(ShowImage(data=data.tobytes(), width=width))


for index, frame in read_frames(VIDEO_OUT, (CAR_FRAME, VAN_FRAME)).items():
    print(f"{frame_counts.loc[index, 'time_s']:.2f} s | boxes: {frame_counts.loc[index, 'boxes']}")
    show_jpeg(cv2.resize(frame, (1120, 630), interpolation=cv2.INTER_AREA), 820)

# %% [markdown]
# ### 6.6 Look for plates that were not masked
# A missed plate is also a plate that was not hidden. This sheet shows frames spread over the whole clip. It adds frames where the number of boxes has just dropped, because a missed plate is more likely there. Look for readable plates without a dark mask before sharing the video in public.

# %%
def review_sheet(video, counts, path, spread=24, drops=8, columns=4):
    """Save a contact sheet of the exported video and return it as an image."""
    boxes, times = counts["boxes"].to_numpy(), counts["time_s"].to_numpy()
    regular = set(np.linspace(0, len(boxes) - 1, min(spread, len(boxes))).astype(int).tolist())
    fell = [i for i in range(1, len(boxes)) if boxes[i] < boxes[i - 1]]
    extra = [i for i in fell if i not in regular]
    if len(extra) > drops:   # too many: keep some from the whole clip
        extra = [extra[i] for i in np.linspace(0, len(extra) - 1, drops).astype(int)]
    frames = read_frames(video, regular | set(extra))

    tiles = []
    for index in sorted(frames):
        tile = cv2.resize(frames[index], (480, 270), interpolation=cv2.INTER_AREA)
        note = "   (count dropped)" if index in fell else ""
        strip = np.full((30, 480, 3), 255, np.uint8)
        put_text(strip, f"{times[index]:.2f} s   boxes: {boxes[index]}{note}", 8, 21, 0.55, DARK, 1)
        tiles.append(np.vstack([tile, strip]))
    while len(tiles) % columns:
        tiles.append(np.full_like(tiles[0], 255))
    sheet = np.vstack([np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)])
    if not cv2.imwrite(str(path), sheet):
        raise RuntimeError(f"Could not save {path}")
    print(f"Saved {Path(path).name} with {len(frames)} frames. The count dropped {len(fell)} times in the clip.")
    return sheet


sheet = review_sheet(VIDEO_OUT, frame_counts, OUT / "video_review.png")
show_jpeg(cv2.resize(sheet, None, fx=0.625, fy=0.625, interpolation=cv2.INTER_AREA), 960)

# %% [markdown]
# The sheet is a sample. To be sure, step through the full video in a media player too.
#
# ## 7. Class presentation
# The next cell writes five slide outlines and a 30-second script. The results are read from the files saved by the earlier sections, so the slides match the last run. A value that was not saved is shown as "not available".

# %%
QUESTION = ("Does running the same trained detector at 640 pixels instead of 416 improve plate "
            "localization enough to justify the extra processing time?")
VAN_AREA = (940, 810, 1210, 950)   # around the van's plate at 7.68 s, read off the frame by eye


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def num(value, digits=3):
    """Format a saved value, or say that it is missing."""
    if value is None:
        return "not available"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def box_in_area(boxes, area):
    """Return the highest-scoring box whose center lies inside the area, or None."""
    left, top, right, bottom = area
    inside = [b for b in boxes if left <= (b[1] + b[3]) / 2 <= right and top <= (b[2] + b[4]) / 2 <= bottom]
    return max(inside, default=None)


def slide_outlines(out_dir, question, label, video, counts, van_box):
    """Return the five slide outlines as Markdown, filled in from the saved files."""
    out_dir = Path(out_dir)
    data, train = read_json(out_dir / "source_record.json"), read_json(out_dir / "training_settings.json")
    test, locked = read_json(out_dir / "test_metrics.json"), read_json(out_dir / "locked_settings.json")
    best = train.get("best_val", {})

    split_lines = [f"- {name}: {num(part.get('images'))} images, {num(part.get('plates'))} plates"
                   for name, part in data.get("splits", {}).items()]

    # Slide 4 needs one row per input size.
    table = "Comparison table: not available"
    comparison = out_dir / "validation_comparison.csv"
    if comparison.is_file():
        rows = pd.read_csv(comparison).sort_values("imgsz").to_dict("records")
        table = "| Input size | mAP50 | mAP50-95 | Median ms per image |\n|---|---|---|---|\n" + "\n".join(
            f"| {r['imgsz']} | {num(r['map50'])} | {num(r['map50_95'])} | {num(r['ms_per_image'], 1)} |" for r in rows)
        small, large = rows[0], rows[-1]
        gain, extra = large["map50_95"] - small["map50_95"], large["ms_per_image"] - small["ms_per_image"]
        reason = "less than 0.01, so the faster size wins" if abs(gain) < 0.01 else "0.01 or more, so the higher score wins"
        table += (f"\n\n- Going from {small['imgsz']} to {large['imgsz']} pixels changed mAP50-95 by {gain:+.3f} "
                  f"and the time by {extra:+.1f} ms per image.\n"
                  f"- Our rule: the difference is {reason}. We locked **{num(locked.get('imgsz'))} pixels**.")

    seen, total = int((counts["boxes"] > 0).sum()), len(counts)
    van_line = (f"At 7.68 s the van's plate has a box with confidence {van_box[0]:.2f}." if van_box else
                "At 7.68 s the model drew no box on the van's plate. We show this as a miss.")

    return "\n\n".join([
        f"### Slide 1. The question\n"
        f"- {question}\n"
        f"- Input: a photo or video frame. Output: a box and a confidence score for each plate.\n"
        f"- One class, `license_plate`. We do not read plate text.",

        f"### Slide 2. Data and labels\n"
        f"- Source: {num(data.get('source'))} ({num(data.get('licence'))})\n"
        f"- Used: {num(data.get('images_used'))} images with {num(data.get('plates_used'))} plates. "
        f"Excluded: {num(data.get('images_excluded'))} images.\n"
        + "".join(line + "\n" for line in split_lines) +
        f"- Photos that look nearly the same stay in one split, so the test stays fair.\n"
        f"- Picture: `{(out_dir / 'label_preview.png').as_posix()}`",

        f"### Slide 3. Training\n"
        f"- Transfer learning: we started from `{num(train.get('start_weights'))}` and fine-tuned it on plates.\n"
        f"- Run: {num(train.get('run_type'))}, {num(train.get('epochs_completed'))} of "
        f"{num(train.get('epochs_requested'))} epochs at {num(train.get('imgsz'))} pixels, "
        f"batch size {num(train.get('batch_used'))}, on {num(train.get('device'))}, "
        f"{num(train.get('training_minutes'), 1)} minutes.\n"
        f"- Best epoch: {num(train.get('best_epoch'))}, with validation mAP50-95 {num(best.get('mAP50_95'))}.\n"
        f"- Picture: `{(out_dir / 'training_curves.png').as_posix()}`",

        f"### Slide 4. Measured results\n"
        f"Validation images, same model at two input sizes:\n\n{table}\n"
        f"- Final test with the locked settings: mAP50 {num(test.get('map50'))}, "
        f"mAP50-95 {num(test.get('map50_95'))}.\n"
        f"- At the display threshold {num(test.get('threshold'), 2)} and IoU 0.50: "
        f"precision {num(test.get('precision'))}, recall {num(test.get('recall'))} "
        f"on {num(test.get('n_images'))} test images with {num(test.get('n_plates'))} plates.\n"
        f"- Pictures: `{(out_dir / 'size_comparison.png').as_posix()}`, `{(out_dir / 'error_examples.png').as_posix()}`",

        f"### Slide 5. Road video\n"
        f"- `{Path(video).name}`, model: {' '.join(label.split())}, "
        f"{num(locked.get('imgsz'))} pixels, threshold {num(locked.get('threshold'), 2)}.\n"
        f"- {seen} of {total} frames have at least one box. The most in one frame is {int(counts['boxes'].max())}.\n"
        f"- {van_line}\n"
        f"- The clip has no labels, so these counts are not accuracy.\n"
        f"- Credit: [Traffic on a cobbled street - soundscape]({SOURCE_PAGE}) by Sounds of Changes, "
        f"Ljubljana, 2019, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). "
        f"Trimmed, muted, transcoded and annotated.",
    ])


def demo_script(van_box):
    """Return a script of about 30 seconds. The middle part depends on what the model did."""
    if van_box:
        van = (f"Look at the van. The model put a box on its plate with confidence {van_box[0]:.2f}. "
               "That number is how sure the model is about this one box. It is not our accuracy.")
    else:
        van = ("Look at the van. The model drew no box on its plate in this frame. "
               "This is a real miss, and we kept it in the video.")
    return "\n".join([
        "### 30-second demo script",
        "- **0 to 5 s, before playing:** \"This is our own trained model on a street video it never saw in training.\"",
        "- **5 to 13 s, press play:** \"Each bright outline is a predicted plate with its confidence score. "
        "The dark fill hides the plate text.\"",
        f"- **13 to 25 s, pause at 7.7 s on the van:** \"{van}\"",
        "- **25 to 30 s, play to the end:** \"Distant plates cover only a few pixels, so the model can miss them.\"",
    ])


van_box = box_in_area(still_boxes.get(VAN_FRAME, []), VAN_AREA)
if VAN_FRAME in still_boxes:
    presentation = (slide_outlines(OUT, QUESTION, MODEL_LABEL, VIDEO_OUT, frame_counts, van_box)
                    + "\n\n" + demo_script(van_box) + "\n")
    (OUT / "presentation.md").write_text(presentation, encoding="utf-8")
    display(Markdown(presentation))
    if "not available" in presentation:
        print("Some values were not saved. Run the earlier sections, then this cell again.")
else:
    print("This was a short trial that stopped before the van. Set VIDEO_FRAME_LIMIT = None and rerun section 6.")

# %% [markdown]
# ### Why a distant plate may be missed
# The model does not see the full 1920-pixel frame. Each frame is first shrunk so that its long side equals the input size. A plate that is already small in the video becomes smaller still, and its edges blur into the car. The table shows how many pixels remain. The first two widths are examples we chose. The van's width is measured from the model's box, when there is one.

# %%
def width_table(plates, sizes, frame_width=1920):
    """Show how wide a plate is after the frame is shrunk to each input size."""
    return pd.DataFrame([{"plate": name, "width in video (px)": width,
                          **{f"width at {size} (px)": round(width * size / frame_width, 1) for size in sizes}}
                         for name, width in plates])


plate_widths = [("distant plate, example", 20), ("mid-range plate, example", 80)]
if van_box:
    plate_widths.append(("van at 7.68 s, predicted box", van_box[3] - van_box[1]))
display(width_table(plate_widths, SIZES))

# %% [markdown]
# The finest grid in YOLO11n has cells of 8 × 8 input pixels. A plate narrower than one cell gives the model very little to work with. A larger input size keeps more pixels, but it also takes more work per frame. Motion blur and a steep viewing angle can make a small plate harder still.
