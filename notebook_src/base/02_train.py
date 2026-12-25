# %% [markdown]
# ## 4. Fine-tune one model
# ### Transfer learning in plain words
# A detector that starts from random numbers needs a very large number of labeled photos. We have a small dataset, so we start from `yolo11n.pt` instead. This small YOLO11 model has already been trained on COCO, a large public collection of everyday photos with 80 object classes.
#
# - The early layers already recognize edges, corners, textures and shapes. Those skills are useful for plates too, so we keep them.
# - The last layers were built for 80 classes. We have one class, so the class output is replaced and learned again.
# - Training then adjusts all the weights a little to suit our photos. This is called **fine-tuning**.
#
# ### Plan
# 1. Run **one trial epoch** on a small part of the training photos. This only proves that the files, labels and hardware work.
# 2. Load the **original** `yolo11n.pt` again, so nothing from the trial carries over.
# 3. Train at 640 pixels for up to the number of epochs set in section 0. An **epoch** is one pass over the training photos.
#
# After every epoch the model is scored on the validation photos. If the score has not improved for `PATIENCE` epochs, training stops early. The test photos are not used anywhere in this section.

# %% [markdown]
# ### Training settings
# **Augmentation** makes random changes to each training photo so the model sees more variety. It is applied to training photos only. Validation photos are only resized and padded.
#
# | Setting | What it does |
# |---|---|
# | `hsv_h`, `hsv_s`, `hsv_v` | shifts hue, saturation and brightness |
# | `translate`, `scale` | moves the photo and zooms in or out |
# | `fliplr` | mirrors left and right for some photos. The letters are reversed, but the plate is still a plate, and we do not read text |
# | `mosaic` | joins four photos into one, which gives smaller plates and new backgrounds |
# | `close_mosaic` | turns mosaic off for this many final epochs, so training ends on normal photos |
#
# Rotation, shear, perspective, vertical flip, mixup and cutmix are switched off.
#
# If a trained `best.pt` is already saved, the notebook skips training and shows the saved results. Set `RETRAIN = True` in section 0 to train again. That replaces the previous run.

# %%
AUGMENTATION = dict(
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, translate=0.1, scale=0.5, fliplr=0.5,
    mosaic=1.0, close_mosaic=10,
    degrees=0.0, shear=0.0, perspective=0.0, flipud=0.0, mixup=0.0, cutmix=0.0, copy_paste=0.0,
)
TRIAL_IMAGES = 48              # size of the small subset for the trial epoch
ALLOW_FULL_RUN_ON_CPU = False  # True = do the full training on a CPU too (can take hours)

RUNS = OUT / "runs"
TRIAL_YAML = RUNS / "trial_data.yaml"
TRAINING_JSON = OUT / "training_settings.json"
CURVES_PNG = OUT / "training_curves.png"
RESULTS_CSV = OUT / "results.csv"
RUNS.mkdir(parents=True, exist_ok=True)


def file_hash(path):
    """A fingerprint of a file: the same content always gives the same text."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def train_yolo(data_yaml, run_name, epochs, batch):
    """Load the original weights, train, and halve the batch if memory runs out."""
    run_dir = RUNS / run_name
    while True:
        if run_dir.exists():
            shutil.rmtree(run_dir)          # remove the earlier run with the same name
        model = YOLO(str(START_WEIGHTS))    # always a fresh copy of the original weights
        try:
            model.train(
                data=str(data_yaml.resolve()), epochs=epochs, imgsz=TRAIN_SIZE, batch=batch,
                patience=PATIENCE, workers=WORKERS, device=DEVICE, seed=SEED, deterministic=True,
                project=str(RUNS.resolve()), name=run_name, exist_ok=True, **AUGMENTATION,
            )
            return model.trainer, run_dir
        except RuntimeError as error:
            if "out of memory" not in str(error).lower() or batch <= 2:
                raise
            batch //= 2
            print(f"Out of memory. Starting again with batch size {batch}.")
        del model
        torch.cuda.empty_cache()


FULL_RUN = DEVICE != "cpu" or ALLOW_FULL_RUN_ON_CPU
saved = json.loads(TRAINING_JSON.read_text()) if TRAINING_JSON.exists() else {}
have_saved_run = BEST_PT.exists() and RESULTS_CSV.exists() and bool(saved)
only_trial_saved = FULL_RUN and saved.get("run_type") == "short CPU trial"
TRAIN_NOW = RETRAIN or not have_saved_run or only_trial_saved

print("Start weights:", START_WEIGHTS.as_posix())
print("Train now?   ", TRAIN_NOW, "" if TRAIN_NOW else "(using the saved run, set RETRAIN = True to repeat it)")
print("Run type:    ", "full run" if FULL_RUN else "SHORT CPU TRIAL")

# %% [markdown]
# ### Trial epoch on a small subset
# The subset is picked at random from the training photos with seed 42, so it is the same every time. The scores after one epoch on a few photos say nothing about final quality. We only want to see that training runs.

# %%
train_images = sorted(p for p in (DATASET / "images" / "train").iterdir() if p.is_file())
subset = sorted(random.Random(SEED).sample(train_images, min(TRIAL_IMAGES, len(train_images))))
(RUNS / "trial_images.txt").write_text("\n".join(p.resolve().as_posix() for p in subset) + "\n", encoding="utf-8")
TRIAL_YAML.write_text(json.dumps({          # JSON text is also valid YAML
    "path": DATASET.resolve().as_posix(),
    "train": (RUNS / "trial_images.txt").resolve().as_posix(),
    "val": "images/val",
    "names": CLASS_NAMES,
}, indent=2), encoding="utf-8")

weights_hash = file_hash(START_WEIGHTS)
if TRAIN_NOW:
    trial_trainer, trial_dir = train_yolo(TRIAL_YAML, "trial", epochs=1, batch=BATCH)
else:
    print("Trial epoch skipped because a saved run is being used.")

# %% [markdown]
# **Check.** Every subset photo must come from the training split, and the original weights file must be unchanged. If the trial ran, its losses must be ordinary numbers, not `nan`.

# %%
split_of = {Path(str(r.image)).stem: r.split for r in pd.read_csv(MANIFEST).itertuples()}
assert all(split_of[p.stem] == "train" for p in subset), "The trial subset contains a photo from another split"
assert file_hash(START_WEIGHTS) == weights_hash, "The original weights file changed"
print(f"Trial subset: {len(subset)} of {len(train_images)} training photos, all from the training split")
if TRAIN_NOW:
    trial_row = pd.read_csv(trial_dir / "results.csv").rename(columns=str.strip).iloc[-1]
    trial_losses = trial_row[["train/box_loss", "train/cls_loss", "train/dfl_loss"]].astype(float)
    assert np.isfinite(trial_losses).all(), "A trial loss is not a normal number"
    print("Trial losses:", trial_losses.round(3).to_dict())
print("Trial checks passed.")

# %% [markdown]
# ### Main training run
# The function loads the original `yolo11n.pt` again, so this run starts from the same place as the trial did. If the GPU runs out of memory, the batch size is halved and training starts again.
#
# On a computer without a GPU, this cell does only a **short CPU trial** and labels it that way. To do the full training there, set `ALLOW_FULL_RUN_ON_CPU = True` in the settings cell above and run this section again with `RETRAIN = True`.

# %%
if TRAIN_NOW:
    assert file_hash(START_WEIGHTS) == weights_hash
    epochs_requested = EPOCHS if FULL_RUN else 1
    if not FULL_RUN:
        print("SHORT CPU TRIAL: one epoch on the small subset. This is not the finished model.")

    manifest_hash = file_hash(MANIFEST)      # which data split this model is trained on
    start = time.perf_counter()
    trainer, run_dir = train_yolo(
        DATA_YAML if FULL_RUN else TRIAL_YAML, "full" if FULL_RUN else "cpu_trial", epochs_requested, BATCH)
    minutes = (time.perf_counter() - start) / 60

    best_source = run_dir / "weights" / "best.pt"      # where Ultralytics saved it
    shutil.copy2(best_source, BEST_PT)
    shutil.copy2(run_dir / "results.csv", RESULTS_CSV)

    history = pd.read_csv(RESULTS_CSV).rename(columns=str.strip)
    best_row = history.loc[history["metrics/mAP50-95(B)"].idxmax()]
    saved = {
        "run_type": "full run" if FULL_RUN else "short CPU trial",
        "start_weights": START_WEIGHTS.as_posix(),
        "start_weights_sha256": weights_hash,
        "imgsz": TRAIN_SIZE,
        "epochs_requested": epochs_requested,
        "epochs_completed": len(history),
        "best_epoch": int(best_row["epoch"]),
        "patience": PATIENCE,
        "batch_requested": BATCH,
        "batch_used": int(trainer.batch_size),
        "optimizer": type(trainer.optimizer).__name__,
        "device": torch.cuda.get_device_name(0) if DEVICE == 0 else "CPU",
        "mixed_precision": bool(trainer.amp),
        "seed": SEED,
        "deterministic": True,
        "workers": WORKERS,
        "training_images": len(trainer.train_loader.dataset),
        "training_minutes": round(minutes, 2),
        "best_val": {
            "precision": float(best_row["metrics/precision(B)"]),
            "recall": float(best_row["metrics/recall(B)"]),
            "mAP50": float(best_row["metrics/mAP50(B)"]),
            "mAP50_95": float(best_row["metrics/mAP50-95(B)"]),
        },
        "augmentation": AUGMENTATION,
        "best_pt_source": best_source.as_posix(),
        "best_pt": BEST_PT.as_posix(),
        "split_manifest_sha256": manifest_hash,
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
    }
    TRAINING_JSON.write_text(json.dumps(saved, indent=2), encoding="utf-8")
else:
    print("Main training skipped. Results below come from the saved run.")

# %% [markdown]
# **Check.** The table shows the saved settings. The *best epoch* is the one with the highest validation mAP50–95, a score from 0 to 1 that rewards finding plates with well-placed boxes. Section 5 explains it fully. The model from that epoch is saved as `best.pt`, even if later epochs ran.

# %%
display(pd.Series({k: str(v) for k, v in saved.items() if k not in ("augmentation", "best_val")}, name="value").to_frame())
print("Validation scores at the best epoch:", {k: round(v, 4) for k, v in saved["best_val"].items()})
print("Original best.pt:", saved["best_pt_source"])
print("Copy used later: ", BEST_PT.as_posix(), f"({BEST_PT.stat().st_size / 1e6:.1f} MB)")

assert YOLO(str(BEST_PT)).names == CLASS_NAMES, "best.pt has unexpected class names"
if Path(saved["best_pt_source"]).exists():
    assert file_hash(saved["best_pt_source"]) == file_hash(BEST_PT), "The copy differs from the original best.pt"
if saved["split_manifest_sha256"] != file_hash(MANIFEST):
    print("WARNING: the data split changed after this model was trained. Set RETRAIN = True and train again.")
if saved["run_type"] != "full run":
    print("WARNING: SHORT CPU TRIAL. Do not report these scores as the final model.")
print("Checkpoint checks passed.")

# %% [markdown]
# ### Training curves
# A **loss** measures error, so lower is better.
#
# - **Box loss**: how far the predicted boxes are from the labeled boxes.
# - **Class loss**: how well the model tells a plate from background.
# - **DFL loss**: how precisely the box edges are placed.
#
# **How to read them.** If both lines fall, the model is learning. If the training line keeps falling while the validation line rises, the model is starting to memorize the training photos, which is called **overfitting**. Training photos are augmented and validation photos are not, so compare the direction of the lines more than their height. Training loss may also shift when mosaic is turned off.

# %%
history = pd.read_csv(RESULTS_CSV).rename(columns=str.strip)
fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
for ax, key, title in zip(axes.flat, ["box_loss", "cls_loss", "dfl_loss"], ["Box loss", "Class loss", "DFL loss"]):
    ax.plot(history["epoch"], history[f"train/{key}"], "o-", ms=4, label="training")
    ax.plot(history["epoch"], history[f"val/{key}"], "s-", ms=4, label="validation")
    ax.set(title=f"{title} (lower is better)", ylabel="loss")
ax = axes[1, 1]
ax.plot(history["epoch"], history["metrics/mAP50(B)"], "o-", ms=4, label="mAP50")
ax.plot(history["epoch"], history["metrics/mAP50-95(B)"], "s-", ms=4, label="mAP50–95")
ax.set(title="Validation mAP (higher is better)", ylabel="score", ylim=(0, 1))
for ax in axes.flat:
    ax.axvline(saved["best_epoch"], color="gray", ls="--", lw=1, label="best epoch")
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.3)
    ax.legend()
fig.suptitle(f"Training curves: {saved['run_type']}, {saved['epochs_completed']} epoch(s)")
fig.tight_layout()
fig.savefig(CURVES_PNG, dpi=130)
plt.show()

# %% [markdown]
# **Check.** All loss values must be ordinary numbers, and every output file must exist. The printed summary compares the first and last epochs of this run.

# %%
loss_columns = [f"{part}/{key}" for part in ("train", "val") for key in ("box_loss", "cls_loss", "dfl_loss")]
assert np.isfinite(history[loss_columns].to_numpy(dtype=float)).all(), "A loss is not a normal number"
assert len(history) == saved["epochs_completed"]
for path in (BEST_PT, RESULTS_CSV, TRAINING_JSON, CURVES_PNG):
    assert path.exists(), f"Missing {path}"
    print("saved", path.as_posix())
display(history[loss_columns].iloc[[0, -1]].set_axis(["first epoch", "last epoch"]).T.round(3))
if saved["epochs_completed"] < saved["epochs_requested"]:
    print(f"Early stopping ended training after {saved['epochs_completed']} of {saved['epochs_requested']} epochs.")
else:
    print(f"All {saved['epochs_requested']} requested epoch(s) ran, so early stopping was not needed.")
if saved["best_epoch"] == saved["epochs_completed"]:
    print("The best epoch was the last one, so more epochs might still help.")
