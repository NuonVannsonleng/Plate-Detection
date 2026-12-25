# %% [markdown]
# ## 1. Training plates
# We have almost no real plates with known text, so we draw them with our own code. The number is random. Each picture is tilted, blurred, shrunk, badly lit and compressed, so that it looks like a small cut-out from a photo.
#
# The reader never trains on a real plate, so every real plate in section 3 is new to it.

# %%
from reader_data import sample

fig, axes = plt.subplots(5, 6, figsize=(15, 8))
for n, ax in enumerate(axes.flat):
    img, codes = sample(n, seed=7)
    text = "".join(CHARS[c - 1] for c in codes[:-2] if c)
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); ax.axis("off")
    ax.set_title(f"{text}\n{COUNTRIES[codes[-1]] or 'other country'}", fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "training_plates.jpg", dpi=75); plt.show()

# %% [markdown]
# ## 2. Our network
# **Convolutions** turn the cut-out into a small grid of features. Then learned questions look at that grid with attention: "what is character 1?" up to character 9, "which region?" and "which country?". All weights start as random numbers.

# %%
model = PlateReader()
print(f"{sum(p.numel() for p in model.parameters()):,} weights, {len(CHARS)} characters, {len(REGIONS) - 1} named regions")
for name, part in model.named_children():
    print(f"  {name:10} {sum(p.numel() for p in part.parameters()):>10,}  {type(part).__name__}")

# %% [markdown]
# We trained in seven stages, because our first drawings were not good enough. After each stage we tried the reader on the real plates and looked at its mistakes:
#
# 1. **First drawings.** The letters were too thick and too close together.
# 2. **Thinner letters with more space.** Better, but only a few fonts, so a clear 3 was still read as 5.
# 3. **About 40 letter styles with rounded strokes,** like letters that are stamped in metal. We also added the rule that Chinese plates do not use I and O.
# 4. **Sharper pictures.** Our practice pictures were softer than real photos. We added metal edges, plate frames and camera sharpening. In the video clips the Korean letter was never read, because we drew it too wide, so we also made it narrower.
# 5. **A mistake in our code.** A wide plate has few pixels from top to bottom, but our practice pictures gave every plate the same height. Large, clear views of Korean plates were therefore read worse than small ones. We corrected the shape, and also how large cut-outs are shrunk.
# 6. **Dashcam pictures.** Clear plates in the Korean clips were still not read. We made the practice pictures softer, over-sharpened and with smeared colours, and the Korean letters bolder.
# 7. **The right 3.** On Korean and Chinese plates the 3 has a flat top. None of our fonts has that shape, so the reader took a real 3 for a 5. We drew the correct 3 ourselves, and most of these mistakes disappeared.

# %%
if RETRAIN or not (OUT / "plate_reader.pt").is_file():
    !{sys.executable} world/train_detector.py
    !{sys.executable} world/reader_data.py 120000 1
    !{sys.executable} world/train_reader.py 24
display(pd.Series(json.loads((OUT / "training_settings.json").read_text())).to_frame("reader"))
log = pd.read_csv(OUT / "training_log.csv")
STAGES = [(1, "first drawings"), (15, "thinner letters"), (30, "40 letter styles"), (46, "sharper"), (60, "right shape"), (71, "dashcam"), (87, "flat 3")] if len(log) > 30 else []
fig, ax = plt.subplots(figsize=(8, 4))
for column, label, colour in (("drawn_country", "country", "#3a8f5c"), ("drawn_region", "region", "#7aa6d8"), ("drawn_whole_number", "whole number", "#c8452f")):
    ax.plot(log["epoch"], log[column], color=colour, label=label)
for start, label in STAGES:
    ax.axvline(start - .5, color="#888", ls=":"); ax.text(start - .3, .03, label, color="#666", fontsize=9)
ax.set(title="Reading drawn plates it did not train on", xlabel="epoch", ylabel="share right", ylim=(0, 1)); ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="lower right"); plt.tight_layout(); plt.savefig(OUT / "training_curves.png", dpi=110); plt.show()

# %% [markdown]
# Many drawn plates are blurred beyond reading on purpose, so the lines cannot reach 1.
