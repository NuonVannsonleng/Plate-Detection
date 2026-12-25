# %% [markdown]
# ## 3. Test on real plates
# The test photos come from Wikimedia Commons. The true text was written down by an AI assistant (Claude) from enlarged photos, and unreadable plates were left out, so a person should check some of them in `world/test_plates.csv`. That file also names every photographer.
#
# First we cut out each plate at its labelled box, so this measures reading alone. We looked at these plates after every training stage (see section 2) and changed our drawings because of what we saw. So this is **not an independent test**, and the scores are probably a little too good.

# %%
if not real_test.PHOTOS.is_dir():
    raise SystemExit("The test photos are missing. Run: python world/get_media.py")
models = read_plate.load_models()
test = real_test.compare(models[1], DEVICE)
result = real_test.summary(test)
test.to_csv(OUT / "test_readings.csv", index=False, encoding="utf-8")
display(result.T)

# %%
photos = real_test.truth()
fig, axes = plt.subplots(-(-len(test) // 8), 8, figsize=(18, 2.1 * -(-len(test) // 8)))
for ax in axes.flat:
    ax.axis("off")
for ax, t, p in zip(axes.flat, test.itertuples(), photos.itertuples()):
    image = cv2.imread(str(real_test.PHOTOS / p.photo))
    crop = image[max(0, int(p.y0)):int(p.y1), max(0, int(p.x0)):int(p.x1)]
    ax.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    ax.set_title(f"{t.read_number or '(nothing)'}\n{t.read_region or t.read_country}", fontsize=10, color="#1c7a3d" if t.read_number == t.number else "#c8332a")
plt.tight_layout(); plt.savefig(OUT / "test_readings.jpg", dpi=70); plt.show()
print("Green: the whole number is right. Red: at least one character is wrong.")

# %% [markdown]
# ### When can we trust a reading?
# The reader reports how sure it is of every character. If the weakest one is at least 0.50, the whole number is shown. Otherwise the characters it is sure of are shown (at least 0.60) and the others become a question mark, such as `59? 7031`. On Japanese plates only the large digits are shown then, such as `72-17`. If too much is missing, nothing is shown.

# %%
total = result.loc["All four"]
print(f"Shown on screen: {total['shown on screen']} of {total['plates']} plates. Fully right: {total['shown and right']} of those {total['shown on screen']}.")
print(f"Shown in part: {total['shown in part']} plates. Every shown character right: {total['in part, all of it right']} of those {total['shown in part']}.")

# %% [markdown]
# ## 4. Find and read together
# Now the whole chain runs on the full photos. A plate counts only if YOLO finds it *and* every character is right.

# %%
chain = real_test.find_and_read(models)
by_country = chain.groupby("country", sort=False)[["found", "found_and_right"]].sum().astype(int).assign(plates=chain.groupby("country", sort=False).size())
by_country.loc["All four"] = by_country.sum()
display(by_country)
metrics = result.join(by_country[["found", "found_and_right"]])
(OUT / "test_metrics.json").write_text(json.dumps(metrics.astype(int).to_dict("index"), indent=1), encoding="utf-8")

# %% [markdown]
# ## 5. Does it find every plate on a busy street?
# Our first finder looked once at the whole picture. A far car has a plate only 15 to 40 pixels wide, and shrinking the picture made it vanish. On a street full of cars it found less than half of the plates. We changed two things:
#
# - **It looks at every vehicle.** Each one is cut out, enlarged and searched again.
# - **It practised on streets.** The new training pictures show many small cars, blurred far cars and dark scenes. They also show signs that are not plates.
#
# To measure this, we marked every plate at least 14 pixels wide in 20 frames of the demo clips: 88 plates (`world/video_frames.csv`). The marks were made by an AI assistant (Claude). We used these same frames, together with the Kaggle validation photos, to choose the confidence limits, so this is **not an independent test**.

# %%
CHECK = Path("outputs/world/find_check.csv")
if Path("data/video").is_dir():
    frames = real_test.check_frames(lambda image: read_plate.find(models, image, street=True))
    frames.to_csv(CHECK, index=False)
else:
    print("The clips are missing, so this is the saved result. To run it again: python world/get_media.py")
    frames = pd.read_csv(CHECK)
table = frames.assign(country=frames["clip"].str.split("_").str[0]).groupby("country", sort=False)[["plates", "found", "not_a_plate"]].sum()
table.loc["all four"] = table.sum()
display(table)
print("Our first finder, on the same frames: 38 of 88 plates, and 3 boxes that were not plates.")
print(f"Now: {table.loc['all four', 'found']} of {table.loc['all four', 'plates']} plates, and {table.loc['all four', 'not_a_plate']} boxes that were not plates.")
