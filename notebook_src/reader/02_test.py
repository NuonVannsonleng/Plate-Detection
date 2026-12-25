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
# The reader reports how sure it is of its weakest character. A number is only shown on screen if that value is at least 0.50.

# %%
total = result.loc["All four"]
print(f"Shown on screen: {total['shown on screen']} of {total['plates']} plates. Fully right: {total['shown and right']} of those {total['shown on screen']}.")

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
