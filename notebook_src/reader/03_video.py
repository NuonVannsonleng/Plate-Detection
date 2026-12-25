# %% [markdown]
# ## 6. Video from four countries
# The program follows each plate through a clip. Every frame votes on the text, and large, sharp frames count more, so the text does not jump around. Frames that show only a part of the plate are left out. A box needs to be seen in at least 5 frames with an average confidence of 0.60, which removes most signs. If a plate is missed for a moment, its box is kept in place.
#
# Green boxes were read. A question mark stands for a character the reader is not sure of. On Japanese plates only the large digits are shown if the small characters are unclear. Yellow boxes were found, but too little of the number is sure to show it.
#
# We chose these clips because their plates are readable, so the video is a demonstration and not a measure of accuracy. Faces of people are blurred. Who filmed each clip is written in the video and in `world/clips.json`.
#
# `world/video_truth.csv` lists the plates in the clips that we could read by eye (written down by an AI assistant before the reader saw them). We looked at the readings of these clips several times and each time improved the training plates or the program, so this is not an independent test either. The next cell compares them with what the video shows.
#
# It also shows the finished video. To make it again, run `python world/get_media.py` and then `python world/demo.py`.

# %%
VIDEO = Path("My_World_Plate_Demo.mp4")
display(pd.DataFrame(json.loads(Path("world/clips.json").read_text(encoding="utf-8")))[["country", "place", "credit"]])
display(pd.DataFrame(json.loads(Path("outputs/world/video_readings.json").read_text(encoding="utf-8"))))
seen = real_test.check_video()
seen.to_csv("outputs/world/video_check.csv", index=False, encoding="utf-8")
print(f"Plates in the clips that a person can read: {len(seen)}. Shown with the right number: {(seen['result'] == 'right').sum()}, "
      f"right with some question marks: {(seen['result'] == 'right in part').sum()}, with a wrong number: {(seen['result'] == 'wrong').sum()}, not shown: {(seen['result'] == 'not shown').sum()}")
display(seen)
capture = cv2.VideoCapture(str(VIDEO)); frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
print("Frames:", frames, "| size:", int(capture.get(3)), "x", int(capture.get(4)), "| frames per second:", capture.get(5))
capture.set(cv2.CAP_PROP_POS_FRAMES, frames - 60); last = capture.read()[1]
display(Video(VIDEO.as_posix(), embed=False, width=820, html_attributes="controls muted"))
display(ShowImage(data=cv2.imencode(".jpg", cv2.resize(last, (1120, 630), interpolation=cv2.INTER_AREA))[1].tobytes(), width=820))

# %% [markdown]
# ## 7. Read your own photo
# Save a photo as `my_photo.jpg` in this folder and run the next cell. You can also run `python read_plate.py my_photo.jpg` or `python read_plate.py my_video.mp4` in a terminal.

# %%
MY_PHOTO = Path("my_photo.jpg")
if MY_PHOTO.is_file():
    image = cv2.imread(str(MY_PHOTO))
    for box, reading in read_plate.read_photo(models, image):
        print(" | ".join(describe(reading)))
        read_plate.draw(image, box, reading)
    display(ShowImage(data=cv2.imencode(".jpg", image)[1].tobytes(), width=820))
else:
    print("No my_photo.jpg found.")
