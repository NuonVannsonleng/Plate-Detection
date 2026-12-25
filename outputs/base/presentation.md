### Slide 1. The question
- Does running the same trained detector at 640 pixels instead of 416 improve plate localization enough to justify the extra processing time?
- Input: a photo or video frame. Output: a box and a confidence score for each plate.
- One class, `license_plate`. We do not read plate text.

### Slide 2. Data and labels
- Source: Kaggle: andrewmvd/car-plate-detection (CC0: Public Domain)
- Used: 429 images with 467 plates. Excluded: 4 images.
- train: 301 images, 323 plates
- val: 64 images, 71 plates
- test: 64 images, 73 plates
- Photos that look nearly the same stay in one split, so the test stays fair.
- Picture: `outputs/base/label_preview.png`

### Slide 3. Training
- Transfer learning: we started from `weights/yolo11n.pt` and fine-tuned it on plates.
- Run: full run, 20 of 20 epochs at 640 pixels, batch size 8, on NVIDIA GeForce RTX 4060 Laptop GPU, 3.0 minutes.
- Best epoch: 20, with validation mAP50-95 0.562.
- Picture: `outputs/base/training_curves.png`

### Slide 4. Measured results
Validation images, same model at two input sizes:

| Input size | mAP50 | mAP50-95 | Median ms per image |
|---|---|---|---|
| 416 | 0.865 | 0.548 | 8.8 |
| 640 | 0.934 | 0.555 | 9.1 |

- Going from 416 to 640 pixels changed mAP50-95 by +0.007 and the time by +0.2 ms per image.
- Our rule: the difference is less than 0.01, so the faster size wins. We locked **416 pixels**.
- Final test with the locked settings: mAP50 0.847, mAP50-95 0.447.
- At the display threshold 0.40 and IoU 0.50: precision 0.889, recall 0.767 on 64 test images with 73 plates.
- Pictures: `outputs/base/size_comparison.png`, `outputs/base/error_examples.png`

### Slide 5. Road video
- `My_Plate_Demo.mp4` (made when you run `Plate_Detection.ipynb`), model: YOLO11N / COURSE MODEL, 416 pixels, threshold 0.40.
- 139 of 270 frames have at least one box. The most in one frame is 3.
- At 7.68 s the van's plate has a box with confidence 0.55.
- The clip has no labels, so these counts are not accuracy.
- Credit: [Traffic on a cobbled street - soundscape](https://commons.wikimedia.org/wiki/File:Traffic_on_a_cobbled_street_-_soundscape.webm) by Sounds of Changes, Ljubljana, 2019, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Trimmed, muted, transcoded and annotated.

### 30-second demo script
- **0 to 5 s, before playing:** "This is our own trained model on a street video it never saw in training."
- **5 to 13 s, press play:** "Each bright outline is a predicted plate with its confidence score. The dark fill hides the plate text."
- **13 to 25 s, pause at 7.7 s on the van:** "Look at the van. The model put a box on its plate with confidence 0.55. That number is how sure the model is about this one box. It is not our accuracy."
- **25 to 30 s, play to the end:** "Distant plates cover only a few pixels, so the model can miss them."
