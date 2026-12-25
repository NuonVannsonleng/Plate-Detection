# License plate detection and reading

A course project for *Introduction to AI and Machine Learning*. A small YOLO model finds license plates in photos and video. Our own network, trained from zero, then reads the plate number, the region and the country.

It reads plates from **Japan, South Korea, China and the United States**.

![Plates read in the demo video](outputs/world/video_summary.jpg)

There are two versions:

| | Version 1: find | Version 2: read |
|---|---|---|
| Notebook | `Plate_Detection.ipynb` | `Plate_Reader.ipynb` |
| Training data | a public Kaggle dataset | plates from four countries, drawn by our own code |
| Question | Is 640-pixel input worth the extra time over 416? | Can a network that learned only from drawn plates read real ones? |
| Demo video | made when you run the notebook | `My_World_Plate_Demo.mp4` |

## The demo video

`My_World_Plate_Demo.mp4` puts real street clips from the four countries into one video. For every plate it can read, it shows an enlarged picture, the number, and the region.

We wrote down every plate in the clips that a person can read: 21 plates. The video shows **10 of them with the right number**, 0 with a wrong number, and 11 without a number.

| Country | Readable by eye | Read right | Read wrong | Not shown |
|---|---|---|---|---|
| Japan | 5 | 1 | 0 | 4 |
| South Korea | 4 | 2 | 0 | 2 |
| China | 7 | 4 | 0 | 3 |
| United States | 5 | 3 | 0 | 2 |

We chose these clips because their plates are large enough to read. So the video is a demonstration, not an accuracy score. Faces are blurred.

## Results

All numbers come from the saved notebook runs.

**Version 2: can it read real plates?** Often, but not reliably. It read the whole number right on **37 of 61 real plates (61%)** and named the right country on 58 of 61. The reader learned only from plates that we drew ourselves.

| | Japan | South Korea | China | United States | All four |
|---|---|---|---|---|---|
| Test plates | 16 | 8 | 21 | 16 | 61 |
| Whole number right | 12 | 4 | 10 | 11 | 37 |
| Country right | 16 | 8 | 21 | 13 | 58 |
| Region right, of the plates that show one | 9 of 15 | 4 of 5 | 17 of 21 | 7 of 16 | 37 of 57 |
| Shown on screen | 13 | 6 | 18 | 10 | 47 |
| Shown and right | 12 | 4 | 9 | 7 | 32 |
| Found by YOLO in the full photo | 13 | 7 | 17 | 7 | 44 |
| Found, and whole number right | 8 | 4 | 12 | 6 | 30 |

"Shown on screen" means the reader was at least 50% sure of every character. A number on screen can still be wrong.

![Every test plate and what the reader said](outputs/reader/test_readings.jpg)

**Version 1: is 640 pixels worth it over 416? No, by our rule.** Validation mAP50-95 was 0.555 at 640 and 0.548 at 416. The gap is under our 0.01 limit, so we locked the faster size. The final test on 64 Kaggle photos gave mAP50 0.847, mAP50-95 0.447, precision 0.889 and recall 0.767.

## What the plates look like

The formats, letters and colours of all four countries, with sources, are in [docs/PLATES.md](docs/PLATES.md).

![Drawn plates](docs/plate_catalogue.png)

These plates were drawn by our code with random numbers. They are not real cars.

## Run it

You need Python 3.12. An NVIDIA GPU is recommended for training, but the saved weights also run on a CPU.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
jupyter notebook
```

Without an NVIDIA GPU, skip the third line.

**Read your own file.** The result is saved next to it as `NAME_read`:

```powershell
python read_plate.py my_photo.jpg
```

```powershell
python read_plate.py my_video.mp4
```

**Version 1** needs the Kaggle photos, which are not in this repository. Download them from [Car License Plate Detection](https://www.kaggle.com/datasets/andrewmvd/car-plate-detection), save the zip as `data/downloads/car-plate-detection.zip`, and unpack it:

```powershell
python -m zipfile -e data/downloads/car-plate-detection.zip data/raw/car-plate-detection
```

Then open `Plate_Detection.ipynb` and choose *Run All*.

**Version 2** needs the test photos. This downloads them from Wikimedia Commons:

```powershell
python world/get_media.py photos
```

Then open `Plate_Reader.ipynb` and choose *Run All*. To make the demo video again, run `python world/get_media.py` and then `python world/demo.py`. Training again also needs version 1 to have run once, because it uses its Kaggle photos.

The program writes Korean, Japanese and Chinese letters with fonts that come with Windows.

## Files

| Path | What it is |
|---|---|
| `read_plate.py` | finds and reads plates in a photo or video |
| `world/plates.py` | draws plates of the four countries |
| `world/reader.py`, `reader_data.py`, `train_reader.py` | our reading network, its drawn training plates, and its training |
| `world/compose.py`, `train_detector.py` | puts drawn plates into street photos and trains the plate finder |
| `world/test.py`, `test_plates.csv` | the test on real photos, with the true text and photo credits |
| `world/demo.py`, `clips.json` | makes the demo video, with the source of every clip |
| `world/get_media.py` | downloads the test photos and clips |
| `outputs/` | weights, scores and charts |
| `outputs/base/presentation.md` | slide text for version 1 |
| `notebook_src/` | the notebooks as plain text sections |

## Limits

- **The test is small and not independent.** It has 61 plates, and we looked at them after every training stage to improve our drawings. The scores are probably a little too good. The same is true for the clips, whose readings we looked at twice before the last training stage.
- **A clear 3 is often read as 5,** mostly on Chinese and Korean plates, and similar letters are mixed up, such as O and 0. A number on screen can be wrong: 15 of the 47 numbers shown in the test were.
- **The true texts were written by an AI assistant** (Claude) from enlarged photos. A person should check some of them.
- **The American test plates are not typical.** Many are personal plates from car shows, because few open photos show ordinary ones.
- **The drawings are simplified.** Rare types such as diplomatic, military and temporary plates are missing or incomplete.
- **Small, blurred or very slanted plates** are found but not read, or missed.
- Version 1 was tested on only 64 photos and trained once with one random seed.

## Credits

- **Demo clips**, all from Wikimedia Commons, muted, trimmed, faces blurred and annotated:
  - [Traffic on Meiji-dori in Jingumae, Shibuya](https://commons.wikimedia.org/wiki/File:Traffic_on_Meiji-dori_in_Jingumae%2C_Shibuya%2C_Tokyo.webm) by Syced, [CC0](https://creativecommons.org/publicdomain/zero/1.0/)
  - [Ambulance - Tokyo area - 2016-9-10](https://commons.wikimedia.org/wiki/File:Ambulance_-_Tokyo_area_-_2016-9-10.webm) by Nesnad, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
  - [2020-04-16 Wonju road driving](https://commons.wikimedia.org/wiki/File:2020-04-16_%EC%9B%90%EC%A3%BC%EC%8B%9C_%EB%8F%84%EB%A1%9C%EC%A3%BC%ED%96%89.webm) by Choi Kwang-mo, [CC0](https://creativecommons.org/publicdomain/zero/1.0/)
  - [244-Road Bus, Shenyang 20190427](https://commons.wikimedia.org/wiki/File:244-Road_Bus%2C_Shenyang_20190427_121906002.webm) by Tomskyhaha, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
  - [244-Road Bus, Shenyang 20190508](https://commons.wikimedia.org/wiki/File:244-Road_Bus%2C_Shenyang_20190508_180231.webm) by Tomskyhaha, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
  - [Street traffic in San Francisco (2011)](https://commons.wikimedia.org/wiki/File:Street_traffic.webm) by YouTube Editor, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
- **The demo video** contains CC BY-SA material, so the video as a whole is shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- **Test photos:** the Wikimedia Commons authors listed in [world/test_plates.csv](world/test_plates.csv). The picture of test readings above shows small cut-outs of them.
- **Road video for version 1:** [Traffic on a cobbled street - soundscape](https://commons.wikimedia.org/wiki/File:Traffic_on_a_cobbled_street_-_soundscape.webm) by Sounds of Changes, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
- **Kaggle photos:** [Car License Plate Detection](https://www.kaggle.com/datasets/andrewmvd/car-plate-detection). The page says CC0, but some photos carry other sites' watermarks, so we do not republish the dataset.
- **Model:** [Ultralytics YOLO11n](https://github.com/ultralytics/ultralytics), AGPL-3.0.

Please use this project for learning. Do not use it to identify people or track vehicles.
