# %% [markdown]
# # Reading license plates from four countries
# **Version 2: Japan, South Korea, China and the United States**
#
# Version 1 finds *where* a plate is. This version also says what is on it:
#
# 1. the **plate number**
# 2. the **region**: issuing office, province or state, when the plate shows one
# 3. the **country**
#
# It works in three steps:
#
# 1. YOLO11n, trained by its makers on everyday objects, finds the cars, buses, trucks and motorcycles.
# 2. A second YOLO11n, which we trained on plates, looks for plates in the whole picture and then again in an enlarged view of every vehicle.
# 3. Our own network, which we designed and trained **from zero**, reads each plate.
#
# **Question.** Can a network that learned only from plates we drew ourselves read real plates from four countries?
#
# What the plates look like and where we learned it is in [docs/PLATES.md](docs/PLATES.md).

# %% [markdown]
# ## 0. Setup

# %%
import json, sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import Image as ShowImage, Video, display

sys.path.insert(0, "world")
import read_plate
import test as real_test
from reader import CHARS, COUNTRIES, REGIONS, PlateReader, describe, load_reader

plt.rcParams["font.family"] = ["Malgun Gothic", "Yu Gothic", "Microsoft YaHei"]       # fonts with Korean, Japanese and Chinese letters
OUT = Path("outputs/reader")
RETRAIN = False                  # True = draw new plates and train both networks again (about two hours on our GPU)
DEVICE = read_plate.DEVICE
print("Device:", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU")
