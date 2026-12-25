# %% [markdown]
# # Vehicle license plate detection
# **Base version: trained on the Kaggle Car License Plate Detection dataset**
#
# Given a photo or video frame, this notebook finds every visible license plate and draws a box with a confidence score. There is one class, `license_plate`.
#
# **Research question.** Does running the same trained detector at 640 pixels instead of 416 improve plate localization enough to justify the extra processing time?
#
# Run the cells in order with Python 3.11 or 3.12. Install packages first, in a terminal:
#
# ```
# pip install -r requirements.txt
# ```
#
# For an NVIDIA GPU, install the CUDA build of PyTorch before that, as shown in `README.md`.

# %% [markdown]
# ## 0. Setup and configuration
# All paths and settings live in this one cell. The seed is fixed at 42 so the split and the training run can be repeated.

# %%
from pathlib import Path
import hashlib, json, os, random, shutil, subprocess, sys, time, urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

import cv2
import imagehash
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import ultralytics
from IPython.display import Image as ShowImage, Video, display
from PIL import Image
from ultralytics import YOLO

SEED = 42
CLASS_NAMES = {0: "license_plate"}

ROOT = Path.cwd()
RAW = Path("data/raw/car-plate-detection")      # images/ and annotations/ (never modified)
DATASET = Path("data/processed/base")           # images/{train,val,test} + labels/{train,val,test}
OUT = Path("outputs/base")                      # everything this notebook produces
DATA_YAML = DATASET / "data.yaml"
MANIFEST = OUT / "split_manifest.csv"
START_WEIGHTS = Path("weights/yolo11n.pt")      # COCO-pretrained starting point
BEST_PT = OUT / "best.pt"                       # copy of the best validation checkpoint
SETTINGS_JSON = OUT / "locked_settings.json"    # {"imgsz": int, "threshold": float}
VIDEO_IN = Path("Road_Traffic.mp4")
VIDEO_OUT = Path("My_Plate_Demo.mp4")

TRAIN_SIZE, EPOCHS, PATIENCE, BATCH, WORKERS = 640, 20, 8, 8, 0
SIZES = (416, 640)                              # the two inference sizes we compare
NMS_IOU, EVAL_CONF, MAX_DET = 0.7, 0.001, 300   # same post-processing for both sizes
RETRAIN = False                                 # True = train again even if best.pt exists

DEVICE = 0 if torch.cuda.is_available() else "cpu"
OUT.mkdir(parents=True, exist_ok=True)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# %% [markdown]
# **Check.** Python should be 3.11 or 3.12. If the last line says CPU, training still works but takes much longer.

# %%
print("Python      ", sys.version.split()[0])
for name, mod in [("ultralytics", ultralytics), ("torch", torch), ("opencv", cv2), ("numpy", np), ("pandas", pd)]:
    print(f"{name:12}", mod.__version__)
print("Device      ", torch.cuda.get_device_name(0) if DEVICE == 0 else "CPU")
if sys.version_info[:2] not in [(3, 11), (3, 12)]:
    print("WARNING: this notebook was tested on Python 3.12.")
