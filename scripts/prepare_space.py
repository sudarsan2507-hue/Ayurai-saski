"""Build-time preparation for the Space: sample tongue photos (MIT dataset),
the warm-light calibration sample, the colour classifier and the embedding cache.
Keeps binaries out of the repository.
"""
import io
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
V = ROOT / "data" / "vision"
S = V / "samples"
S.mkdir(parents=True, exist_ok=True)
BASE = "https://huggingface.co/datasets/TongueProjectTCM/color-classification-opensource/resolve/main/data/"
for split in ("validation", "train"):
    p = V / ("tongue_val.parquet" if split == "validation" else "tongue_train.parquet")
    if not p.exists():
        subprocess.run(["curl", "-fsSL", "--retry", "5", "-o", str(p), BASE + split + "-00000-of-00001.parquet"], check=True)

va = pd.read_parquet(V / "tongue_val.parquet")
for i in (0, 5, 10):
    im = Image.open(io.BytesIO(va.image[i]["bytes"])).convert("RGB")
    im.thumbnail((1200, 1200))
    im.save(S / f"t{i:02d}.jpg", quality=90)

# warm-light scene with a white reference card (simulated, for the calibration demo)
t = cv2.resize(cv2.imread(str(S / "t10.jpg")), (700, 700))
canvas = np.full((1100, 1100, 3), (120, 150, 190), np.uint8)
mask = cv2.cvtColor(t, cv2.COLOR_BGR2GRAY) > 18
roi = canvas[250:950, 200:900]
roi[mask] = t[mask]
cv2.rectangle(canvas, (870, 60), (1060, 250), (235, 235, 235), -1)
warm = np.clip(canvas.astype(np.float32) * np.array([0.72, 0.92, 1.15]), 0, 255).astype(np.uint8)
cv2.imwrite(str(S / "warm_light_with_card.jpg"), warm)

# colour classifier (trained on the MIT set) and the dense-retrieval embedding cache
if not (V / "tongue_colour_clf.pkl").exists():  # the committed classifier is kept as published
    subprocess.run([sys.executable, str(ROOT / "bench" / "train_tongue_clf.py")], check=True)
from saksi.retrieval import Retriever  # noqa: E402
Retriever(use_rerank=False)
for p in V.glob("*.parquet"):
    p.unlink()
print("space prepared")
