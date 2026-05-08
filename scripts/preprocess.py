"""
CME Image Preprocessor
======================
Reads labeled images from  dataset/<label>/YYYYMMDD_HHMM.jpg
Applies:
  1. Running difference  (frame[t] - frame[t-1])
  2. Circular mask       (occulter + FOV boundary)
  3. Clip + normalize    to [0, 1]
  4. Resize              to MODEL_SIZE × MODEL_SIZE
Writes to  dataset_prep/<label>/YYYYMMDD_HHMM.jpg

Why running difference?
  LASCO coronagraph images are dominated by stable background structures
  (stars, streamer belt). Subtracting the previous frame isolates the
  fast-moving CME front and suppresses everything static, which makes
  the classifier focus on the actual event rather than the background.

Dependencies:  pip install opencv-python numpy tqdm Pillow
"""

import os
import re
import cv2
import numpy as np
from datetime import datetime
from collections import defaultdict
from tqdm import tqdm
from PIL import Image

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
BASE_WORK = "/kaggle/working"

DATASET_FOLDER = f"{BASE_WORK}/dataset"
PREP_FOLDER    = f"{BASE_WORK}/dataset_prep"
MODEL_SIZE      = 224                # px — standard for most pretrained CNNs

# Coronagraph geometry (expressed as fraction of image width/height)
# LASCO C2: inner occulter ≈ 0.14 r, outer FOV ≈ 0.48 r  (of a 1024-px image)
# Adjust if your images are a different size or instrument.
OCCULTER_RADIUS_FRAC = 0.14         # fraction of min(H,W)  — mask pixels inside
FOV_RADIUS_FRAC      = 0.48         # fraction of min(H,W)  — mask pixels outside

# How far back (in sorted order within a label folder) to look for the
# previous frame when computing running difference.
# If no previous frame exists, we use a zero-difference (black) image.
MAX_PREV_FRAMES = 1                  # typically 1 (previous frame only)

# Percentile clipping before normalising — removes hot pixels / cosmic rays
CLIP_LO = 1
CLIP_HI = 99


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def parse_datetime_from_filename(fname: str) -> datetime | None:
    """
    Expected filename format: YYYYMMDD_HHMM.jpg
    Returns None if parsing fails.
    """
    name = os.path.splitext(fname)[0]
    parts = name.split("_")
    try:
        return datetime.strptime(parts[0] + parts[1], "%Y%m%d%H%M")
    except Exception:
        return None


def build_circular_mask(h: int, w: int) -> np.ndarray:
    """
    Returns a float32 mask of shape (h, w):
      1.0 inside the annular region between occulter and FOV edge
      0.0 everywhere else
    """
    cy, cx = h / 2, w / 2
    r_max  = min(h, w) / 2

    r_inner = OCCULTER_RADIUS_FRAC * r_max
    r_outer = FOV_RADIUS_FRAC      * r_max

    Y, X = np.ogrid[:h, :w]
    dist  = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)

    mask = ((dist >= r_inner) & (dist <= r_outer)).astype(np.float32)
    return mask


def load_gray(path: str) -> np.ndarray | None:
    """Load image as float32 grayscale [0, 255]."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return img.astype(np.float32)


def running_difference(current: np.ndarray, previous: np.ndarray | None) -> np.ndarray:
    """
    Compute (current - previous).
    If previous is None, return a zero array (no difference available).
    Shifts range from [-255, 255] → [0, 255] by adding 128 so the result
    can be stored as uint8 and displayed naturally.
    """
    if previous is None:
        diff = np.zeros_like(current, dtype=np.float32)
    else:
        diff = current - previous            # range: [-255, 255]
        diff = diff + 128.0                  # shift to [~0, ~255]
        diff = np.clip(diff, 0, 255)
    return diff.astype(np.float32)


def normalize_and_mask(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    1. Apply mask  (zero out occulter and outside FOV)
    2. Clip to [CLIP_LO, CLIP_HI] percentiles of non-zero pixels
    3. Normalize to [0, 1]
    """
    img = img * mask

    # compute percentiles only over the valid (unmasked) pixels
    valid = img[mask > 0]
    if valid.size == 0:
        return img

    lo = np.percentile(valid, CLIP_LO)
    hi = np.percentile(valid, CLIP_HI)

    if hi - lo < 1e-6:
        return img * 0.0   # all-constant image → return zeros

    img = np.clip(img, lo, hi)
    img = (img - lo) / (hi - lo)   # → [0, 1]
    img = img * mask                # re-apply mask after normalizing

    return img.astype(np.float32)


def save_as_uint8(arr: np.ndarray, path: str):
    """Save float32 [0,1] array as uint8 JPEG."""
    uint8 = (arr * 255).clip(0, 255).astype(np.uint8)
    Image.fromarray(uint8).save(path, quality=95)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  CME Image Preprocessor")
    print("=" * 60)

    # ── Collect images per label ──────────────────────────────────────────────
    # Structure: { label: [(datetime, filepath), ...] sorted by time }
    per_label: dict[str, list[tuple[datetime, str]]] = defaultdict(list)

    for label in os.listdir(DATASET_FOLDER):
        label_dir = os.path.join(DATASET_FOLDER, label)
        if not os.path.isdir(label_dir):
            continue
        for fname in os.listdir(label_dir):
            if not fname.lower().endswith(".jpg"):
                continue
            dt = parse_datetime_from_filename(fname)
            if dt is None:
                print(f"  [skip] could not parse datetime: {fname}")
                continue
            per_label[label].append((dt, os.path.join(label_dir, fname)))

    # Sort by time within each label
    for label in per_label:
        per_label[label].sort(key=lambda x: x[0])

    total_images = sum(len(v) for v in per_label.values())
    print(f"Found {total_images} labeled images across {len(per_label)} classes.")

    os.makedirs(PREP_FOLDER, exist_ok=True)
    stats   = defaultdict(int)
    errors  = 0

    # ── Process each label folder ─────────────────────────────────────────────
    for label, entries in per_label.items():
        out_dir = os.path.join(PREP_FOLDER, label)
        os.makedirs(out_dir, exist_ok=True)

        prev_gray: np.ndarray | None = None   # rolling previous frame
        mask: np.ndarray | None      = None   # built once per label (same size assumed)

        print(f"\n  [{label}]  {len(entries)} images")

        for i, (dt, fpath) in enumerate(tqdm(entries, desc=f"  {label}", leave=False)):

            gray = load_gray(fpath)
            if gray is None:
                print(f"    [skip] could not read: {fpath}")
                errors += 1
                continue

            # Build mask on first image in this label folder
            if mask is None:
                h, w = gray.shape
                mask = build_circular_mask(h, w)

            # ── Step 1: Running difference ────────────────────────────────────
            diff = running_difference(gray, prev_gray)

            # ── Step 2: Normalize + mask ──────────────────────────────────────
            processed = normalize_and_mask(diff, mask)

            # ── Step 3: Resize ────────────────────────────────────────────────
            resized = cv2.resize(
                processed,
                (MODEL_SIZE, MODEL_SIZE),
                interpolation=cv2.INTER_AREA,
            )

            # ── Save ──────────────────────────────────────────────────────────
            fname    = os.path.basename(fpath)
            out_path = os.path.join(out_dir, fname)
            save_as_uint8(resized, out_path)

            stats[label] += 1
            prev_gray = gray   # roll forward

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Preprocessing Summary")
    print("=" * 60)
    for label, count in sorted(stats.items()):
        print(f"  {label:<20}  {count:>5} images saved")
    print(f"  {'Errors':<20}  {errors:>5}")
    print(f"\n  Output written to → {PREP_FOLDER}/")
    print("=" * 60)
    print("Done.")


if __name__ == "__main__":
    main()
