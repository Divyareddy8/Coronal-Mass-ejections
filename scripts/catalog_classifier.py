"""
CME Catalog Image Classifier
============================
Step 1: Parse CME catalog (datetime, angular_width, speed, remarks)
Step 2: Assign labels from Remarks
Step 3: Expand labels to nearby images within time window
Step 4: Threshold fallback for unmapped images
Step 5: Forward propagation smoothing
"""

import os
import re
import shutil
import pandas as pd
from datetime import datetime, timedelta

# ─────────────────────────────────────────────
# CONFIG — tweak these
# ─────────────────────────────────────────────
BASE_INPUT = "/kaggle/input/datasets/divyasiddavatam/cmeprojectpe/CME"
BASE_WORK  = "/kaggle/working"

CATALOG_FILE   = f"{BASE_INPUT}/cme_catalog.csv"
IMAGES_FOLDER  = f"{BASE_INPUT}/all_images"
DATASET_FOLDER = f"{BASE_WORK}/dataset"

TIME_WINDOW_MIN   = 15       # ±15 min around each CME event
FORWARD_PROP_MIN  = 60       # propagate label forward up to 60 min after CME

# Threshold fallback (used when no CME window matches)
THRESH_HALO          = 360   # Angular width (full halo)
THRESH_PARTIAL_HALO  = 120
THRESH_WIDE          = 60
THRESH_NARROW        = 20

SPEED_FAST = 500             # km/s — used together with width for better labels


# ─────────────────────────────────────────────
# STEP 1 — Parse CME catalog
# ─────────────────────────────────────────────
def parse_catalog(filepath):
    """
    CSV layout (after 3 header rows):
      col 0  : Date  (1996/01/11)
      col 1  : "HH:MM:SS  PA  Width  LinearSpeed  ..."
      col 2  : 2nd-order speeds + accel
      col 3  : Mass
      col 4  : Kinetic Energy
      col 5  : MPA
      col 6+ : Remarks (may spill across columns)
    """
    df_raw = pd.read_csv(filepath, skiprows=3, header=None, dtype=str)

    records = []

    for _, row in df_raw.iterrows():
        try:
            date_str = str(row[0]).strip()

            # --- extract time (HH:MM:SS) ---
            col1 = str(row[1]) if pd.notna(row[1]) else ""
            time_match = re.search(r"(\d{2}:\d{2}:\d{2})", col1)
            if not time_match:
                continue
            time_str = time_match.group(1)

            dt = datetime.strptime(f"{date_str} {time_str}", "%Y/%m/%d %H:%M:%S")

            # --- extract numbers from col1 after the time ---
            after_time = col1[time_match.end():].strip()
            nums = re.findall(r"[\d.]+", after_time)
            # layout: PA  Width  LinearSpeed  [extra...]
            pa            = int(nums[0])   if len(nums) > 0 else None
            angular_width = int(nums[1])   if len(nums) > 1 else 0
            linear_speed  = float(nums[2]) if len(nums) > 2 else 0.0

            # --- collect remarks from col 6 onwards ---
            remark_parts = [
                str(row[c]) for c in range(6, len(row))
                if pd.notna(row[c]) and str(row[c]).strip() not in ("", "nan")
            ]
            remarks = " ".join(remark_parts).strip()

            records.append({
                "datetime":      dt,
                "pa":            pa,
                "angular_width": angular_width,
                "linear_speed":  linear_speed,
                "remarks":       remarks,
            })

        except Exception as e:
            print(f"  [skip row] {e}")
            continue

    catalog = pd.DataFrame(records).sort_values("datetime").reset_index(drop=True)
    print(f"Parsed {len(catalog)} valid CME events from catalog.")
    return catalog


# ─────────────────────────────────────────────
# STEP 2 — Assign labels from Remarks
# ─────────────────────────────────────────────
def label_from_remarks(remarks: str) -> str | None:
    """
    Returns a label if remarks contain a keyword, else None.
    Priority order matters — check most specific first.
    """
    t = remarks.lower()

    if "partial halo" in t:
        return "Partial_Halo"
    if "halo" in t:
        return "Halo"
    if "very poor event" in t:
        return "Very_Poor"
    if "poor event" in t:
        return "Poor"

    return None   # No label from remarks → fall through to thresholds


# ─────────────────────────────────────────────
# STEP 4 — Threshold fallback label
# ─────────────────────────────────────────────
def label_from_thresholds(angular_width: float, linear_speed: float) -> str:
    """
    Assign a label purely from physical parameters.
    Adjust thresholds in CONFIG above.
    """
    w = angular_width
    v = linear_speed

    if w >= THRESH_HALO:
        return "Halo"
    if w >= THRESH_PARTIAL_HALO:
        return "Partial_Halo"
    if w >= THRESH_WIDE and v >= SPEED_FAST:
        return "Poor"          # fast + moderately wide → at least Poor
    if w >= THRESH_WIDE:
        return "Very_Poor"
    if w >= THRESH_NARROW:
        return "Unknown"

    return "Unknown"


# ─────────────────────────────────────────────
# STEP 3 + 5 — Build image → label mapping
# ─────────────────────────────────────────────
def build_image_label_map(catalog: pd.DataFrame, image_datetimes: list[datetime]) -> dict:
    """
    For each image datetime, find its label:
      1. Check if image falls within ±TIME_WINDOW_MIN of a CME
         → use that CME's remarks-label (or threshold label if no remarks-label)
      2. Check if image falls within FORWARD_PROP_MIN after a CME (smoothing)
         → propagate that CME's label
      3. Otherwise → pure threshold fallback (needs image's own parameters — 
         we don't have those for raw JPEGs, so mark "Unknown")
    """
    time_window = timedelta(minutes=TIME_WINDOW_MIN)
    fwd_window  = timedelta(minutes=FORWARD_PROP_MIN)

    # Pre-compute each CME's label (remarks first, then threshold)
    catalog = catalog.copy()
    catalog["label"] = catalog.apply(
        lambda r: label_from_remarks(r["remarks"]) or
                  label_from_thresholds(r["angular_width"], r["linear_speed"]),
        axis=1
    )

    label_map = {}

    for img_dt in image_datetimes:

        assigned = None

        # ── Priority 1: inside ±TIME_WINDOW of any CME ──────────────────────
        # If multiple CMEs qualify, pick the nearest one
        close = catalog[
            (catalog["datetime"] - img_dt).abs() <= time_window
        ].copy()
        if not close.empty:
            close["delta"] = (close["datetime"] - img_dt).abs()
            nearest = close.sort_values("delta").iloc[0]
            assigned = nearest["label"]

        # ── Priority 2: forward propagation ─────────────────────────────────
        # Image is after a CME and within FORWARD_PROP_MIN
        if assigned is None:
            past = catalog[
                (catalog["datetime"] <= img_dt) &
                (img_dt - catalog["datetime"] <= fwd_window)
            ]
            if not past.empty:
                # Take the most recent CME before the image
                nearest = past.sort_values("datetime").iloc[-1]
                assigned = nearest["label"]

        # ── Priority 3: pure threshold fallback ─────────────────────────────
        # Images have no angular_width info → "Unknown"
        if assigned is None:
            assigned = "Unknown"

        label_map[img_dt] = assigned

    return label_map


# ─────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  CME Catalog Image Classifier")
    print("=" * 55)

    # Step 1 — parse catalog
    catalog = parse_catalog(CATALOG_FILE)

    # Step 2 labels are applied inside build_image_label_map via label_from_remarks

    # Collect all images and parse their datetimes
    all_files = [f for f in os.listdir(IMAGES_FOLDER) if f.endswith(".jpg")]
    print(f"Found {len(all_files)} images.")

    image_dt_map = {}   # filename → datetime

    for fname in all_files:
        try:
            name  = fname.split(".")[0]
            parts = name.split("_")
            # Expected filename format: YYYYMMDD_HHMM.jpg
            img_dt = datetime.strptime(parts[0] + parts[1], "%Y%m%d%H%M")
            image_dt_map[fname] = img_dt
        except Exception as e:
            print(f"  [skip] {fname}: {e}")

    # Steps 3 + 5 — build label map
    unique_dts  = list(set(image_dt_map.values()))
    label_map   = build_image_label_map(catalog, unique_dts)

    # Copy images into dataset/label/ folders
    os.makedirs(DATASET_FOLDER, exist_ok=True)

    stats = {}
    errors = 0

    for fname, img_dt in image_dt_map.items():
        label  = label_map.get(img_dt, "Unknown")
        target = os.path.join(DATASET_FOLDER, label)
        os.makedirs(target, exist_ok=True)

        try:
            shutil.copy(
                os.path.join(IMAGES_FOLDER, fname),
                os.path.join(target, fname),
            )
            stats[label] = stats.get(label, 0) + 1
            print(f"  {fname}  →  {label}")
        except Exception as e:
            print(f"  [error] {fname}: {e}")
            errors += 1

    # Summary
    print("\n" + "=" * 55)
    print("  Classification Summary")
    print("=" * 55)
    for label, count in sorted(stats.items()):
        print(f"  {label:<20} {count:>5} images")
    print(f"  {'Errors':<20} {errors:>5}")
    print(f"  {'Total processed':<20} {sum(stats.values()):>5}")
    print("=" * 55)
    print("Done.")


if __name__ == "__main__":
    main()