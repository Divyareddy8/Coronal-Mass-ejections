"""Chronological running differences with corrupted-image handling."""

from pathlib import Path
import re
import numpy as np
import pandas as pd
from PIL import Image

def timestamp(path):
    m = re.search(r'(\d{8})_(\d{4})', Path(path).stem)
    if not m:
        return pd.NaT
    return pd.to_datetime(
        m[1] + m[2],
        format='%Y%m%d%H%M',
        utc=True,
        errors='coerce'
    )

def build_differences(input_dir, output_dir, max_gap_minutes=45):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    files = []
    for p in Path(input_dir).rglob('*.jpg'):
        t = timestamp(p)
        if pd.notna(t):
            files.append((t, p))

    files.sort(key=lambda item: (item[0], str(item[1])))

    previous = None
    previous_time = None
    manifest = []
    failed = []

    for i, (t, p) in enumerate(files, 1):
        try:
            with Image.open(p) as im:
                im.load()
                a = np.asarray(
                    im.convert('L'),
                    dtype=np.float32
                )
        except Exception as e:
            print("SKIPPING CORRUPTED IMAGE:", p.name, str(e), flush=True)
            failed.append({
                "image_path": str(p),
                "error": str(e)
            })
            previous = None
            previous_time = None
            continue

        if previous is None:
            previous = a
            previous_time = t
            continue

        gap = (t - previous_time).total_seconds() / 60

        if (
            a.shape != previous.shape
            or gap > max_gap_minutes
            or gap <= 0
        ):
            previous = a
            previous_time = t
            continue

        diff = np.clip(a - previous, -100, 100)
        diff = np.uint8(
            np.clip(diff / 200 * 255 + 127.5, 0, 255)
        )

        name = f'{t.strftime("%Y%m%d_%H%M")}_{p.stem}.png'
        output_path = out / name

        Image.fromarray(diff).save(output_path)

        manifest.append({
            "image_path": str(output_path),
            "timestamp": t.isoformat(),
            "source": str(p),
            "previous_time": previous_time.isoformat()
        })

        previous = a
        previous_time = t

        if i % 1000 == 0:
            print(
                f"Processed {i}/{len(files)} images",
                flush=True
            )

    pd.DataFrame(
        manifest,
        columns=[
            "image_path", "timestamp",
            "source", "previous_time"
        ]
    ).to_csv(out / "manifest.csv", index=False)

    pd.DataFrame(
        failed,
        columns=["image_path", "error"]
    ).to_csv(out / "corrupted_images.csv", index=False)

    print("\n========== PREPROCESSING SUMMARY ==========")
    print("Input JPGs:", len(files))
    print("Running differences:", len(manifest))
    print("Corrupted images skipped:", len(failed))
    print("Manifest:", out / "manifest.csv")

    return len(manifest)
