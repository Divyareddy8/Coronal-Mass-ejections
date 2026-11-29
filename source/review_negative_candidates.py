from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw

BASE = Path("/mnt/divya/CME_Research")
OUT = BASE / "manifests/binary/review"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    BASE / "manifests/binary/negative_candidates.csv"
)

samples = []

for split, group in df.groupby("split"):

    group = group.sample(
        frac=1, random_state=42
    ).drop_duplicates("date")

    sample = group.head(120).copy()
    samples.append(sample)

if not samples:
    raise SystemExit("No negative candidates found")

sample = pd.concat(samples).reset_index(drop=True)

sample["review_id"] = [
    f"NEG_{i:05d}" for i in range(len(sample))
]

sample["human_label"] = ""
sample["review_notes"] = ""

sample.to_csv(
    OUT / "review_manifest.csv",
    index=False
)

COLS = 5
ROWS = 4
CELL_W = 220
CELL_H = 245
PER_PAGE = COLS * ROWS

for start in range(0, len(sample), PER_PAGE):

    page = sample.iloc[start:start + PER_PAGE]

    canvas = Image.new(
        "RGB",
        (COLS * CELL_W, ROWS * CELL_H),
        "white"
    )

    draw = ImageDraw.Draw(canvas)

    for i, (_, row) in enumerate(page.iterrows()):

        x = (i % COLS) * CELL_W
        y = (i // COLS) * CELL_H

        with Image.open(row.image_path) as im:
            im = im.convert("RGB")
            im = im.resize((210, 210))
            canvas.paste(im, (x + 5, y + 5))

        draw.text(
            (x + 5, y + 218),
            str(row.review_id),
            fill="black"
        )

        draw.text(
            (x + 5, y + 231),
            str(row.timestamp)[:16],
            fill="black"
        )

    name = f"review_{start // PER_PAGE + 1:03d}.jpg"
    canvas.save(OUT / name, quality=90)

print("Review images:", len(sample))
print("Contact sheets saved to:", OUT)
