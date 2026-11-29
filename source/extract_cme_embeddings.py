from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader

BASE = Path("/mnt/divya/CME_Research")

DATA = BASE / "manifests/fusion"

OUT = BASE / "processed/cme_embeddings"
OUT.mkdir(parents=True, exist_ok=True)

CHECKPOINT = (
    BASE / "checkpoints/morphology_resnet18/best_model.pt"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

df = pd.read_csv(DATA / "target_images.csv")

assert len(df) > 0, "No eligible target images"

df = df.reset_index(drop=True)

print("Total target images:", len(df))
print("Distinct events:", df.donki_event_id.nunique())

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

class CMEImageDataset(Dataset):

    def __init__(self, dataframe):
        self.df = dataframe

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        with Image.open(row.image_path) as img:
            image = transform(img.convert("L"))

        return image, index

dataset = CMEImageDataset(df)

loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=False,
    num_workers=4,
    pin_memory=(DEVICE.type == "cuda")
)

model = models.resnet18(weights=None)

model.conv1 = nn.Conv2d(
    1, 64,
    kernel_size=7,
    stride=2,
    padding=3,
    bias=False
)

model.fc = nn.Linear(
    model.fc.in_features, 3
)

# This is our own trusted, locally generated checkpoint.
checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

print("Loaded morphology checkpoint")
print("Checkpoint epoch:", checkpoint.get("epoch"))

# Remove the final classification layer.
model.fc = nn.Identity()

model = model.to(DEVICE)
model.eval()

for param in model.parameters():
    param.requires_grad = False

embeddings = np.zeros(
    (len(df), 512),
    dtype=np.float32
)

processed = 0

with torch.inference_mode():

    for batch, indices in loader:

        batch = batch.to(
            DEVICE,
            non_blocking=True
        )

        features = model(batch)

        embeddings[indices.numpy()] = (
            features.cpu().numpy()
        )

        processed += len(batch)

        if processed % 512 == 0 or processed == len(df):

            print(
                f"Extracted {processed}/{len(df)}",
                flush=True
            )

assert np.isfinite(embeddings).all()

np.save(
    OUT / "image_embeddings.npy",
    embeddings
)

df.to_csv(
    OUT / "image_embedding_index.csv",
    index=False
)

columns = [
    f"img_{i:03d}" for i in range(512)
]

feature_df = pd.DataFrame(
    embeddings,
    columns=columns
)

feature_df["event_id"] = df.donki_event_id.values
feature_df["split"] = df.split.values

# Aggregate frame embeddings into event embeddings.
event_features = feature_df.groupby(
    ["event_id", "split"]
)[columns].mean().reset_index()

counts = feature_df.groupby(
    ["event_id", "split"]
).size().rename("image_count").reset_index()

event_features = event_features.merge(
    counts,
    on=["event_id", "split"],
    validate="one_to_one"
)

event_features.to_csv(
    OUT / "event_embeddings.csv",
    index=False
)

print("\n========== EXTRACTION SUMMARY ==========")

print("Image embedding shape:", embeddings.shape)
print("Event embedding shape:", event_features.shape)
print("Feature dimensions:", len(columns))

print("\nEvents per split:")
print(event_features.split.value_counts())

print("\nImages per event:")
print(event_features.image_count.describe())

print("\nSaved to:", OUT)
