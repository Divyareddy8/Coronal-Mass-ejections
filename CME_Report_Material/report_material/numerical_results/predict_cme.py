from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn

from PIL import Image
from torchvision import models, transforms

BASE = Path("/mnt/divya/CME_Research")
CHECKPOINTS = BASE / "checkpoints"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

IMG = [f"img_{i:03d}" for i in range(512)]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])


def load_cnn(folder, classes):

    model = models.resnet18(weights=None)

    model.conv1 = nn.Conv2d(
        1, 64, 7,
        stride=2,
        padding=3,
        bias=False
    )

    model.fc = nn.Linear(
        model.fc.in_features, classes
    )

    checkpoint = torch.load(
        CHECKPOINTS / folder / "best_model.pt",
        map_location="cpu",
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    return model.to(DEVICE).eval()


def read_images(paths):

    tensors = []

    for path in paths:

        with Image.open(path) as img:
            tensors.append(
                transform(img.convert("L"))
            )

    if not tensors:
        raise ValueError("No input images")

    return torch.stack(tensors).to(DEVICE)


def make_difference(previous, current, output):

    with Image.open(previous) as img:
        a = np.asarray(
            img.convert("L"), dtype=np.float32
        )

    with Image.open(current) as img:
        b = np.asarray(
            img.convert("L"), dtype=np.float32
        )

    if a.shape != b.shape:
        raise ValueError("Image dimensions differ")

    diff = np.clip(b - a, -100, 100)

    diff = np.uint8(
        np.clip(
            diff / 200 * 255 + 127.5,
            0, 255
        )
    )

    Image.fromarray(diff).save(output)

    return str(output)


def physical_features(data):

    data = dict(data)

    lat = float(data["latitude"])
    lon = float(data["longitude"])
    half = float(data["half_angle_deg"])
    speed = float(data["speed_kms"])

    if not np.isfinite(
        [lat, lon, half, speed]
    ).all():
        raise ValueError("Non-finite parameters")

    if not (
        -90 <= lat <= 90
        and -180 <= lon <= 180
        and 0 <= half <= 180
        and speed > 0
    ):
        raise ValueError("Invalid physical parameters")

    angular_distance = np.degrees(
        np.arccos(
            np.clip(
                np.cos(np.radians(lat))
                * np.cos(np.radians(lon)),
                -1, 1
            )
        )
    )

    data.update({
        "speed_kms": speed,
        "latitude": lat,
        "longitude": lon,
        "half_angle_deg": half,
        "earth_angular_distance": float(
            angular_distance
        ),
        "angular_margin": float(
            half - angular_distance
        ),
        "abs_longitude": abs(lon),
        "abs_latitude": abs(lat)
    })

    return data


def predict(paths, physical, mode):

    binary = load_cnn("binary_resnet18", 2)

    morphology = load_cnn(
        "morphology_resnet18", 3
    )

    images = read_images(paths)

    with torch.inference_mode():

        binary_scores = torch.softmax(
            binary(images), dim=1
        )[:, 1].cpu().numpy()

        morphology_scores = torch.softmax(
            morphology(images), dim=1
        ).mean(dim=0).cpu().numpy()

        morphology.fc = nn.Identity()

        embedding = morphology(
            images
        ).mean(dim=0).cpu().numpy()

    threshold = 0.8699982166290283

    detection_score = float(
        binary_scores.mean()
    )

    classes = [
        "Narrow_nonhalo",
        "Wide_nonhalo",
        "Halo"
    ]

    morph_index = int(
        np.argmax(morphology_scores)
    )

    features = physical_features(physical)

    features.update(
        dict(zip(IMG, embedding.astype(float)))
    )

    x = pd.DataFrame([features])

    filename = (
        "best_model.joblib"
        if mode == "selected"
        else f"best_{mode}.joblib"
    )

    impact = joblib.load(
        CHECKPOINTS / "multimodal"
        / "impact" / filename
    )

    arrival = joblib.load(
        CHECKPOINTS / "multimodal"
        / "arrival" / filename
    )

    def check_features(bundle):

        pipeline = bundle["pipeline"]

        required = set()

        for name, _, columns in (
            pipeline.named_steps["preprocess"]
            .transformers_
        ):
            if name != "remainder":
                required.update(columns)

        missing = required - set(x.columns)

        if missing:
            raise ValueError(
                f"Missing model features: {missing}"
            )

    check_features(impact)
    check_features(arrival)

    impact_score = float(
        impact["pipeline"].predict_proba(x)[0, 1]
    )

    impact_threshold = float(
        impact.get("threshold") or 0.5
    )

    transit = max(
        0.0,
        float(arrival["pipeline"].predict(x)[0])
    )

    reference = pd.to_datetime(
        physical.get("time21_5"),
        utc=True,
        errors="coerce"
    )

    arrival_time = None

    if pd.notna(reference):

        arrival_time = str(
            reference
            + pd.Timedelta(hours=transit)
        )

    result = {
        "experiment_type": "retrospective_prototype",
        "device": str(DEVICE),
        "number_of_images": len(paths),

        "cme_detection": {
            "mean_cme_score": detection_score,
            "threshold": threshold,
            "prediction": (
                "CME_candidate"
                if detection_score >= threshold
                else "Non_CME_candidate"
            ),
            "frame_scores": binary_scores.tolist()
        },

        "morphology": {
            "prediction": classes[morph_index],
            "class_scores": {
                c: float(s)
                for c, s in zip(
                    classes, morphology_scores
                )
            }
        },

        "earth_shock_association": {
            "model": impact["model_name"],
            "mode": impact["mode"],
            "score": impact_score,
            "threshold": impact_threshold,
            "prediction": (
                "Impact_candidate"
                if impact_score >= impact_threshold
                else "Non_impact_candidate"
            )
        },

        "arrival_prediction": {
            "model": arrival["model_name"],
            "mode": arrival["mode"],
            "remaining_transit_hours": transit,
            "reference_time_utc": (
                str(reference)
                if pd.notna(reference)
                else None
            ),
            "estimated_arrival_utc": arrival_time,
            "conditional_on_earth_arrival": True
        },

        "warnings": [
            "Research prototype, not operational forecast",
            "Impact scores are not calibrated probabilities",
            "Negative labels are weak candidates",
            "Arrival estimate is conditional on Earth arrival",
            "Detection threshold was selected at frame level",
            "All stages are reported for diagnostic purposes"
        ]
    }

    return result


def historical_event(event_id):

    index = pd.read_csv(
        BASE / "processed/cme_embeddings"
        / "image_embedding_index.csv"
    )

    images = index[
        index.donki_event_id == event_id
    ].sort_values("timestamp")

    if images.empty:
        raise ValueError(
            "Event has no eligible images"
        )

    events = pd.read_csv(
        BASE / "manifests/impact"
        / "donki_event_dataset.csv"
    )

    row = events[
        events.event_id == event_id
    ]

    if len(row) != 1:
        raise ValueError(
            "Event missing or duplicated"
        )

    physical = row.iloc[0].to_dict()

    # Recover engineered physical parameters
    # from the original impact training manifests.
    for split in ["train", "val", "test"]:

        data = pd.read_csv(
            BASE / "manifests/impact/training"
            / f"{split}.csv"
        )

        matched = data[
            data.event_id == event_id
        ]

        if len(matched) == 1:
            physical.update(
                matched.iloc[0].to_dict()
            )
            break

    return images.image_path.tolist(), physical


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--event-id")
    parser.add_argument("--images", nargs="+")
    parser.add_argument("--raw-images", nargs="+")
    parser.add_argument("--physical-json")

    parser.add_argument(
        "--mode",
        choices=[
            "selected",
            "physical",
            "image",
            "fusion"
        ],
        default="selected"
    )

    parser.add_argument("--output")

    args = parser.parse_args()

    if args.event_id:

        paths, physical = historical_event(
            args.event_id
        )

    else:

        if not args.physical_json:
            parser.error(
                "--physical-json is required"
            )

        physical = json.loads(
            Path(args.physical_json).read_text()
        )

        if args.raw_images:

            import tempfile

            if len(args.raw_images) < 2:
                parser.error(
                    "At least two raw images required"
                )

            with tempfile.TemporaryDirectory() as tmp:

                paths = []

                for i in range(
                    1, len(args.raw_images)
                ):

                    paths.append(
                        make_difference(
                            args.raw_images[i-1],
                            args.raw_images[i],
                            Path(tmp) / f"diff_{i}.png"
                        )
                    )

                result = predict(
                    paths, physical, args.mode
                )

        elif args.images:

            paths = args.images

        else:
            parser.error("Provide input images")

    if not (
        args.raw_images and not args.event_id
    ):

        result = predict(
            paths, physical, args.mode
        )

    if args.event_id:
        result["event_id"] = args.event_id

    text = json.dumps(
        result, indent=2, allow_nan=False
    )

    print(text)

    if args.output:

        output = Path(args.output)
        output.parent.mkdir(
            parents=True, exist_ok=True
        )

        output.write_text(text)


if __name__ == "__main__":
    main()
