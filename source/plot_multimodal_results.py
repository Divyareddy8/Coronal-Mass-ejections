from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

BASE = Path("/mnt/divya/CME_Research")
ROOT = BASE / "checkpoints/multimodal"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

impact = pd.read_csv(
    ROOT / "impact/ablation_results.csv"
)

arrival = pd.read_csv(
    ROOT / "arrival/ablation_results.csv"
)

def plot(df, metric, title, ylabel, filename):

    labels = [
        f"{row['mode']}\n{row['model']}"
        for _, row in df.iterrows()
    ]

    fig, ax = plt.subplots(figsize=(10, 5))

    bars = ax.bar(
        labels,
        df[metric]
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=3
    )

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    ax.margins(y=0.15)

    plt.xticks(rotation=15)
    plt.tight_layout()

    fig.savefig(
        OUT / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

plot(
    impact,
    "balanced_accuracy",
    "Earth-Shock Prediction: Ablation Study",
    "Balanced Accuracy",
    "impact_balanced_accuracy.png"
)

plot(
    impact,
    "roc_auc",
    "Earth-Shock Prediction: ROC-AUC Comparison",
    "ROC-AUC",
    "impact_roc_auc.png"
)

plot(
    impact,
    "macro_f1",
    "Earth-Shock Prediction: Macro F1",
    "Macro F1",
    "impact_macro_f1.png"
)

plot(
    arrival,
    "MAE_hours",
    "Arrival-Time Prediction: Ablation Study",
    "Mean Absolute Error (hours)",
    "arrival_mae.png"
)

plot(
    arrival,
    "RMSE_hours",
    "Arrival-Time Prediction: RMSE Comparison",
    "RMSE (hours)",
    "arrival_rmse.png"
)

print("All five research graphs saved to:", OUT)
