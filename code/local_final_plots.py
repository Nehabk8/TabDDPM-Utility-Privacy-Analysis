import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "final_results"
OUTPUT = RESULTS / "figures"

OUTPUT.mkdir(parents=True, exist_ok=True)

classification = pd.read_csv(
    RESULTS / "classification_all_runs.csv"
)

regression = pd.read_csv(
    RESULTS / "regression_all_runs.csv"
)

privacy = pd.read_csv(
    RESULTS / "privacy_all_runs.csv"
)

published = pd.read_csv(
    RESULTS / "published_benchmarks.csv"
)

xgboost = pd.read_csv(
    RESULTS / "adult_xgboost_all_runs.csv"
)

assert len(classification) == 96
assert len(regression) == 33
assert len(privacy) == 40
assert len(published) == 15
assert len(xgboost) == 15

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300
})

COLORS = {
    "Real": "#808080",
    "SMOTE": "#4C78A8",
    "TabDDPM": "#21918C",
    "Published": "#B0B0B0",
    "Ours": "#21918C"
}

DATASETS = ["churn2", "adult", "california"]

LABELS = {
    "churn2": "Churn",
    "adult": "Adult",
    "california": "California Housing"
}

METHODS = [
    "Real",
    "SMOTE",
    "TabDDPM",
    "TVAE",
    "CTAB-GAN+"
]


def save_figure(fig, name):

    fig.tight_layout()

    fig.savefig(
        OUTPUT / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        OUTPUT / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved {name}.png and .pdf")


# ==================================================
# FIGURE 1: PUBLISHED VS REPRODUCED UTILITY
# ==================================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(16, 5),
    sharey=True
)

for ax, dataset in zip(axes, DATASETS):

    metric = (
        "r2"
        if dataset == "california"
        else "macro_f1"
    )

    data = (
        regression
        if dataset == "california"
        else classification
    )

    local = (
        data[data["dataset"] == dataset]
        .groupby("method")[metric]
        .agg(["mean", "std"])
    )

    paper = (
        published[
            published["dataset"] == dataset
        ]
        .set_index("method")
    )

    x = np.arange(len(METHODS))
    width = 0.36

    for i, method in enumerate(METHODS):

        ax.bar(
            i - width / 2,
            paper.loc[method, "mean"],
            width,
            yerr=paper.loc[method, "std"],
            color=COLORS["Published"],
            capsize=3,
            label="Published" if i == 0 else None
        )

        if method in local.index:

            ax.bar(
                i + width / 2,
                local.loc[method, "mean"],
                width,
                yerr=local.loc[method, "std"],
                color=COLORS["Ours"],
                capsize=3,
                label="Reproduced" if i == 0 else None
            )

    ax.set_title(LABELS[dataset])

    ax.set_xticks(x)
    ax.set_xticklabels(
        METHODS,
        rotation=30,
        ha="right"
    )

    ax.set_ylim(0, 1)

    ax.set_ylabel(
        "R²"
        if metric == "r2"
        else "Macro F1"
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    ax.set_axisbelow(True)
    ax.legend(frameon=False)

fig.suptitle(
    "Published and Reproduced Predictive Utility",
    fontsize=15
)

save_figure(
    fig,
    "01_published_vs_reproduced"
)


# ==================================================
# FIGURE 2: FULL TRAINING DCR
# ==================================================

fig, ax = plt.subplots(figsize=(9, 5))

x = np.arange(len(DATASETS))
width = 0.34

for i, method in enumerate(["SMOTE", "TabDDPM"]):

    stats = (
        privacy[privacy["method"] == method]
        .groupby("dataset")["full_training_dcr"]
        .agg(["mean", "std"])
        .reindex(DATASETS)
    )

    bars = ax.bar(
        x + (i - 0.5) * width,
        stats["mean"],
        width,
        yerr=stats["std"],
        capsize=4,
        color=COLORS[method],
        label=method
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=5,
        fontsize=9
    )

ax.set_xticks(x)

ax.set_xticklabels([
    LABELS[d] for d in DATASETS
])

ax.set_ylabel("Mean Euclidean DCR")
ax.set_title("Distance to Closest Training Record")
ax.set_ylim(bottom=0)
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save_figure(
    fig,
    "02_full_training_dcr"
)


# ==================================================
# FIGURE 3: MATCHED TRAINING AND HOLDOUT DCR
# ==================================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(14, 4.8)
)

for ax, dataset in zip(axes, DATASETS):

    subset = privacy[
        privacy["dataset"] == dataset
    ]

    x = np.arange(2)
    width = 0.34

    for i, method in enumerate(
        ["SMOTE", "TabDDPM"]
    ):

        method_data = subset[
            subset["method"] == method
        ]

        metrics = [
            "matched_training_dcr",
            "matched_holdout_dcr"
        ]

        means = method_data[metrics].mean()
        stds = method_data[metrics].std()

        ax.bar(
            x + (i - 0.5) * width,
            means,
            width,
            yerr=stds,
            capsize=3,
            color=COLORS[method],
            label=method
        )

    ax.set_xticks(x)

    ax.set_xticklabels([
        "Training",
        "Holdout"
    ])

    ax.set_title(LABELS[dataset])
    ax.set_ylabel("Mean Euclidean DCR")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

fig.suptitle(
    "DCR with Equal-Sized Reference Sets",
    fontsize=15
)

save_figure(
    fig,
    "03_matched_train_holdout_dcr"
)


# ==================================================
# FIGURE 4: CLOSER-TO-TRAINING RATE
# ==================================================

fig, ax = plt.subplots(figsize=(9, 5))

x = np.arange(len(DATASETS))
width = 0.34

for i, method in enumerate(["SMOTE", "TabDDPM"]):

    stats = (
        privacy[privacy["method"] == method]
        .groupby("dataset")["closer_to_training_rate"]
        .agg(["mean", "std"])
        .reindex(DATASETS)
        * 100
    )

    bars = ax.bar(
        x + (i - 0.5) * width,
        stats["mean"],
        width,
        yerr=stats["std"],
        capsize=3,
        color=COLORS[method],
        label=method
    )

    ax.bar_label(
        bars,
        fmt="%.1f%%",
        padding=5,
        fontsize=10
    )

ax.axhline(
    50,
    color="black",
    linestyle="--",
    linewidth=1,
    label="50% reference"
)

ax.set_xticks(x)

ax.set_xticklabels([
    LABELS[d] for d in DATASETS
])

ax.set_ylabel("Synthetic records (%)")
ax.set_title("Records Closer to Training Than Holdout")
ax.set_ylim(0, 85)
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save_figure(
    fig,
    "04_closer_to_training"
)


# ==================================================
# FIGURE 5: CHURN GENERATOR VARIABILITY
# ==================================================

churn = classification[
    (classification["dataset"] == "churn2")
    & (classification["method"] == "TabDDPM")
].copy()

assert len(churn) == 45

fig, ax = plt.subplots(figsize=(9, 5))

for training_seed in sorted(
    churn["training_seed"].unique()
):

    subset = churn[
        churn["training_seed"] == training_seed
    ]

    stats = (
        subset
        .groupby("sampling_seed")["macro_f1"]
        .agg(["mean", "std"])
    )

    ax.errorbar(
        stats.index,
        stats["mean"],
        yerr=stats["std"],
        marker="o",
        capsize=4,
        linewidth=1.5,
        label=f"Generator {int(training_seed)}"
    )

ax.set_xticks(range(5))
ax.set_xlabel("Sampling seed")
ax.set_ylabel("Macro F1")

ax.set_title(
    "Churn: Independent Generator and Sampling Variability"
)

ax.legend(frameon=False)
ax.grid(alpha=0.2)

save_figure(
    fig,
    "05_churn_generator_variability"
)


# ==================================================
# FIGURE 6: ADULT EVALUATOR COMPARISON
# ==================================================

adult_cb = classification[
    (classification["dataset"] == "adult")
    & (classification["method"] == "TabDDPM")
]

assert len(adult_cb) == 15

fig, ax = plt.subplots(figsize=(8, 5))

metrics = [
    "macro_f1",
    "accuracy",
    "roc_auc"
]

x = np.arange(len(metrics))
width = 0.34

for i, (name, data, color) in enumerate([
    ("CatBoost", adult_cb, "#4C78A8"),
    ("XGBoost", xgboost, "#21918C")
]):

    means = data[metrics].mean()
    stds = data[metrics].std()

    bars = ax.bar(
        x + (i - 0.5) * width,
        means,
        width,
        yerr=stds,
        capsize=3,
        color=color,
        label=name
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=5,
        fontsize=9
    )

ax.set_xticks(x)

ax.set_xticklabels([
    "Macro F1",
    "Accuracy",
    "ROC-AUC"
])

ax.set_ylim(0, 1)
ax.set_ylabel("Score")
ax.set_title("Adult: Downstream Classifier Comparison")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save_figure(
    fig,
    "06_adult_evaluator_comparison"
)


# ==================================================
# FINAL VERIFICATION
# ==================================================

assert len(list(OUTPUT.glob("*.png"))) == 6
assert len(list(OUTPUT.glob("*.pdf"))) == 6

print("\nALL 6 FINAL FIGURES GENERATED")

print("\nGenerated files:")

for path in sorted(OUTPUT.iterdir()):
    print(path.name)

print("\nSaved to:", OUTPUT)