import numpy as np
import pandas as pd

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "tabddpm_results"
OUTPUT_DIR = PROJECT_DIR / "final_results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def read_csv(relative_path, dataset=None, method=None):

    path = RESULTS_DIR / relative_path

    assert path.exists(), f"Missing file: {path}"

    df = pd.read_csv(path)

    if dataset is not None:
        df["dataset"] = dataset

    if method is not None:
        df["method"] = method

    df["source_file"] = relative_path

    print(f"Loaded {relative_path}: {len(df)} rows")

    return df


def normalize(df):

    df = df.copy()

    df["dataset"] = (
        df["dataset"]
        .astype(str)
        .str.strip()
        .str.lower()
        .replace({
            "churn": "churn2",
            "california housing": "california"
        })
    )

    df["method"] = (
        df["method"]
        .astype(str)
        .str.strip()
        .str.lower()
        .replace({
            "real": "Real",
            "smote": "SMOTE",
            "tabddpm": "TabDDPM",
            "tab-ddpm": "TabDDPM",
            "real data": "Real",
            "real_data": "Real"
        })
    )

    return df


print("\nLOADING CLASSIFICATION RESULTS\n")

churn = read_csv(
    "local_churn_full_utility.csv",
    dataset="churn2",
    method="TabDDPM"
)

adult = read_csv(
    "local_adult_tabddpm_utility.csv",
    dataset="adult",
    method="TabDDPM"
)

real = read_csv(
    "local_real_baselines.csv",
    method="Real"
)

smote = read_csv(
    "local_smote_utility.csv",
    method="SMOTE"
)

classification = normalize(
    pd.concat(
        [churn, adult, real, smote],
        ignore_index=True
    )
)

classification["evaluator"] = "CatBoost"

classification_metrics = [
    "macro_f1",
    "accuracy",
    "roc_auc"
]

assert len(churn) == 45
assert len(adult) == 15
assert len(real) == 6
assert len(smote) == 30

assert len(classification) == 96

assert np.isfinite(
    classification[classification_metrics]
    .to_numpy(dtype=float)
).all()

classification.to_csv(
    OUTPUT_DIR / "classification_all_runs.csv",
    index=False
)

classification_summary = (
    classification
    .groupby(["dataset", "method"])
    [classification_metrics]
    .agg(["count", "mean", "std"])
)

classification_summary.to_csv(
    OUTPUT_DIR / "classification_summary.csv"
)

print("\nCLASSIFICATION SUMMARY:")
print(classification_summary.to_string())


print("\nLOADING REGRESSION RESULTS\n")

california = read_csv(
    "local_california_utility.csv"
)

california_smote = read_csv(
    "local_california_smote_utility.csv"
)

regression = normalize(
    pd.concat(
        [california, california_smote],
        ignore_index=True
    )
)

regression["evaluator"] = "CatBoost"

regression_metrics = [
    "r2",
    "rmse",
    "mae"
]

assert len(regression) == 33

assert np.isfinite(
    regression[regression_metrics]
    .to_numpy(dtype=float)
).all()

regression.to_csv(
    OUTPUT_DIR / "regression_all_runs.csv",
    index=False
)

regression_summary = (
    regression
    .groupby(["dataset", "method"])
    [regression_metrics]
    .agg(["count", "mean", "std"])
)

regression_summary.to_csv(
    OUTPUT_DIR / "regression_summary.csv"
)

print("\nREGRESSION SUMMARY:")
print(regression_summary.to_string())


print("\nLOADING XGBOOST RESULTS\n")

xgboost = read_csv(
    "local_adult_xgboost.csv",
    dataset="adult",
    method="TabDDPM"
)

xgboost["evaluator"] = "XGBoost"

assert len(xgboost) == 15

xgboost.to_csv(
    OUTPUT_DIR / "adult_xgboost_all_runs.csv",
    index=False
)

evaluator_comparison = pd.concat(
    [
        classification[
            (classification["dataset"] == "adult")
            & (classification["method"] == "TabDDPM")
        ],
        xgboost
    ],
    ignore_index=True
)

evaluator_summary = (
    evaluator_comparison
    .groupby("evaluator")
    [classification_metrics]
    .agg(["count", "mean", "std"])
)

evaluator_summary.to_csv(
    OUTPUT_DIR / "adult_evaluator_comparison.csv"
)

print("\nADULT EVALUATOR COMPARISON:")
print(evaluator_summary.to_string())


print("\nLOADING PRIVACY RESULTS\n")

churn_privacy = read_csv(
    "local_churn_full_privacy/dcr_summary.csv",
    dataset="churn2",
    method="TabDDPM"
)

adult_privacy = read_csv(
    "local_adult_tabddpm_privacy/dcr_summary.csv",
    dataset="adult",
    method="TabDDPM"
)

smote_privacy = read_csv(
    "local_smote_privacy/dcr_summary.csv",
    method="SMOTE"
)

california_privacy = read_csv(
    "local_california_privacy/dcr_summary.csv"
)

privacy = normalize(
    pd.concat(
        [
            churn_privacy,
            adult_privacy,
            smote_privacy,
            california_privacy
        ],
        ignore_index=True
    )
)

privacy_metrics = [
    "full_training_dcr",
    "matched_training_dcr",
    "matched_holdout_dcr",
    "closer_to_training_rate",
    "exact_match_rate"
]

assert len(churn_privacy) == 15
assert len(adult_privacy) == 5
assert len(smote_privacy) == 10
assert len(california_privacy) == 10

assert len(privacy) == 40

assert np.isfinite(
    privacy[privacy_metrics]
    .to_numpy(dtype=float)
).all()

privacy.to_csv(
    OUTPUT_DIR / "privacy_all_runs.csv",
    index=False
)

privacy_summary = (
    privacy
    .groupby(["dataset", "method"])
    [privacy_metrics]
    .agg(["count", "mean", "std"])
)

privacy_summary.to_csv(
    OUTPUT_DIR / "privacy_summary.csv"
)

print("\nPRIVACY SUMMARY:")
print(privacy_summary.to_string())


print("\nCHURN GENERATOR VARIABILITY\n")

churn_generator_summary = (
    churn
    .groupby("training_seed")
    [classification_metrics]
    .agg(["count", "mean", "std"])
)

churn_generator_summary.to_csv(
    OUTPUT_DIR / "churn_generator_summary.csv"
)

churn_sampling_means = (
    churn
    .groupby(["training_seed", "sampling_seed"])
    [classification_metrics]
    .mean()
)

churn_sampling_means.to_csv(
    OUTPUT_DIR / "churn_sampling_means.csv"
)

between_generator_sd = (
    churn
    .groupby("training_seed")
    [classification_metrics]
    .mean()
    .std()
)

within_generator_sampling_sd = (
    churn_sampling_means
    .groupby("training_seed")
    .std()
)

between_generator_sd.to_csv(
    OUTPUT_DIR / "churn_between_generator_sd.csv"
)

within_generator_sampling_sd.to_csv(
    OUTPUT_DIR / "churn_within_generator_sampling_sd.csv"
)

print("Per-generator performance:")
print(churn_generator_summary.to_string())

print("\nBetween-generator SD:")
print(between_generator_sd.to_string())

print("\nWithin-generator sampling SD:")
print(within_generator_sampling_sd.to_string())


print("\nFINAL VERIFICATION")

total_evaluations = (
    len(classification)
    + len(regression)
    + len(xgboost)
)

assert total_evaluations == 144

print("Classification evaluations:", len(classification))
print("Regression evaluations:", len(regression))
print("XGBoost evaluations:", len(xgboost))
print("Total utility evaluations:", total_evaluations)
print("Total privacy analyses:", len(privacy))

print("\nGENERATED FILES:")

for path in sorted(OUTPUT_DIR.glob("*.csv")):

    print(path.name)

print("\nFINAL RESULTS CONSOLIDATION COMPLETED")
print("Output directory:", OUTPUT_DIR)