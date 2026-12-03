import time
import numpy as np
import pandas as pd

from pathlib import Path
from xgboost import XGBClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    roc_auc_score
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data/adult"
RESULTS_DIR = PROJECT_DIR / "tabddpm_results"

SAMPLES_DIR = (
    RESULTS_DIR / "local_adult_tabddpm_samples"
)

OUTPUT_FILE = (
    RESULTS_DIR / "local_adult_xgboost.csv"
)


def load_data(folder, split="train"):

    X_num = np.load(
        folder / f"X_num_{split}.npy",
        allow_pickle=True
    ).astype(np.float32)

    X_cat = np.load(
        folder / f"X_cat_{split}.npy",
        allow_pickle=True
    ).astype(str)

    y = np.load(
        folder / f"y_{split}.npy",
        allow_pickle=True
    ).ravel()

    return X_num, X_cat, y


val_num, val_cat, y_val = load_data(
    DATA_DIR, "val"
)

test_num, test_cat, y_test = load_data(
    DATA_DIR, "test"
)

if OUTPUT_FILE.exists():
    results = pd.read_csv(OUTPUT_FILE).to_dict("records")
else:
    results = []

completed = {
    (int(r["sampling_seed"]), int(r["evaluation_seed"]))
    for r in results
}

start = time.time()

print("Existing evaluations:", len(completed))
print("Validation records:", len(y_val))
print("Test records:", len(y_test))
print("CPU threads: 2")

for sampling_seed in range(5):

    if all(
        (sampling_seed, e) in completed
        for e in range(3)
    ):
        continue

    source = SAMPLES_DIR / f"seed_{sampling_seed}"

    train_num, train_cat, y_train = load_data(source)

    assert len(y_train) == 216000

    # Fit preprocessing only on synthetic training data.
    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
        dtype=np.float32
    )

    X_train = np.hstack([
        train_num,
        encoder.fit_transform(train_cat)
    ])

    X_val = np.hstack([
        val_num,
        encoder.transform(val_cat)
    ])

    X_test = np.hstack([
        test_num,
        encoder.transform(test_cat)
    ])

    for evaluation_seed in range(3):

        key = (sampling_seed, evaluation_seed)

        if key in completed:
            continue

        model = XGBClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="auc",
            early_stopping_rounds=30,
            tree_method="hist",
            random_state=evaluation_seed,
            n_jobs=2,
            verbosity=0
        )

        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        row = {
            "dataset": "adult",
            "generator": "TabDDPM",
            "evaluator": "XGBoost",
            "training_seed": 0,
            "sampling_seed": sampling_seed,
            "evaluation_seed": evaluation_seed,
            "macro_f1": f1_score(
                y_test,
                predictions,
                average="macro"
            ),
            "accuracy": accuracy_score(
                y_test,
                predictions
            ),
            "roc_auc": roc_auc_score(
                y_test,
                probabilities
            )
        }

        results.append(row)
        completed.add(key)

        temporary_file = OUTPUT_FILE.with_suffix(".tmp")

        pd.DataFrame(results).to_csv(
            temporary_file,
            index=False
        )

        temporary_file.replace(OUTPUT_FILE)

        print(
            f"Completed {len(completed)}/15",
            row,
            flush=True
        )

df = pd.DataFrame(results)

metrics = [
    "macro_f1",
    "accuracy",
    "roc_auc"
]

print("\nPER SAMPLING SEED:")
print(
    df.groupby("sampling_seed")[metrics]
    .agg(["mean", "std"])
    .to_string()
)

print("\nOVERALL SUMMARY:")
print(
    df[metrics]
    .agg(["mean", "std"])
    .to_string()
)

print("\nPublished reference AUC: approximately 0.907")
print("Our XGBoost AUC:", df["roc_auc"].mean())

assert len(completed) == 15

print("\nALL 15 XGBOOST EVALUATIONS COMPLETED")

print(
    "Elapsed minutes:",
    round((time.time() - start) / 60, 2)
)

print("Results saved:", OUTPUT_FILE)