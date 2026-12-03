import numpy as np
import pandas as pd
import time
from pathlib import Path
from catboost import CatBoostClassifier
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

RESULTS_FILE = (
    RESULTS_DIR / "local_adult_tabddpm_utility.csv"
)


def load_data(folder, split):

    X_num = np.load(
        folder / f"X_num_{split}.npy"
    )

    X_cat = np.load(
        folder / f"X_cat_{split}.npy",
        allow_pickle=True
    ).astype(str)

    y = np.load(
        folder / f"y_{split}.npy"
    ).ravel()

    X = pd.concat([
        pd.DataFrame(X_num),
        pd.DataFrame(X_cat)
    ], axis=1)

    X.columns = [
        str(i) for i in range(X.shape[1])
    ]

    cat_features = list(
        range(X_num.shape[1], X.shape[1])
    )

    return X, y, cat_features


X_val, y_val, _ = load_data(DATA_DIR, "val")
X_test, y_test, _ = load_data(DATA_DIR, "test")

if RESULTS_FILE.exists():
    results = pd.read_csv(
        RESULTS_FILE
    ).to_dict("records")
else:
    results = []

completed = {
    (r["sampling_seed"], r["evaluation_seed"])
    for r in results
}

print("Existing evaluations:", len(completed))
print("Validation records:", len(y_val))
print("Test records:", len(y_test))

start = time.time()

for sampling_seed in range(5):

    if all(
        (sampling_seed, e) in completed
        for e in range(3)
    ):
        continue

    source = SAMPLES_DIR / f"seed_{sampling_seed}"

    X_train, y_train, cat_features = load_data(
        source, "train"
    )

    assert X_train.shape == (216000, 14)
    assert len(y_train) == 216000

    for eval_seed in range(3):

        key = (sampling_seed, eval_seed)

        if key in completed:
            continue

        model = CatBoostClassifier(
            iterations=1000,
            learning_rate=0.03,
            depth=6,
            random_seed=eval_seed,
            task_type="CPU",
            thread_count=4,
            cat_features=cat_features,
            verbose=False,
            allow_writing_files=False
        )

        model.fit(
            X_train,
            y_train,
            eval_set=(X_val, y_val),
            early_stopping_rounds=50
        )

        predictions = model.predict(
            X_test
        ).ravel()

        probabilities = model.predict_proba(
            X_test
        )[:, 1]

        result = {
            "dataset": "adult",
            "method": "TabDDPM",
            "training_seed": 0,
            "sampling_seed": sampling_seed,
            "evaluation_seed": eval_seed,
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

        results.append(result)
        completed.add(key)

        pd.DataFrame(results).to_csv(
            RESULTS_FILE,
            index=False
        )

        print(
            f"Completed {len(completed)}/15",
            result,
            flush=True
        )

df = pd.DataFrame(results).sort_values([
    "sampling_seed",
    "evaluation_seed"
])

df.to_csv(RESULTS_FILE, index=False)

metrics = ["macro_f1", "accuracy", "roc_auc"]

print("\nPER SAMPLING SEED SUMMARY:")
print(
    df.groupby("sampling_seed")[metrics]
    .agg(["mean", "std"]).to_string()
)

print("\nBETWEEN-SAMPLING-SEED VARIABILITY:")
print(
    df.groupby("sampling_seed")[metrics]
    .mean().agg(["mean", "std"]).to_string()
)

print("\nOVERALL SUMMARY:")
print(
    df[metrics].agg(["mean", "std"]).to_string()
)

assert len(completed) == 15

print("\nALL 15 ADULT UTILITY EVALUATIONS COMPLETED")
print(
    "Elapsed minutes:",
    round((time.time() - start) / 60, 2)
)
print("Results saved:", RESULTS_FILE)