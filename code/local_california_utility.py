import time
import numpy as np
import pandas as pd

from pathlib import Path
from catboost import CatBoostRegressor
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data/california"
RESULTS_DIR = PROJECT_DIR / "tabddpm_results"

SAMPLES_DIR = (
    RESULTS_DIR / "local_california_tabddpm_samples"
)

OUTPUT_FILE = (
    RESULTS_DIR / "local_california_utility.csv"
)


def load_data(folder, split="train"):

    X = np.load(
        folder / f"X_num_{split}.npy"
    ).astype(float)

    y = np.load(
        folder / f"y_{split}.npy"
    ).ravel()

    assert X.shape[1] == 8
    assert len(X) == len(y)
    assert np.isfinite(X).all()
    assert np.isfinite(y).all()

    return X, y


X_val, y_val = load_data(DATA_DIR, "val")
X_test, y_test = load_data(DATA_DIR, "test")

assert len(y_val) == 3303
assert len(y_test) == 4128

if OUTPUT_FILE.exists():

    results = pd.read_csv(
        OUTPUT_FILE
    ).to_dict("records")

else:

    results = []

completed = {
    (
        r["method"],
        int(r["sampling_seed"]),
        int(r["evaluation_seed"])
    )
    for r in results
}

start = time.time()

print("Existing evaluations:", len(completed))
print("Validation records:", len(y_val))
print("Test records:", len(y_test))
print("CPU threads: 2")


def evaluate(method, sampling_seed, folder):

    X_train, y_train = load_data(folder)

    if method == "TabDDPM":
        assert len(y_train) == 52800

    if method == "Real":
        assert len(y_train) == 13209

    for evaluation_seed in range(3):

        key = (
            method,
            sampling_seed,
            evaluation_seed
        )

        if key in completed:
            continue

        model = CatBoostRegressor(
            iterations=1000,
            learning_rate=0.03,
            depth=6,
            random_seed=evaluation_seed,
            loss_function="RMSE",
            task_type="CPU",
            thread_count=2,
            verbose=False,
            allow_writing_files=False
        )

        model.fit(
            X_train,
            y_train,
            eval_set=(X_val, y_val),
            early_stopping_rounds=50
        )

        predictions = model.predict(X_test)

        row = {
            "dataset": "california",
            "method": method,
            "training_seed":
                0 if method == "TabDDPM" else -1,
            "sampling_seed": sampling_seed,
            "evaluation_seed": evaluation_seed,
            "training_rows": len(y_train),
            "r2": r2_score(y_test, predictions),
            "rmse": np.sqrt(
                mean_squared_error(
                    y_test, predictions
                )
            ),
            "mae": mean_absolute_error(
                y_test, predictions
            )
        }

        results.append(row)
        completed.add(key)

        temporary_file = OUTPUT_FILE.with_suffix(
            ".tmp"
        )

        pd.DataFrame(results).to_csv(
            temporary_file,
            index=False
        )

        temporary_file.replace(OUTPUT_FILE)

        print(
            f"Completed {len(completed)}/18",
            row,
            flush=True
        )


# Real-data baseline: three evaluations.
evaluate("Real", -1, DATA_DIR)


# TabDDPM: five sampling seeds,
# three evaluation seeds each.
for sampling_seed in range(5):

    evaluate(
        "TabDDPM",
        sampling_seed,
        SAMPLES_DIR / f"seed_{sampling_seed}"
    )


df = pd.DataFrame(results)

metrics = ["r2", "rmse", "mae"]

print("\nPER SAMPLING SEED SUMMARY:")

print(
    df.groupby(
        ["method", "sampling_seed"]
    )[metrics]
    .agg(["mean", "std"])
    .to_string()
)

print("\nOVERALL METHOD COMPARISON:")

print(
    df.groupby("method")[metrics]
    .agg(["mean", "std"])
    .to_string()
)

print("\nPUBLISHED REFERENCE VALUES:")
print("Real data R2: 0.857")
print("TabDDPM R2: 0.836")

assert len(completed) == 18

print("\nALL 18 CALIFORNIA EVALUATIONS COMPLETED")

print(
    "Elapsed minutes:",
    round((time.time() - start) / 60, 2)
)

print("Results saved:", OUTPUT_FILE)