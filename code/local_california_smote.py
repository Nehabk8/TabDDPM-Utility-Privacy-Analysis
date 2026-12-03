import time
import numpy as np
import pandas as pd

from pathlib import Path
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data/california"
RESULTS_DIR = PROJECT_DIR / "tabddpm_results"

SAMPLES_DIR = (
    RESULTS_DIR
    / "local_smote_samples"
    / "california"
)

SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = (
    RESULTS_DIR / "local_california_smote_utility.csv"
)

N_SYNTHETIC = 52800


def load_data(folder, split="train"):

    X = np.load(
        folder / f"X_num_{split}.npy"
    ).astype(float)

    y = np.load(
        folder / f"y_{split}.npy"
    ).ravel().astype(float)

    assert X.shape[1] == 8
    assert len(X) == len(y)
    assert np.isfinite(X).all()
    assert np.isfinite(y).all()

    return X, y


X_real, y_real = load_data(DATA_DIR)
X_val, y_val = load_data(DATA_DIR, "val")
X_test, y_test = load_data(DATA_DIR, "test")

assert len(y_real) == 13209
assert len(y_val) == 3303
assert len(y_test) == 4128

# Follow the original regression SMOTE approach.
# Include the continuous target during interpolation.
joint_data = np.column_stack([
    X_real,
    y_real
])

median_target = np.median(y_real)

temporary_labels = (
    y_real > median_target
).astype(int)

scaler = MinMaxScaler()

joint_scaled = scaler.fit_transform(
    joint_data
)

# Allocate exactly 52,800 synthetic records
# proportionally between the two temporary classes.
counts = np.bincount(temporary_labels)

n_class_0 = int(
    N_SYNTHETIC * counts[0] / len(y_real)
)

n_class_1 = N_SYNTHETIC - n_class_0

strategy = {
    0: int(counts[0] + n_class_0),
    1: int(counts[1] + n_class_1)
}

print("Median target:", median_target)
print("Temporary class counts:", counts)
print("Synthetic rows:", N_SYNTHETIC)
print("CPU threads: 2")

if OUTPUT_FILE.exists():

    results = pd.read_csv(
        OUTPUT_FILE
    ).to_dict("records")

else:

    results = []

completed = {
    (
        int(r["sampling_seed"]),
        int(r["evaluation_seed"])
    )
    for r in results
}

start = time.time()

print("Existing evaluations:", len(completed))

for sampling_seed in range(5):

    output = SAMPLES_DIR / f"seed_{sampling_seed}"

    output.mkdir(parents=True, exist_ok=True)

    x_path = output / "X_num_train.npy"
    y_path = output / "y_train.npy"

    if x_path.exists() and y_path.exists():

        X_syn, y_syn = load_data(output)

        assert len(y_syn) == N_SYNTHETIC

        print(
            f"\nSampling seed {sampling_seed} already exists"
        )

    else:

        print(
            f"\nGenerating SMOTE seed {sampling_seed}",
            flush=True
        )

        # SMOTE receives a nearest-neighbor estimator
        # including the point itself plus 8 neighbors.
        neighbors = NearestNeighbors(
            n_neighbors=9,
            n_jobs=2
        )

        smote = SMOTE(
            sampling_strategy=strategy,
            random_state=sampling_seed,
            k_neighbors=neighbors
        )

        with threadpool_limits(limits=2):

            resampled, _ = smote.fit_resample(
                joint_scaled,
                temporary_labels
            )

        # Remove the original real records.
        synthetic_scaled = resampled[len(X_real):]

        synthetic = scaler.inverse_transform(
            synthetic_scaled
        )

        X_syn = synthetic[:, :-1]
        y_syn = synthetic[:, -1]

        # Preserve discrete numerical columns
        # using the original repository's criterion.
        for col in range(X_real.shape[1]):

            unique_values = np.unique(
                X_real[:, col]
            )

            if (
                len(unique_values) <= 32
                and np.all(
                    unique_values == np.round(unique_values)
                )
            ):

                nearest = np.abs(
                    X_syn[:, col, None]
                    - unique_values[None, :]
                ).argmin(axis=1)

                X_syn[:, col] = unique_values[nearest]

        assert X_syn.shape == (52800, 8)
        assert y_syn.shape == (52800,)
        assert np.isfinite(X_syn).all()
        assert np.isfinite(y_syn).all()

        np.save(x_path, X_syn)
        np.save(y_path, y_syn)

        print("Generated shape:", X_syn.shape)
        print("Target minimum:", y_syn.min())
        print("Target maximum:", y_syn.max())

    for evaluation_seed in range(3):

        key = (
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
            X_syn,
            y_syn,
            eval_set=(X_val, y_val),
            early_stopping_rounds=50
        )

        predictions = model.predict(X_test)

        row = {
            "dataset": "california",
            "method": "SMOTE",
            "training_seed": -1,
            "sampling_seed": sampling_seed,
            "evaluation_seed": evaluation_seed,
            "training_rows": len(y_syn),
            "r2": r2_score(
                y_test, predictions
            ),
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
            f"Completed {len(completed)}/15",
            row,
            flush=True
        )

df = pd.DataFrame(results)

metrics = ["r2", "rmse", "mae"]

print("\nPER SAMPLING SEED SUMMARY:")

print(
    df.groupby("sampling_seed")[metrics]
    .agg(["mean", "std"])
    .to_string()
)

print("\nOVERALL SMOTE SUMMARY:")

print(
    df[metrics]
    .agg(["mean", "std"])
    .to_string()
)

# Compare against our completed experiments.
existing = pd.read_csv(
    RESULTS_DIR / "local_california_utility.csv"
)

combined = pd.concat(
    [existing, df],
    ignore_index=True
)

print("\nFINAL CALIFORNIA UTILITY COMPARISON:")

print(
    combined.groupby("method")[metrics]
    .agg(["mean", "std"])
    .to_string()
)

assert len(completed) == 15

print("\nALL 15 CALIFORNIA SMOTE EVALUATIONS COMPLETED")

print(
    "Elapsed minutes:",
    round((time.time() - start) / 60, 2)
)

print("Results saved:", OUTPUT_FILE)