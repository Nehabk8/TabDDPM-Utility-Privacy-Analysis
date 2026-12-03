import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["VECLIB_MAXIMUM_THREADS"] = "2"

import json
import time
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data/california"
RESULTS_DIR = PROJECT_DIR / "tabddpm_results"

OUTPUT_DIR = (
    RESULTS_DIR / "local_california_privacy"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_FOLDERS = {
    "SMOTE": (
        RESULTS_DIR
        / "local_smote_samples"
        / "california"
    ),
    "TabDDPM": (
        RESULTS_DIR
        / "local_california_tabddpm_samples"
    )
}


def load_features(folder, split="train"):

    X = np.load(
        folder / f"X_num_{split}.npy"
    ).astype(float)

    assert X.shape[1] == 8
    assert np.isfinite(X).all()

    return X


def nearest_distances(synthetic, reference):

    with threadpool_limits(limits=2):

        nn = NearestNeighbors(
            n_neighbors=1,
            metric="euclidean",
            n_jobs=2
        ).fit(reference)

        distances = []

        for start in range(
            0, len(synthetic), 2000
        ):

            batch = synthetic[start:start + 2000]

            d, _ = nn.kneighbors(batch)

            distances.append(d.ravel())

    return np.concatenate(distances)


def summarize(distances):

    return {
        "mean": float(np.mean(distances)),
        "median": float(np.median(distances)),
        "std": float(np.std(distances)),
        "p05": float(np.percentile(distances, 5)),
        "p95": float(np.percentile(distances, 95)),
        "exact_match_rate": float(
            np.mean(distances < 1e-10)
        )
    }


X_train_raw = load_features(DATA_DIR)
X_test_raw = load_features(DATA_DIR, "test")

assert len(X_train_raw) == 13209
assert len(X_test_raw) == 4128

# Fit preprocessing only on real training data.
scaler = MinMaxScaler().fit(X_train_raw)

X_train = scaler.transform(X_train_raw)
X_test = scaler.transform(X_test_raw)

# Equal-sized training and holdout reference sets.
REFERENCE_SIZE = min(
    len(X_train), len(X_test)
)

reference_file = (
    OUTPUT_DIR / "california_reference_indices.npz"
)

if reference_file.exists():

    references = np.load(reference_file)

    train_indices = references["train_indices"]
    test_indices = references["test_indices"]

else:

    rng = np.random.default_rng(42)

    train_indices = rng.choice(
        len(X_train),
        size=REFERENCE_SIZE,
        replace=False
    )

    test_indices = rng.choice(
        len(X_test),
        size=REFERENCE_SIZE,
        replace=False
    )

    np.savez_compressed(
        reference_file,
        train_indices=train_indices,
        test_indices=test_indices
    )

train_ref = X_train[train_indices]
test_ref = X_test[test_indices]

assert len(train_ref) == len(test_ref) == 4128

results_file = OUTPUT_DIR / "dcr_results.json"

if results_file.exists():

    all_results = json.loads(
        results_file.read_text()
    )

else:

    all_results = []

completed = {
    (r["method"], r["sampling_seed"])
    for r in all_results
}

start = time.time()

print("Existing analyses:", len(completed))
print("CPU thread limit: 2")
print("Full training size:", len(X_train))
print("Matched reference size:", len(train_ref))

for method, folder in SAMPLE_FOLDERS.items():

    for sampling_seed in range(5):

        key = (method, sampling_seed)

        if key in completed:
            continue

        print(
            f"\nAnalyzing {method}, seed {sampling_seed}",
            flush=True
        )

        source = folder / f"seed_{sampling_seed}"

        X_syn_raw = load_features(source)

        assert len(X_syn_raw) == 52800

        X_syn = scaler.transform(X_syn_raw)

        print("Computing full training DCR...")
        d_full = nearest_distances(
            X_syn, X_train
        )

        print("Computing matched training DCR...")
        d_train = nearest_distances(
            X_syn, train_ref
        )

        print("Computing matched holdout DCR...")
        d_test = nearest_distances(
            X_syn, test_ref
        )

        result = {
            "dataset": "california",
            "method": method,
            "training_seed":
                0 if method == "TabDDPM" else -1,
            "sampling_seed": sampling_seed,
            "synthetic_rows": len(X_syn),
            "reference_size": len(train_ref),
            "full_training_dcr":
                summarize(d_full),
            "matched_training_dcr":
                summarize(d_train),
            "matched_holdout_dcr":
                summarize(d_test),
            "closer_to_training_rate": float(
                np.mean(
                    (d_train < d_test)
                    & ~np.isclose(d_train, d_test)
                )
            ),
            "tie_rate": float(
                np.mean(
                    np.isclose(d_train, d_test)
                )
            )
        }

        np.savez_compressed(
            OUTPUT_DIR
            / f"{method}_seed_{sampling_seed}.npz",
            full_training=d_full,
            matched_training=d_train,
            matched_holdout=d_test
        )

        all_results.append(result)
        completed.add(key)

        temporary_file = results_file.with_suffix(
            ".tmp"
        )

        temporary_file.write_text(
            json.dumps(all_results, indent=4)
        )

        temporary_file.replace(results_file)

        print(
            f"Completed {len(completed)}/10",
            flush=True
        )

rows = []

for r in all_results:

    rows.append({
        "dataset": r["dataset"],
        "method": r["method"],
        "training_seed": r["training_seed"],
        "sampling_seed": r["sampling_seed"],
        "full_training_dcr":
            r["full_training_dcr"]["mean"],
        "matched_training_dcr":
            r["matched_training_dcr"]["mean"],
        "matched_holdout_dcr":
            r["matched_holdout_dcr"]["mean"],
        "closer_to_training_rate":
            r["closer_to_training_rate"],
        "exact_match_rate":
            r["full_training_dcr"]["exact_match_rate"],
        "tie_rate":
            r["tie_rate"]
    })

df = pd.DataFrame(rows).sort_values(
    ["method", "sampling_seed"]
)

df.to_csv(
    OUTPUT_DIR / "dcr_summary.csv",
    index=False
)

metrics = [
    "full_training_dcr",
    "matched_training_dcr",
    "matched_holdout_dcr",
    "closer_to_training_rate",
    "exact_match_rate"
]

print("\nPER SAMPLING SEED:")
print(df.to_string(index=False))

print("\nFINAL CALIFORNIA PRIVACY COMPARISON:")

print(
    df.groupby("method")[metrics]
    .agg(["mean", "std"])
    .to_string()
)

assert len(completed) == 10

print("\nALL 10 CALIFORNIA PRIVACY ANALYSES COMPLETED")

print(
    "Elapsed minutes:",
    round((time.time() - start) / 60, 2)
)

print("Results saved:", OUTPUT_DIR)