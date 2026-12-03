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
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder
)
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "tabddpm_results"
DATA_DIR = PROJECT_DIR / "data/adult"

SAMPLES_DIR = (
    RESULTS_DIR / "local_adult_tabddpm_samples"
)

OUTPUT_DIR = (
    RESULTS_DIR / "local_adult_tabddpm_privacy"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_features(folder, split="train"):

    X_num = np.load(
        folder / f"X_num_{split}.npy",
        allow_pickle=True
    ).astype(float)

    X_cat = np.load(
        folder / f"X_cat_{split}.npy",
        allow_pickle=True
    ).astype(str)

    return X_num, X_cat


def nearest_distances(synthetic, reference):

    with threadpool_limits(limits=2):

        nn = NearestNeighbors(
            n_neighbors=1,
            metric="euclidean",
            n_jobs=2
        ).fit(reference)

        distances = []

        for start in range(0, len(synthetic), 2000):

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


train_num, train_cat = load_features(DATA_DIR)

test_num, test_cat = load_features(
    DATA_DIR, "test"
)

scaler = MinMaxScaler().fit(train_num)

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
).fit(train_cat)


def transform(X_num, X_cat):

    return np.hstack([
        scaler.transform(X_num),
        encoder.transform(X_cat)
    ])


X_train = transform(train_num, train_cat)
X_test = transform(test_num, test_cat)

# Reuse the exact reference sets used for SMOTE.
references = np.load(
    RESULTS_DIR
    / "local_smote_privacy"
    / "adult_reference_indices.npz"
)

train_ref = X_train[references["train_indices"]]
test_ref = X_test[references["test_indices"]]

assert len(train_ref) == len(test_ref) == 16281

results_file = OUTPUT_DIR / "dcr_results.json"

if results_file.exists():

    all_results = json.loads(
        results_file.read_text()
    )

else:

    all_results = []

completed = {
    r["sampling_seed"] for r in all_results
}

start = time.time()

print("Existing analyses:", len(completed))
print("CPU thread limit: 2")
print("Matched reference size:", len(train_ref))

for sampling_seed in range(5):

    if sampling_seed in completed:
        continue

    print(
        f"\nAnalyzing Adult sampling seed {sampling_seed}",
        flush=True
    )

    source = SAMPLES_DIR / f"seed_{sampling_seed}"

    syn_num, syn_cat = load_features(source)

    X_syn = transform(syn_num, syn_cat)

    assert len(X_syn) == 216000

    print("Computing full training DCR...", flush=True)
    d_full = nearest_distances(X_syn, X_train)

    print("Computing matched training DCR...", flush=True)
    d_train = nearest_distances(X_syn, train_ref)

    print("Computing matched holdout DCR...", flush=True)
    d_test = nearest_distances(X_syn, test_ref)

    result = {
        "dataset": "adult",
        "method": "TabDDPM",
        "training_seed": 0,
        "sampling_seed": sampling_seed,
        "synthetic_rows": len(X_syn),
        "reference_size": len(train_ref),
        "full_training_dcr": summarize(d_full),
        "matched_training_dcr": summarize(d_train),
        "matched_holdout_dcr": summarize(d_test),
        "closer_to_training_rate": float(
            np.mean(
                (d_train < d_test)
                & ~np.isclose(d_train, d_test)
            )
        ),
        "tie_rate": float(
            np.mean(np.isclose(d_train, d_test))
        )
    }

    np.savez_compressed(
        OUTPUT_DIR / f"seed_{sampling_seed}.npz",
        full_training=d_full,
        matched_training=d_train,
        matched_holdout=d_test
    )

    all_results.append(result)
    completed.add(sampling_seed)

    temporary_file = results_file.with_suffix(".tmp")

    temporary_file.write_text(
        json.dumps(all_results, indent=4)
    )

    temporary_file.replace(results_file)

    print(
        f"Completed {len(completed)}/5",
        flush=True
    )

rows = []

for r in all_results:

    rows.append({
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
            r["full_training_dcr"]["exact_match_rate"]
    })

df = pd.DataFrame(rows).sort_values("sampling_seed")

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

print("\nOVERALL SUMMARY:")
print(df[metrics].agg(["mean", "std"]).to_string())

assert len(completed) == 5

print("\nALL 5 ADULT PRIVACY ANALYSES COMPLETED")

print(
    "Elapsed minutes:",
    round((time.time() - start) / 60, 2)
)

print("Results saved:", OUTPUT_DIR)