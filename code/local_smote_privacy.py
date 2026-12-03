import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.neighbors import NearestNeighbors

PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "tabddpm_results"

OUTPUT_DIR = RESULTS_DIR / "local_smote_privacy"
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

    nn = NearestNeighbors(
        n_neighbors=1,
        metric="euclidean",
        n_jobs=-1
    )

    nn.fit(reference)

    # Process in batches to limit memory usage.
    distances = []

    batch_size = 5000

    for start in range(0, len(synthetic), batch_size):

        batch = synthetic[start:start + batch_size]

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


all_results = []
summary_rows = []

for dataset in ["churn2", "adult"]:

    print(f"\nDataset: {dataset}", flush=True)

    data_dir = PROJECT_DIR / "data" / dataset

    train_num, train_cat = load_features(data_dir)

    test_num, test_cat = load_features(
        data_dir, "test"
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

    # Equal-sized training and holdout references.
    n_reference = min(len(X_train), len(X_test))

    rng = np.random.default_rng(42)

    train_indices = rng.choice(
        len(X_train),
        n_reference,
        replace=False
    )

    test_indices = rng.choice(
        len(X_test),
        n_reference,
        replace=False
    )

    train_ref = X_train[train_indices]
    test_ref = X_test[test_indices]

    np.savez_compressed(
        OUTPUT_DIR / f"{dataset}_reference_indices.npz",
        train_indices=train_indices,
        test_indices=test_indices
    )

    for seed in range(5):

        print(
            f"Analyzing {dataset}, SMOTE seed {seed}",
            flush=True
        )

        folder = (
            RESULTS_DIR
            / "local_smote_samples"
            / dataset
            / f"seed_{seed}"
        )

        syn_num, syn_cat = load_features(folder)

        X_syn = transform(syn_num, syn_cat)

        d_full = nearest_distances(X_syn, X_train)

        d_train = nearest_distances(X_syn, train_ref)

        d_test = nearest_distances(X_syn, test_ref)

        result = {
            "dataset": dataset,
            "method": "SMOTE",
            "sampling_seed": seed,
            "synthetic_rows": len(X_syn),
            "reference_size": n_reference,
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

        all_results.append(result)

        summary_rows.append({
            "dataset": dataset,
            "sampling_seed": seed,
            "full_training_dcr": np.mean(d_full),
            "matched_training_dcr": np.mean(d_train),
            "matched_holdout_dcr": np.mean(d_test),
            "closer_to_training_rate":
                result["closer_to_training_rate"],
            "exact_match_rate":
                result["full_training_dcr"]["exact_match_rate"]
        })

        np.savez_compressed(
            OUTPUT_DIR /
            f"{dataset}_seed_{seed}_distances.npz",
            full_training=d_full,
            matched_training=d_train,
            matched_holdout=d_test
        )

        with open(
            OUTPUT_DIR / "dcr_results.json", "w"
        ) as f:
            json.dump(all_results, f, indent=4)

        pd.DataFrame(summary_rows).to_csv(
            OUTPUT_DIR / "dcr_summary.csv",
            index=False
        )

        print(json.dumps(result, indent=4), flush=True)


df = pd.DataFrame(summary_rows)

print("\nFINAL SUMMARY:")

print(
    df.groupby("dataset")[
        [
            "full_training_dcr",
            "matched_training_dcr",
            "matched_holdout_dcr",
            "closer_to_training_rate",
            "exact_match_rate"
        ]
    ].agg(["mean", "std"]).to_string()
)

print("\nPrivacy results saved:", OUTPUT_DIR)