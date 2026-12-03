import numpy as np
import pandas as pd
import argparse
from pathlib import Path
from imblearn.over_sampling import SMOTENC
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from catboost import CatBoostClassifier

PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "tabddpm_results"

parser = argparse.ArgumentParser()
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()

SETTINGS = {
    "churn2": {"target": 26000, "k": 6},
    "adult": {"target": 216000, "k": 5}
}


def load_data(folder, split):
    X_num = np.load(folder / f"X_num_{split}.npy")
    X_cat = np.load(
        folder / f"X_cat_{split}.npy",
        allow_pickle=True
    ).astype(str)
    y = np.load(folder / f"y_{split}.npy").ravel()

    return X_num, X_cat, y


def make_dataframe(X_num, X_cat):
    X = pd.concat([
        pd.DataFrame(X_num),
        pd.DataFrame(X_cat.astype(str))
    ], axis=1)

    X.columns = [str(i) for i in range(X.shape[1])]
    return X


def generate_smote(X_num, X_cat, y, target, k, seed):

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X_num)

    X = make_dataframe(X_scaled, X_cat)

    n_num = X_num.shape[1]

    cat_features = list(range(n_num, X.shape[1]))

    classes, counts = np.unique(y, return_counts=True)

    expected = target * counts / counts.sum()
    allocated = np.floor(expected).astype(int)

    remaining = target - allocated.sum()

    order = np.argsort(-(expected - allocated))
    allocated[order[:remaining]] += 1

    strategy = {
        cls: int(count + extra)
        for cls, count, extra in zip(
            classes, counts, allocated
        )
    }

    smote = SMOTENC(
        categorical_features=cat_features,
        sampling_strategy=strategy,
        k_neighbors=k,
        random_state=seed
    )

    X_res, y_res = smote.fit_resample(X, y)

    # Exclude original real records.
    X_syn = X_res.iloc[len(y):].reset_index(drop=True)
    y_syn = np.asarray(y_res)[len(y):]

    num_syn = scaler.inverse_transform(
        X_syn.iloc[:, :n_num].to_numpy(dtype=float)
    )

    cat_syn = X_syn.iloc[:, n_num:].to_numpy(dtype=str)

    # Preserve discrete numerical features.
    for col in range(n_num):
        unique = np.unique(X_num[:, col])

        if (
            len(unique) <= 32
            and np.all(unique == np.round(unique))
        ):
            distances = np.abs(
                num_syn[:, col, None] - unique[None, :]
            )

            num_syn[:, col] = unique[
                distances.argmin(axis=1)
            ]

    assert len(y_syn) == target

    return num_syn, cat_syn, y_syn


results = []

results_file = RESULTS_DIR / (
    "local_smote_smoke.csv"
    if args.smoke
    else "local_smote_utility.csv"
)

if results_file.exists():
    results = pd.read_csv(results_file).to_dict("records")

completed = {
    (r["dataset"], r["sampling_seed"], r["evaluation_seed"])
    for r in results
}

datasets = ["churn2"] if args.smoke else SETTINGS.keys()

for dataset in datasets:

    settings = SETTINGS[dataset]
    data_dir = PROJECT_DIR / "data" / dataset

    X_num, X_cat, y = load_data(data_dir, "train")

    val_num, val_cat, y_val = load_data(data_dir, "val")
    test_num, test_cat, y_test = load_data(data_dir, "test")

    X_val = make_dataframe(val_num, val_cat)
    X_test = make_dataframe(test_num, test_cat)

    cat_features = list(
        range(X_num.shape[1], X_val.shape[1])
    )

    sample_seeds = range(1) if args.smoke else range(5)
    eval_seeds = range(1) if args.smoke else range(3)

    for sample_seed in sample_seeds:

        if all(
            (dataset, sample_seed, e) in completed
            for e in eval_seeds
        ):
            continue

        print(
            f"\nGenerating {dataset}, seed {sample_seed}",
            flush=True
        )

        num_syn, cat_syn, y_syn = generate_smote(
            X_num,
            X_cat,
            y,
            settings["target"],
            settings["k"],
            sample_seed
        )

        output_dir = (
            RESULTS_DIR
            / "local_smote_samples"
            / dataset
            / f"seed_{sample_seed}"
        )

        output_dir.mkdir(parents=True, exist_ok=True)

        np.save(output_dir / "X_num_train.npy", num_syn)
        np.save(output_dir / "X_cat_train.npy", cat_syn)
        np.save(output_dir / "y_train.npy", y_syn)

        print("Synthetic rows:", len(y_syn), flush=True)

        X_train = make_dataframe(num_syn, cat_syn)

        for eval_seed in eval_seeds:

            if (dataset, sample_seed, eval_seed) in completed:
                continue

            model = CatBoostClassifier(
                iterations=1000,
                learning_rate=0.03,
                depth=6,
                random_seed=eval_seed,
                task_type="CPU",
                cat_features=cat_features,
                verbose=False,
                allow_writing_files=False
            )

            model.fit(
                X_train,
                y_syn,
                eval_set=(X_val, y_val),
                early_stopping_rounds=50
            )

            predictions = model.predict(X_test).ravel()
            probabilities = model.predict_proba(X_test)[:, 1]

            result = {
                "dataset": dataset,
                "method": "SMOTE",
                "sampling_seed": sample_seed,
                "evaluation_seed": eval_seed,
                "training_rows": len(y_syn),
                "macro_f1": f1_score(
                    y_test, predictions, average="macro"
                ),
                "accuracy": accuracy_score(
                    y_test, predictions
                ),
                "roc_auc": roc_auc_score(
                    y_test, probabilities
                )
            }

            results.append(result)

            pd.DataFrame(results).to_csv(
                results_file, index=False
            )

            print(result, flush=True)

df = pd.DataFrame(results)

print("\nSummary:")
print(
    df.groupby("dataset")[
        ["macro_f1", "accuracy", "roc_auc"]
    ].agg(["mean", "std"])
)

print("\nResults saved:", results_file)