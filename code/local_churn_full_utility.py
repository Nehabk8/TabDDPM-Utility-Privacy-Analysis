import numpy as np
import pandas as pd
from pathlib import Path
from catboost import CatBoostClassifier
from sklearn.metrics import (
    f1_score, accuracy_score, roc_auc_score
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data/churn2"
RESULTS_DIR = PROJECT_DIR / "tabddpm_results"

MODEL_FOLDERS = {
    0: "churn_train_seed_0",
    1: "churn_corrected_seed_1",
    2: "churn_corrected_seed_2"
}


def load_data(folder, split):

    X_num = np.load(folder / f"X_num_{split}.npy")

    X_cat = np.load(
        folder / f"X_cat_{split}.npy",
        allow_pickle=True
    ).astype(str)

    y = np.load(folder / f"y_{split}.npy").ravel()

    X = pd.concat([
        pd.DataFrame(X_num),
        pd.DataFrame(X_cat)
    ], axis=1)

    X.columns = [str(i) for i in range(X.shape[1])]

    cat_features = list(
        range(X_num.shape[1], X.shape[1])
    )

    return X, y, cat_features


X_val, y_val, _ = load_data(DATA_DIR, "val")
X_test, y_test, _ = load_data(DATA_DIR, "test")

results_file = RESULTS_DIR / "local_churn_full_utility.csv"

# Reuse our previous nine evaluations.
if results_file.exists():
    results = pd.read_csv(results_file).to_dict("records")
else:
    results = pd.read_csv(
        RESULTS_DIR / "local_churn_utility.csv"
    ).to_dict("records")

completed = {
    (
        r["training_seed"],
        r["sampling_seed"],
        r["evaluation_seed"]
    )
    for r in results
}

print("Existing evaluations:", len(completed), flush=True)

for training_seed, folder in MODEL_FOLDERS.items():

    for sampling_seed in range(5):

        if all(
            (training_seed, sampling_seed, e) in completed
            for e in range(3)
        ):
            continue

        if sampling_seed == 0:
            source = RESULTS_DIR / folder
        else:
            source = (
                RESULTS_DIR / "local_tabddpm_samples"
                / f"train_{training_seed}_sample_{sampling_seed}"
            )

        X_train, y_train, cat_features = load_data(
            source, "train"
        )

        assert len(y_train) == 26000

        for eval_seed in range(3):

            key = (training_seed, sampling_seed, eval_seed)

            if key in completed:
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
                y_train,
                eval_set=(X_val, y_val),
                early_stopping_rounds=50
            )

            predictions = model.predict(X_test).ravel()
            probabilities = model.predict_proba(X_test)[:, 1]

            result = {
                "training_seed": training_seed,
                "sampling_seed": sampling_seed,
                "evaluation_seed": eval_seed,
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
            completed.add(key)

            pd.DataFrame(results).to_csv(
                results_file, index=False
            )

            print(
                f"Completed {len(completed)}/45",
                result,
                flush=True
            )

df = pd.DataFrame(results).sort_values([
    "training_seed",
    "sampling_seed",
    "evaluation_seed"
])

df.to_csv(results_file, index=False)

metrics = ["macro_f1", "accuracy", "roc_auc"]

print("\nPER GENERATOR SUMMARY:")
print(df.groupby("training_seed")[metrics].agg(["mean", "std"]))

sample_means = df.groupby(
    ["training_seed", "sampling_seed"]
)[metrics].mean()

print("\nSAMPLING VARIABILITY WITHIN EACH GENERATOR:")
print(sample_means.groupby("training_seed").std())

generator_means = df.groupby("training_seed")[metrics].mean()

print("\nBETWEEN-GENERATOR VARIABILITY:")
print(generator_means.agg(["mean", "std"]))

print("\nOVERALL DESCRIPTIVE SUMMARY:")
print(df[metrics].agg(["mean", "std"]))

assert len(completed) == 45

print("\nALL 45 UTILITY EVALUATIONS COMPLETED")
print("Results saved:", results_file)