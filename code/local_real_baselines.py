import numpy as np
import pandas as pd
from pathlib import Path
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score

PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "tabddpm_results"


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


results = []

for dataset in ["churn2", "adult"]:

    DATA_DIR = PROJECT_DIR / "data" / dataset

    X_train, y_train, cat_features = load_data(
        DATA_DIR, "train"
    )

    X_val, y_val, _ = load_data(DATA_DIR, "val")
    X_test, y_test, _ = load_data(DATA_DIR, "test")

    print(f"\nDataset: {dataset}", flush=True)
    print(f"Training rows: {len(y_train)}")

    for eval_seed in range(3):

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
            "dataset": dataset,
            "method": "Real",
            "evaluation_seed": eval_seed,
            "training_rows": len(y_train),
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

        print(result, flush=True)

        pd.DataFrame(results).to_csv(
            RESULTS_DIR / "local_real_baselines.csv",
            index=False
        )

df = pd.DataFrame(results)

print("\nSummary:")

print(
    df.groupby("dataset")[
        ["macro_f1", "accuracy", "roc_auc"]
    ].agg(["mean", "std"])
)