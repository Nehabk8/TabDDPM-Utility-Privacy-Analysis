# Reproducibility

## Experiment Design

| Dataset | Generator Seeds | Sampling Seeds | Evaluation Seeds | Synthetic Rows per Sample |
|---|---|---|---|---|
| Churn | 0, 1, 2 | 0-4 | 0-2 | 26000 |
| Adult | 0 | 0-4 | 0-2 | 216000 |
| California | 0 | 0-4 | 0-2 | 52800 |

## Training

The configs directory contains the configuration
files for all five independently trained generators.

The training_logs directory contains their recorded
training losses.

All generators were trained for 30000 steps.

Churn generators were trained on NVIDIA GPUs.
Adult and California generators were trained using
Apple MPS.

The original repository commit and local compatibility
patch are included.

## Sampling

All five samples per generator were generated using
the corresponding trained model.

For Churn, sampling seed 0 used the original CUDA
samples, while seeds 1-4 were generated locally
using MPS.

Adult and California samples were generated using MPS.

Local sampling batch size was reduced to 2000.

The saved training configurations contain the original
sampling settings, which were overridden during local
sampling.

## Evaluation

All primary downstream evaluations used CatBoost.

Classification metrics:
- Macro F1
- Accuracy
- ROC-AUC

Regression metrics:
- R-squared
- RMSE
- MAE

Adult additionally used XGBoost.

Real validation data was used for early stopping.
Final performance was measured on real test data.

Fixed downstream evaluator hyperparameters were
used instead of the original paper's tuned settings.

SMOTE synthetic sample counts were matched to
TabDDPM within each dataset.

## Proximity Analysis

DCR was calculated using Euclidean distance after
training-fitted feature preprocessing.

Numerical features were MinMax scaled.
Categorical features were one-hot encoded.
Targets were excluded from distance calculations.

Equal-sized training and holdout reference sets
were used for the matched proximity comparison.

DCR is not a formal privacy guarantee.

## Regenerating Final Outputs

The included consolidated CSV files are sufficient
to regenerate all final figures:

python3 code/local_final_plots.py

Full experimental execution additionally requires
the original datasets and intermediate artifacts
in data/ and tabddpm_results/.

Training and sampling were executed through direct
calls to the original repository's training and
sampling functions.

The complete original terminal commands are not
included in this package.

The provided environment snapshot has not been
validated as a clean installation.

## External Benchmarks

TVAE and CTAB-GAN+ were not independently retrained.
Their results were extracted from the official
TabDDPM repository.

Published benchmarks are distinguished from our
independently reproduced results.

