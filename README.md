# CS6140 Machine Learning Term Project

## TabDDPM: Replication and Critique

### Project Structure

- code/: Experimental evaluation, privacy analysis,
  result consolidation, and visualization scripts.
- notebooks/: Earlier experimental notebook.
- final_results/: Consolidated experimental results.
- final_results/figures/: Final PNG and PDF figures.
- requirements.txt: Local Python environment snapshot.
- tabddpm_commit.txt: Original repository commit.
- tabddpm_local_changes.patch: Local compatibility changes.

### Original Implementation

Repository:
https://github.com/yandex-research/tab-ddpm

Paper:
TabDDPM: Modelling Tabular Data with Diffusion Models
Kotelnikov et al., ICML 2023.

### Experimental Coverage

Datasets:
- Churn2
- Adult
- California Housing

Completed experiments:
- TabDDPM synthetic data generation
- Real-data and SMOTE baselines
- CatBoost downstream evaluation
- Adult XGBoost evaluation
- Independent Churn generator repetitions
- Sampling and evaluation seed variability
- Distance to closest record (DCR)
- Matched training and holdout proximity analysis

Final consolidated results contain:
- 96 classification evaluations
- 33 regression evaluations
- 15 additional XGBoost evaluations
- 40 proximity analyses

### Regenerating Figures

From the final_submission directory, run:

python3 code/local_final_plots.py

The plotting script uses the included consolidated CSV
files and does not require GPU access, model training,
or synthetic data generation.

### Experimental Dependencies

The experimental scripts expect the following folders
at the root of final_submission:

- data/
- tabddpm_results/

These folders contain the original datasets, generated
synthetic samples, model checkpoints, and intermediate
experimental results.

They are retained separately in the original project
directory and are not included in this lightweight
submission package.

The requirements file records the local environment
rather than a verified clean-install environment.

### Benchmark Sources

TVAE and CTAB-GAN+ results were obtained from the
official TabDDPM repository and were not independently
retrained.

Published benchmarks and independently reproduced
results are stored separately.

### Experimental Environment

Churn generators were trained using NVIDIA GPUs.
Adult and California generators were trained using
Apple Metal Performance Shaders (MPS).

Local compatibility changes are provided in the patch
file.

### Interpretation Notes

Reported standard deviations describe observed
experimental variability, not confidence intervals.

DCR measures proximity to reference records and does
not establish formal privacy guarantees.

