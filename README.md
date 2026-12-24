# DICE FEST 2026: Predicting Residential Energy Use

First-place solution for the DICE FEST 2026 Machine Learning Competition, by team **nga tau** from Universitas Gadjah Mada.

The task was to predict five energy figures for residential buildings from anonymised data about building size, building age, heating, climate and demographics. Submissions were scored with NRMSE averaged over the five targets, where lower is better.

| | |
|---|---|
| Final result | 1st place out of 10 finalist teams, final score 89.40 |
| Private leaderboard | 0.24846 NRMSE |
| Our cross-validation score | 0.25231 NRMSE |
| Data | 429,303 training rows, 183,987 test rows |

This repository holds the notebook we submitted for the preliminary round. The text inside the notebook is in Indonesian.

## What we found in the data

Checking the data before modelling gave us the biggest improvements.

**One target could be calculated exactly.** The clean building ratio (`target_clean_building_ratio`) comes straight from two columns:

```
round(100 * (bld_dim_01 - bld_dim_13) / bld_dim_01, 2)
```

This matches every training row. An easier rule, `100 - socio_demog_011`, was already right on 99.64% of rows, but the few rows it missed still cost us. Using the exact formula took our average score from 0.2701 to 0.2523.

**Another target barely needed a model.** Electric heating adoption is the same for every building in a subzone, so we look it up from the training data. That covers 91.9% of test rows. A small model handles subzones that are new in the test set.

**Gas use, energy intensity and floor area are linked.** Total gas equals gas per square metre times floor area on every training row, so we used each prediction to correct the other.

## How the predictions are made

1. **Pipeline A** trains seven residual neural networks and three XGBoost models. Its features compare each building with its subzone, its neighbouring subzones and its zone.
2. **Pipeline B** trains XGBoost, CatBoost and neural network models on energy-related features, such as heating demand times floor area, plus target encoding calculated out of fold.
3. **The blend** averages the models with weights found by cross-validation. An extra blending step is kept only if it lowers the error and wins in at least 4 of 5 folds.

We used random 5-fold validation because every test row falls in a zone that also appears in training. For a completely new area, expect a higher error than the numbers here.

## Results

NRMSE from 5-fold cross-validation:

| Target | Best single model | Final |
|---|---:|---:|
| Gas use | 0.2512 | 0.2450 |
| Electricity use | 0.3211 | 0.3156 |
| Gas use per square metre | 0.6640 | 0.6507 |
| Electric heating adoption | 0.0505 | 0.0503 |
| Clean building ratio | 0.0889 (simple rule) | 0.0000 (exact formula) |
| **Average** | | **0.2523** |

Gas per square metre is the hardest target. Most of the error that remains looks like noise that the available features cannot explain.

## Running the notebook

The easiest way is on Kaggle:

1. Open [the competition page](https://www.kaggle.com/competitions/dicefest-2026-machine-learning) and join to get access to the data. The data is not included in this repository.
2. Upload `notebook.ipynb`, add the competition data as input, and turn on a GPU.
3. Run all cells. Training took 131 minutes on two GPUs, and the ensemble steps add more time after that.

To run it on your own computer:

```bash
pip install -r requirements.txt
```

Then set `DATA_DIR_JURI` in the notebook to the folder containing `train.csv`, `test.csv` and `sample_submission.csv`.

Set `QUICK = True` in the first code cell for a short test with 60,000 rows and small models. The scores above come from the full run with `QUICK = False`. The output is `submission.csv`.

## Files

| File | Contents |
|---|---|
| `notebook.ipynb` | Data checks, features, training, ensemble and submission |
| `requirements.txt` | Python packages used by the notebook |

## Team

- Azhar Maulana ([GitHub](https://github.com/azharm2412), [portfolio](https://azharm.my.id/))
- Kukuh Agus Hermawan
