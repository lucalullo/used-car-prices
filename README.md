# Used Car Prices

A tabular regression experiment using engineered vehicle specifications, iterative imputation, target-mean encoding, log transformations and a LightGBM regressor.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white) ![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg) [![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/lucalullo/used-car-prices)

[Kaggle notebook](https://www.kaggle.com/code/lucalullo/used-car-prices) · [GitHub repository](https://github.com/lucalullo/used-car-prices) · [Original notebook](used-car-prices.ipynb)

[![LightGBM regression with full-table target encoding before the holdout split. The saved validation MAE of 17,374 is exploratory because validation labels influence encoded features.](project-infographic.png)](project-infographic.png)

[View full-size infographic](project-infographic.png)

## Overview

The Kaggle notebook converts raw vehicle descriptions into structured attributes. It fits an iterative imputer for selected numerical values, computes category-wise means of the log target and trains LightGBM with early stopping. The archived notebook reveals an important validation limitation: target encoding is performed before the holdout split.

## Methodology

- Standardize accident history and title status; extract vehicle age, horsepower, displacement and cylinder count.
- Fit an iterative imputer on the full labeled table and transform test inputs.
- Transform the target using `log1p`; encode categories using mean log prices calculated from all labeled rows.
- Log-transform mileage and horsepower and create an 80/20 split with seed 42.
- Fit LightGBM (`max_depth=10`, learning rate 0.008, up to 8,000 trees, 50-round early stopping) on the log target.
- Evaluate MAE after `expm1`; refit on all rows using `int(best_iter * 1.15)` trees and export predictions.

```text
Vehicle data + full labeled target
    → Iterative imputation + target encoding BEFORE split
    → 80/20 split → LightGBM / early stopping
    → Inverse transform → MAE → final submission
```

## Observed results

| Measurement | Saved value | Context |
| --- | ---: | --- |
| Best iteration | 3,536 | Early stopping on log-target validation loss |
| Validation L1 | 0.341951 | Log-target scale, saved best iteration |
| Validation MAE | 17,374 | Original target units, after inverse transform |

The notebook fits its category-to-target mappings using all labeled rows before splitting. Consequently, validation labels influence the validation features. The imputer is also fitted before the split. The saved MAE is therefore **not an unbiased out-of-sample estimate** and is not a Kaggle leaderboard score. The final model uses a tree count derived from the best iteration (3,536 × 1.15, truncated to 4,066).

Evidence: cells 11, 14-17, 20-25.

## Getting started

### Requirements

Python 3, Jupyter, pandas, NumPy, scikit-learn, LightGBM, Matplotlib and Seaborn.

For local study, install the main dependencies in a suitable Python environment:

```bash
python -m pip install jupyter pandas numpy scikit-learn lightgbm matplotlib seaborn
```

### Data and execution

Attach the [Playground Series Season 4 Episode 9 competition data](https://www.kaggle.com/competitions/playground-series-s4e9/data). The notebook reads competition train/test CSVs from `/kaggle/input/competitions/playground-series-s4e9/`. Competition files are not included.

For the hosted environment, open the Kaggle notebook linked above. For local study, start Jupyter in the project directory:

```bash
jupyter notebook
```

Open [used-car-prices.ipynb](used-car-prices.ipynb). If paths, dependencies or runtime settings need adjustment, use a separate working copy. Keep the archived export unchanged.

## Repository structure

```text
used-car-prices/
├── README.md
├── project-infographic.png
├── used-car-prices.ipynb
├── .gitignore
└── LICENSE
```

## Documentation

- [Project infographic](project-infographic.png) - visual overview, results and interpretation.
- [Original notebook](used-car-prices.ipynb) - archived implementation and saved outputs. Cell references in this README and infographic use one-based notebook positions, including Markdown cells. The Kaggle link may show a newer revision unless a specific version is linked.

## Limitations

- Target leakage: all labeled rows contribute to target encoding before the holdout split; the reported MAE may be optimistic.
- The imputer is fitted before splitting. Fit preprocessing on training folds and use out-of-fold target encoding for a future independent evaluation.
- The notebook uses one validation split and manually specified model settings, not systematic tuning.
- Reported MAE is not a leaderboard score and is not evidence of performance in other vehicle markets.

## Project status

Archived notebook experiment. The repository preserves the original Kaggle export, including its code, metadata and saved outputs. The documentation describes the archived run; it does not report a new experiment.

## Related projects

- [House Prices](https://github.com/lucalullo/house-prices)
- [Building Decision Trees](https://github.com/lucalullo/building-decision-trees)
- [Automated Tabular ML for Kaggle Competitions](https://github.com/lucalullo/automated-tabular-ml-for-kaggle-competitions)

## License

This repository is licensed under the [MIT License](LICENSE). Third-party datasets and dependencies are subject to their respective terms.

## Author

Created by [Luca Lullo](https://github.com/lucalullo).

[Portfolio](https://www.lucalullo.dev/) · [Kaggle](https://www.kaggle.com/lucalullo) · [GitHub](https://github.com/lucalullo)
