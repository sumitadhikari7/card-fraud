# Credit Card Fraud Detector

Explore, train, and score credit card transactions in Jupyter. The bundled XGBoost model scored **0.800 average precision** on the latest 56,746 benchmark transactions. At the chosen review cutoff, it flagged **49 of 74** known frauds, with **zero false alerts** in that test window.

## Start Jupyter

From the project directory, use Python 3.13 to create an environment and open Jupyter Notebook.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt notebook
python -m notebook
```

In Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.

## Notebook workflow

| Notebook | What you can do |
| --- | --- |
| [data_cleaning.ipynb](data_cleaning.ipynb) | Inspect deduplication, zero-amount transactions, and the chronological data windows. |
| [model_train.ipynb](model_train.ipynb) | Fit the candidates, compare validation rankings, view held-out metrics, and export the model. |
| [score_transactions.ipynb](score_transactions.ipynb) | Load the bundled model, score synthetic transactions, and optionally score a CSV. |

The first two notebooks read `creditcard.csv` from the project root. If your checkout has a Git LFS pointer, run `git lfs pull` or download and extract the original dataset into the same location. [Worldline and ULB benchmark dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The scoring notebook runs immediately with the bundled `fraud_detection_model.pkl`. Running all cells in the training notebook refreshes that bundle with the fitted pipeline, validation-selected cutoff, and evaluation report. The older `preprocessed_data.csv` was produced by a previous workflow. The current notebooks prepare the raw dataset directly.

### Train from the command line

With the same environment activated, use the trainer to reproduce the notebook's training workflow.

```bash
python train.py --data creditcard.csv --jobs 4
```

Use `--output path/to/model.pkl` to write a separate bundle.

## Training and validation

The pipeline removes 1,081 exact duplicates, sorts by elapsed time, and keeps transactions with equal timestamps in the same split. The approximate 60/20/20 split lets the holdout measure performance on later transactions.

| Window | Transactions | Known frauds | Used for |
| --- | ---: | ---: | --- |
| Train | 170,235 | 342 | Fit feature transformations and classifiers |
| Validation | 56,745 | 57 | Select the model by average precision and set its cutoff by fraud-class F1 |
| Test | 56,746 | 74 | Measure performance on the latest transactions |

The candidates are balanced logistic regression and six XGBoost configurations. XGBoost compares three feature sets with and without a positive-class weight. Each candidate uses the original training rows. The released model is the unweighted XGBoost candidate with engineered features and elapsed phase.

### Engineered features

Every candidate uses the 28 anonymized PCA components. The raw XGBoost candidates also use the original amount. The engineered variants replace that amount with two features and add three PCA deviation summaries.

| Feature | Calculation |
| --- | --- |
| Log amount | `log1p(Amount)` compresses large transaction amounts and handles zero |
| Zero amount | Binary indicator for `Amount == 0` |
| PCA deviations | Absolute deviations from the training medians, scaled by the training interquartile ranges and capped at 100. The model receives the maximum, the mean, and the count above 3. |
| Elapsed phase | Optional sine and cosine of the position within a 24-hour cycle measured from the first transaction |

The fitted transformations travel with the classifier in the exported pipeline and are applied automatically during scoring.

## Why precision and recall matter

Credit card fraud detection is a binary classification problem. A label of `0` means legitimate and `1` means fraud. Fraud makes up about 0.17% of the deduplicated data, so a model can achieve high accuracy while missing most fraud cases.

- **Recall** is the fraction of actual frauds the model flags. It helps you count the frauds caught and missed.
- **Precision** is the fraction of flagged transactions that are actually fraud. It tells you how much of the review queue consists of false alarms.
- **Average precision** summarizes how well the model ranks frauds across review cutoffs. A constant score yields average precision equal to the fraud rate, about 0.13% in this test window.
- **F1** is the harmonic mean of precision and recall. The trainer chooses the cutoff with the highest validation F1, preferring the higher cutoff when multiple values tie.

## Measured results

| Model | Validation AP | Test AP | Test precision | Test recall | Test F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Balanced logistic regression | 0.727 | 0.791 | 88.7% | 63.5% | 0.740 |
| Unweighted XGBoost with engineered features and elapsed phase | 0.786 | 0.800 | 100.0% | 66.2% | 0.797 |

The strongest raw-feature XGBoost candidate scored 0.782 validation AP under the same split. Average precision uses continuous scores. Each model's test precision, recall, and F1 use its own validation-selected cutoff.

The bundled model flags transactions at or above a score of approximately **0.789819**. These are the test counts at each model's own cutoff.

| Model | Fraud flagged | Fraud missed | Legitimate flagged | Legitimate below cutoff |
| --- | ---: | ---: | ---: | ---: |
| Balanced logistic regression | 47 | 27 | 6 | 56,666 |
| Selected XGBoost | 49 | 25 | 0 | 56,672 |

The benchmark covers two days in 2013. Scores are uncalibrated, so interpret them as ranking and review signals. The measured results describe this held-out window, and the app requires the dataset's anonymized feature representation.

## Optional Streamlit demo

The demo loads the same model and uses the same synthetic transactions as the scoring notebook.

```bash
python -m streamlit run app.py
```

Use the **Batch CSV** tab to download an example, upload transactions, and export the scores. Open the **Model performance** tab to see the precision–recall curve and confusion matrix. [Local Streamlit app](http://localhost:8501)

## Implementation files

| File | Purpose |
| --- | --- |
| [fraud_model.py](fraud_model.py) | Input validation, feature transformations, and scoring |
| [train.py](train.py) | Dataset preparation, candidate training, evaluation, and model export |
| [demo_inputs.py](demo_inputs.py) | Shared synthetic transactions and CSV parsing |
| [app.py](app.py) | Optional Streamlit demo |
