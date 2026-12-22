# JobGuard

[![Tests](https://github.com/Za1ed7/jobguard/actions/workflows/tests.yml/badge.svg)](https://github.com/Za1ed7/jobguard/actions/workflows/tests.yml)
![CI Python](https://img.shields.io/badge/CI%20Python-3.12-blue?logo=python&logoColor=white)
[![License](https://img.shields.io/github/license/Za1ed7/jobguard?label=license)](https://github.com/Za1ed7/jobguard/blob/main/LICENSE)

**Author:** `Za1ed7`
**Project type:** Machine-learning prototype for fraudulent job-posting detection
**Language:** Python
**Interface:** Desktop application (Tkinter)

JobGuard analyzes job-posting text and estimates whether an advertisement contains patterns associated with employment scams. It combines TF-IDF text features with a Random Forest classifier and presents an interpretable warning-oriented result.

> **Important:** JobGuard is an educational research prototype. It cannot verify an employer or prove that a vacancy is legitimate. A low model score is not a safety guarantee. Always verify employers through independent, trusted channels and never pay money or share sensitive identity or banking data to obtain a job.

## Features

- Loads a job posting from a UTF-8 `.txt` file.
- Combines the posting fields used by the source project (title, location, company profile, description, requirements, benefits and related metadata).
- Converts text into TF-IDF features with word and phrase n-grams.
- Trains a `RandomForestClassifier` and reports accuracy, precision, recall, F1-score, ROC-AUC (when defined) and a confusion matrix.
- Handles class imbalance by applying SMOTE to the training partition only when there are enough minority-class examples. Otherwise, class weighting is used.
- Provides an English-language Tkinter interface with a fraud-risk score and a clear caution message.
- Supports optional Russian-to-English translation only after explicit user consent. Translation sends the vacancy text to an external translation service; it is not enabled silently.

## Project structure

```text
JobGuard/
├── data/
│   └── demo_jobs.csv              # synthetic smoke-test data; not a benchmark
├── docs/
│   ├── architecture.md
│   ├── model-and-evaluation.md
│   ├── security-review.md
│   ├── source-review.md
│   ├── testing.md
│   └── evidence/
├── scripts/
│   ├── train_model.py
│   └── run_app.py
├── src/jobguard/
│   ├── app.py
│   ├── data.py
│   ├── language.py
│   ├── prediction.py
│   ├── training.py
│   └── translation.py
├── tests/
├── .gitignore
├── pyproject.toml
└── requirements.txt
```

## Requirements

- Python 3.10 or newer
- Windows, macOS or Linux
- Tkinter (usually included with standard Python installers; on some Linux distributions it is a separate OS package)

Install the Python dependencies:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train a model

The original report describes the Kaggle Fake Job Posting dataset, but the dataset file and trained model artifact were not included with the supplied report. Obtain an authorized copy of the dataset and place it at `data/fake_job_postings.csv`.

The CSV must contain a `fraudulent` target column (`0` for legitimate and `1` for fraudulent) and at least one supported text column. The training script recognises the common Fake Job Posting columns, including `title`, `location`, `department`, `salary_range`, `company_profile`, `description`, `requirements`, `benefits`, `employment_type`, `required_experience`, `required_education`, `industry` and `function`.

```bash
python scripts/train_model.py --csv data/fake_job_postings.csv
```

The model, vectorizer, metrics and top feature importances are written to `artifacts/`. These generated artifacts are intentionally excluded from Git by `.gitignore`.

### Run a local smoke-test training

A small synthetic dataset is included only to verify that the pipeline and UI can be exercised end-to-end:

```bash
python scripts/train_model.py --csv data/demo_jobs.csv --demo
```

**Do not use metrics from `demo_jobs.csv` as evidence of real-world model quality.** The rows are synthetic and deliberately simplified. Use a representative, properly licensed dataset and an untouched test set for meaningful evaluation.

## Launch the desktop application

After training has produced `artifacts/jobguard_model.joblib`:

```bash
python scripts/run_app.py
```

Select a UTF-8 text file containing a vacancy and choose **Analyze vacancy**. English text is analyzed locally. For Russian text, the app asks whether you want to send the text to Google Translate through the optional `deep-translator` package. If you decline, the text is not sent and the model does not classify it. Install that optional integration with `pip install ".[translation]"` from the repository root, or `pip install "deep-translator>=1.11,<2.0"` if you are not installing the package itself.

## Reproducible tests

```bash
python -m pytest
```

## Model interpretation

The displayed fraud-risk score is the classifier's `predict_proba` output. It is a model score, **not a calibrated probability that a vacancy is fraudulent**. The app deliberately uses warning-oriented wording rather than declaring a posting “safe”. Performance depends on dataset quality, class balance, language, distribution shift and the quality of the translation (when used).

See [the model and evaluation notes](docs/model-and-evaluation.md), [the source review](docs/source-review.md) and [the security review](docs/security-review.md) before relying on any result.

## Evidence

The evidence folder contains English-language recreations of the interface and result examples from the supplied report. The displayed percentages are copied from that report's screenshots and are **not independently reproduced benchmark results**. The original report itself contains a conflicting safe-class percentage in its narrative; this is documented in `docs/source-review.md`.

## License and dataset

No third-party job-posting dataset is redistributed in this repository. Check the dataset's own license and terms before downloading or using it. No license is granted here for external datasets, pretrained artifacts or third-party marks.
