# Source Review

This package is based on the supplied 34-page project report. Its described goal is classifying potentially fraudulent job postings using text features and a Random Forest classifier.

## Preserved design elements

- Python and pandas for data handling.
- TF-IDF with up to 3,000 features and n-grams from 1 to 3.
- Random Forest with 200 estimators, maximum depth 15, `min_samples_leaf=3`, `class_weight='balanced_subsample'`, `max_features='sqrt'` and `n_jobs=-1`.
- Optional SMOTE for the minority class.
- Tkinter desktop interface that reads a text file and displays a warning-oriented result.
- Russian-to-English translation as an optional path because the described training dataset is primarily English.

## Defects corrected from the appendix

The supplied source listing is a partial notebook/script export rather than a clean runnable application. Among the visible issues:

- `sns.countplot(...)` is called without an import for `seaborn`.
- A feature-sorting expression is split so that `.head(20)` is not attached to its method call correctly.
- `self.result.delete(1.0, tk.END` is missing a closing parenthesis.
- One `self.result.insert(...)` line is incorrectly indented.
- The GUI assumes that model and vectorizer files already exist, but those artifacts were not supplied.
- A hosted notebook path (`/content/sample_data/fake_job_postings.csv`) is hard-coded.

## Evaluation leakage corrected

The appendix applies TF-IDF and SMOTE before splitting into train and test data. That contaminates the evaluation. JobGuard splits first, fits TF-IDF on training text only and performs SMOTE only on the training partition.

## Translation and privacy

The report invokes Google Translate for Russian input but does not describe consent or data-handling safeguards. JobGuard makes translation optional and asks before sending the full text to the external provider. English text is processed locally.

## Claims not independently verified

The report claims up to 95% accuracy and its demo screenshot reports 59.4% fraud / 40.6% legitimate for one Russian example. The report's narrative for a different legitimate example mentions 98.7% on the safe class, while the corresponding screenshot itself shows 56.0% safe / 44.0% fraud. These values are copied source-report claims, not reproduced results, and the inconsistency is retained here as a provenance note rather than resolved by guessing.

No original dataset CSV, model artifact, training notebook output or independent benchmark was included. This package therefore does not claim to reproduce the report's stated accuracy.
