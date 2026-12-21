# Model and Evaluation

## Method

JobGuard follows the report's core approach:

1. Combine vacancy fields such as title, location, company profile, description, requirements, benefits and employment metadata.
2. Convert the combined English text to sparse TF-IDF features using unigrams, bigrams and trigrams.
3. Train a `RandomForestClassifier` with 200 trees, a maximum depth of 15, minimum leaf size of 3, balanced subsample weights and a fixed random seed.
4. Evaluate on an untouched, stratified hold-out partition.

## Leakage prevention

The original appendix fits TF-IDF and applies SMOTE before the train/test split. This allows information from test data to influence feature selection and synthetic training samples, making reported test performance optimistic. JobGuard corrects the order:

- Split raw text and labels first.
- Fit the vectorizer only on training text.
- Transform the test text with that fitted vectorizer.
- Apply SMOTE only to the training vectors. The test set remains untouched.
- If the training minority class is too small for SMOTE, use the classifier's class weighting without synthetic resampling.

## Metrics

The training script records accuracy, fraud-class precision, fraud-class recall, fraud-class F1, ROC-AUC when both test labels are present, confusion matrix and a classification report. No fixed accuracy is promised. Metrics depend on the dataset, split, language and class distribution.

The small `data/demo_jobs.csv` file is synthetic and designed only to check that training and prediction run. Its metrics are not a benchmark and must not be used to claim model effectiveness.

## Score interpretation

`predict_proba` outputs are reported as model scores. They have not been calibrated against real-world fraud prevalence. They should not be described as objectively measured probabilities or as certainty that a posting is safe/fraudulent.

## Dataset requirement

The supplied report describes a Kaggle Fake Job Posting dataset with a `fraudulent` label and fields for vacancy content and metadata. The actual dataset CSV and trained model files were not attached. Users must obtain an authorized dataset copy separately and verify its license and schema.
