from __future__ import annotations

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split

from .data import load_dataset


def train_model(
    csv_path: str | Path,
    artifact_dir: str | Path = "artifacts",
    *,
    test_size: float = 0.25,
    random_state: int = 42,
    use_smote: bool = True,
    dataset_kind: str = "external_dataset",
) -> dict:
    """Train without test leakage: split first, then fit TF-IDF and resample train only."""
    texts, labels, frame = load_dataset(csv_path)
    if len(texts) < 12:
        raise ValueError("At least 12 labelled, non-empty postings are required for a meaningful split.")

    x_train_text, x_test_text, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=random_state, stratify=labels
    )

    vectorizer = TfidfVectorizer(
        max_features=3000,
        stop_words="english",
        ngram_range=(1, 3),
        min_df=2,
        max_df=0.98,
        sublinear_tf=True,
    )
    x_train = vectorizer.fit_transform(x_train_text)
    x_test = vectorizer.transform(x_test_text)
    if x_train.shape[1] == 0:
        raise ValueError("TF-IDF produced no features. Check the text columns and dataset size.")

    # SMOTE is applied only to the training partition. The untouched test partition
    # retains the original class distribution for an honest hold-out evaluation.
    resampling = "class_weight_only"
    class_counts = y_train.value_counts()
    minority_count = int(class_counts.min())
    if use_smote and minority_count >= 6:
        sampler = SMOTE(random_state=random_state, k_neighbors=min(5, minority_count - 1))
        x_train, y_train = sampler.fit_resample(x_train, y_train)
        resampling = "SMOTE_on_training_partition"

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        max_features="sqrt",
        n_jobs=-1,
        random_state=random_state,
    )
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)
    fraud_index = list(model.classes_).index(1)
    fraud_scores = probabilities[:, fraud_index]
    metrics = {
        "dataset_kind": dataset_kind,
        "dataset_file": Path(csv_path).name,
        "rows_used": int(len(texts)),
        "train_rows_before_resampling": int(len(x_train_text)),
        "test_rows_untouched": int(len(x_test_text)),
        "resampling": resampling,
        "features": int(x_train.shape[1]),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "fraud_precision": float(precision_score(y_test, predictions, pos_label=1, zero_division=0)),
        "fraud_recall": float(recall_score(y_test, predictions, pos_label=1, zero_division=0)),
        "fraud_f1": float(f1_score(y_test, predictions, pos_label=1, zero_division=0)),
        "confusion_matrix_labels_0_1": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_test, predictions, labels=[0, 1], target_names=["legitimate", "fraudulent"],
            output_dict=True, zero_division=0,
        ),
    }
    if len(set(y_test.tolist())) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_test, fraud_scores))
    else:
        metrics["roc_auc"] = None

    output = Path(artifact_dir)
    output.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "vectorizer": vectorizer,
        "classes": [int(value) for value in model.classes_],
        "text_columns": [column for column in frame.columns if column != "fraudulent"],
        "dataset_kind": dataset_kind,
        "score_note": "predict_proba score; not calibrated as a real-world fraud probability",
    }
    joblib.dump(bundle, output / "jobguard_model.joblib")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    importances = pd.DataFrame({
        "feature": vectorizer.get_feature_names_out(),
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False).head(30)
    importances.to_csv(output / "top_features.csv", index=False)
    return metrics
