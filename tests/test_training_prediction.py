from pathlib import Path
import pandas as pd
import pytest
from jobguard.training import train_model
from jobguard.prediction import load_bundle, predict_text


def make_dataset(path: Path):
    rows = []
    for i in range(36):
        rows.append({
            "title": f"Customer support specialist {i}",
            "company_profile": "Established company with public careers page and office location.",
            "description": f"Full time role with clear duties, salary range and structured interview process number {i}.",
            "requirements": "Relevant experience and communication skills.",
            "fraudulent": 0,
        })
    for i in range(18):
        rows.append({
            "title": f"Work from home fast earnings {i}",
            "company_profile": "No verifiable company information is available.",
            "description": f"Guaranteed income no experience required pay a registration fee today number {i}.",
            "requirements": "Send bank details and pay upfront training deposit.",
            "fraudulent": 1,
        })
    pd.DataFrame(rows).to_csv(path, index=False)


def test_training_persists_bundle_and_metrics(tmp_path):
    data = tmp_path / "jobs.csv"
    output = tmp_path / "artifacts"
    make_dataset(data)
    metrics = train_model(data, output, random_state=7, dataset_kind="test_fixture")
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["test_rows_untouched"] > 0
    assert metrics["resampling"] in {"SMOTE_on_training_partition", "class_weight_only"}
    assert (output / "jobguard_model.joblib").is_file()
    assert (output / "metrics.json").is_file()
    bundle = load_bundle(output / "jobguard_model.joblib")
    prediction = predict_text("Work from home. Pay a registration fee and send bank details.", bundle)
    assert prediction["label"] in (0, 1)
    assert 0.0 <= prediction["fraud_score"] <= 1.0
    assert 0.0 <= prediction["legitimate_score"] <= 1.0


def test_missing_model_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_bundle(tmp_path / "missing.joblib")


def test_empty_prediction_rejected():
    with pytest.raises(ValueError):
        predict_text("   ", {"model": None, "vectorizer": None})
