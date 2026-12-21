from __future__ import annotations

from pathlib import Path
import joblib


def load_bundle(model_path: str | Path = "artifacts/jobguard_model.joblib") -> dict:
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {path}. Train it first with scripts/train_model.py."
        )
    # joblib uses pickle internally. Only load model files from a trusted source.
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "model" not in bundle or "vectorizer" not in bundle:
        raise ValueError("The model artifact does not have the expected JobGuard format.")
    return bundle


def predict_text(text: str, bundle: dict) -> dict:
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("Vacancy text is empty.")
    vector = bundle["vectorizer"].transform([cleaned])
    model = bundle["model"]
    prediction = int(model.predict(vector)[0])
    probabilities = model.predict_proba(vector)[0]
    class_to_score = {int(label): float(score) for label, score in zip(model.classes_, probabilities)}
    fraud_score = class_to_score.get(1, 0.0)
    legitimate_score = class_to_score.get(0, 0.0)
    return {
        "label": prediction,
        "fraud_score": fraud_score,
        "legitimate_score": legitimate_score,
        "verdict": "Potentially suspicious" if prediction == 1 else "No strong fraud pattern detected",
    }
