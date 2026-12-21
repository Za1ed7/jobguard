from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jobguard.training import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the JobGuard job-posting classifier.")
    parser.add_argument("--csv", required=True, help="Path to a labelled CSV dataset.")
    parser.add_argument("--artifacts", default=str(ROOT / "artifacts"), help="Output directory for model files.")
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--no-smote", action="store_true", help="Use class weights without SMOTE.")
    parser.add_argument("--demo", action="store_true", help="Mark this run as synthetic-demo data in its metrics.")
    args = parser.parse_args()
    metrics = train_model(
        args.csv,
        args.artifacts,
        test_size=args.test_size,
        use_smote=not args.no_smote,
        dataset_kind="synthetic_demo" if args.demo else "external_dataset",
    )
    print(json.dumps(metrics, indent=2))
    print(f"\nModel saved to: {Path(args.artifacts) / 'jobguard_model.joblib'}")


if __name__ == "__main__":
    main()
