"""
Inference script — loads saved model and generates submission CSV.
Run: python src/predict.py --test data/test.csv --out data/submission.csv
"""

import argparse
import pandas as pd
import numpy as np
import joblib
import os
import sys


def load_model(model_dir="models"):
    best_path     = os.path.join(model_dir, "best_model.pkl")
    ensemble_path = os.path.join(model_dir, "ensemble.pkl")

    if os.path.exists(best_path):
        artifact = joblib.load(best_path)
        print(f"✅ Loaded single best model from {best_path}")
        return artifact, "single"
    elif os.path.exists(ensemble_path):
        artifact = joblib.load(ensemble_path)
        print(f"✅ Loaded ensemble from {ensemble_path}")
        return artifact, "ensemble"
    else:
        sys.exit("❌ No trained model found. Run src/train.py first.")


def prepare_test(test_path, feature_cols=None):
    """Load test CSV and apply same feature engineering as training."""
    # Inline import to avoid circular dependency
    sys.path.insert(0, os.path.dirname(__file__))
    from train import engineer_features

    df = pd.read_csv(test_path)
    df = engineer_features(df)

    if feature_cols is not None:
        # Ensure identical column order as training
        missing = set(feature_cols) - set(df.columns)
        if missing:
            sys.exit(f"❌ Test data missing features: {missing}")
        df = df[["CoilID"] + feature_cols]

    return df


def predict(artifact, model_type, X_test):
    if model_type == "single":
        pipeline  = artifact["pipeline"]
        threshold = artifact["threshold"]
        proba = pipeline.predict_proba(X_test)[:, 1]
    else:
        # Ensemble: average probabilities across all sub-models
        probas = [info["pipeline"].predict_proba(X_test)[:, 1]
                  for info in artifact["models"]]
        proba = np.mean(probas, axis=0)
        threshold = artifact["threshold"]

    y_pred = (proba >= threshold).astype(int)
    return y_pred, proba, threshold


def main():
    parser = argparse.ArgumentParser(description="Generate submission for Hot Rolling defect detection")
    parser.add_argument("--test",      default="data/test.csv",       help="Path to test CSV")
    parser.add_argument("--out",       default="data/submission.csv",  help="Output path")
    parser.add_argument("--model_dir", default="models",               help="Model directory")
    args = parser.parse_args()

    artifact, model_type = load_model(args.model_dir)
    feature_cols = artifact.get("feature_cols", None)

    test_df = prepare_test(args.test, feature_cols)
    coil_ids = test_df["CoilID"].values
    X_test   = test_df[[c for c in test_df.columns if c != "CoilID"]].values

    y_pred, proba, threshold = predict(artifact, model_type, X_test)

    submission = pd.DataFrame({"CoilID": coil_ids, "Y": y_pred})
    submission.to_csv(args.out, index=False)

    print(f"\n{'─'*40}")
    print(f"Threshold used  : {threshold:.2f}")
    print(f"Total coils     : {len(y_pred)}")
    print(f"Flagged defects : {y_pred.sum()}  ({y_pred.mean()*100:.1f}%)")
    print(f"Submission saved: {args.out}")


if __name__ == "__main__":
    main()