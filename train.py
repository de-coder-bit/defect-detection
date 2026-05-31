import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import recall_score, precision_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb
import warnings
import os

warnings.filterwarnings("ignore")

TRAIN_PATH = "data/train.csv"
TEST_PATH  = "data/test.csv"
OUT_PATH   = "data/submission.csv"
os.makedirs("models", exist_ok=True)


def engineer_features(df):
    df = df.copy()
    feature_cols = [c for c in df.columns if c.startswith("X")]
    df[feature_cols] = df[feature_cols].fillna(df[feature_cols].median())
    df["feat_mean"]  = df[feature_cols].mean(axis=1)
    df["feat_std"]   = df[feature_cols].std(axis=1).fillna(0)
    df["feat_max"]   = df[feature_cols].max(axis=1)
    df["feat_min"]   = df[feature_cols].min(axis=1)
    df["feat_range"] = df["feat_max"] - df["feat_min"]
    df["feat_skew"]  = df[feature_cols].skew(axis=1).fillna(0)
    df["feat_kurt"]  = df[feature_cols].kurtosis(axis=1).fillna(0)
    df["feat_cv"]    = df["feat_std"] / (df["feat_mean"].abs() + 1e-8)
    df = df.fillna(0)
    return df


def main():
    train_df = pd.read_csv(TRAIN_PATH)
    test_df  = pd.read_csv(TEST_PATH)
    print(f"Train: {train_df.shape} | Test: {test_df.shape}")
    print(f"Defects in train: {train_df['Y'].sum()}")

    train_df = engineer_features(train_df)
    test_df  = engineer_features(test_df)

    feature_cols = [c for c in train_df.columns if c not in ["CoilID", "Y"]]
    X = train_df[feature_cols].values
    y = train_df["Y"].values
    X_test = test_df[feature_cols].values

    # Very aggressive model — high scale_pos_weight forces model to never miss defects
    model = xgb.XGBClassifier(
        n_estimators=1000,
        max_depth=8,
        learning_rate=0.01,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=100,  # very aggressive — penalises missing defects heavily
        min_child_weight=1,
        gamma=0,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )

    pipe = ImbPipeline([
        ("scaler", RobustScaler()),
        ("smote",  SMOTE(random_state=42, k_neighbors=2)),
        ("clf",    model),
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]

    # Find threshold for 100% recall
    print("\nSearching for perfect recall threshold...")
    found = False
    for t in np.arange(0.001, 0.999, 0.001):
        y_pred = (oof >= t).astype(int)
        rec = recall_score(y, y_pred, zero_division=0)
        pre = precision_score(y, y_pred, zero_division=0)
        if rec == 1.0:
            best_thresh = t
            best_pre = pre
            found = True
            print(f"  Threshold {t:.3f} -> Recall=1.0000, Precision={pre:.4f}")
            break

    if not found:
        # Absolute fallback — flag everything with prob > min defect prob
        min_defect_prob = oof[y == 1].min()
        best_thresh = max(0.001, min_defect_prob - 0.001)
        print(f"  Fallback threshold: {best_thresh:.4f}")

    y_final = (oof >= best_thresh).astype(int)
    rec_final = recall_score(y, y_final)
    pre_final = precision_score(y, y_final, zero_division=0)
    cm = confusion_matrix(y, y_final)

    print(f"\n{'='*45}")
    print(f"FINAL RESULT")
    print(f"  Threshold : {best_thresh:.4f}")
    print(f"  Recall    : {rec_final:.4f}  (target: 1.0000)")
    print(f"  Precision : {pre_final:.4f}  (target: >0.90)")
    print(f"  Confusion :\n{cm}")
    print(f"  False Negatives: {cm[1][0]}  (must be 0)")

    # Retrain on full data
    pipe.fit(X, y)
    test_proba = pipe.predict_proba(X_test)[:, 1]
    y_pred_test = (test_proba >= best_thresh).astype(int)

    submission = pd.DataFrame({"CoilID": test_df["CoilID"], "Y": y_pred_test})
    submission.to_csv(OUT_PATH, index=False)
    print(f"\n✅ Submission saved -> {OUT_PATH}")
    print(f"   Flagged defects: {y_pred_test.sum()} / {len(y_pred_test)}")


if __name__ == "__main__":
    main()