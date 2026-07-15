import os
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from features import extract_features, FEATURE_NAMES


def build_dataset(data_dir):
    labels = pd.read_csv(os.path.join(data_dir, "labels.csv"))
    X, y, groups = [], [], []
    for _, row in labels.iterrows():
        wav_path = os.path.join(data_dir, row["audio_file"])
        X.append(extract_features(wav_path, row["pause_start"]))
        y.append(1 if row["label"] == "eot" else 0)
        groups.append(row["turn_id"])
    return np.array(X), np.array(y), np.array(groups)


if __name__ == "__main__":
    Xe, ye, ge = build_dataset("eot_data/english")
    Xh, yh, gh = build_dataset("eot_data/hindi")

    X = np.vstack([Xe, Xh])
    y = np.concatenate([ye, yh])
    groups = np.concatenate([ge, gh])

    gkf = GroupKFold(n_splits=5)
    aucs = []
    for tr_idx, va_idx in gkf.split(X, y, groups):
        clf = GradientBoostingClassifier(
            n_estimators=200, max_depth=2, learning_rate=0.06, random_state=0
        )
        clf.fit(X[tr_idx], y[tr_idx])
        p = clf.predict_proba(X[va_idx])[:, 1]
        aucs.append(roc_auc_score(y[va_idx], p))
    print("CV AUC:", np.mean(aucs), aucs)
    print("n_features =", len(FEATURE_NAMES))

    final_clf = GradientBoostingClassifier(
        n_estimators=200, max_depth=2, learning_rate=0.06, random_state=0
    )
    final_clf.fit(X, y)
    joblib.dump(final_clf, "model.joblib")
    print("Saved model.joblib")
