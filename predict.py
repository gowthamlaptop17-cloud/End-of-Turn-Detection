import argparse, os
import pandas as pd
import joblib
from features import extract_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    clf = joblib.load(os.path.join(os.path.dirname(__file__), "model.joblib"))
    labels = pd.read_csv(os.path.join(args.data_dir, "labels.csv"))

    rows = []
    for _, row in labels.iterrows():
        wav_path = os.path.join(args.data_dir, row["audio_file"])
        feats = extract_features(wav_path, row["pause_start"]).reshape(1, -1)
        p_eot = float(clf.predict_proba(feats)[0, 1])
        rows.append({
            "turn_id": row["turn_id"],
            "pause_index": row["pause_index"],
            "p_eot": p_eot
        })

    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"Wrote {len(rows)} predictions to {args.out}")


if __name__ == "__main__":
    main()
