"""Apply a locally trained model bundle to a new CSV in a fresh Python process."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from model_support import clean_text, prepare_input


def predict_frame(bundle, raw, config=None):
    frame = prepare_input(raw, bundle["config"] if config is None else config)
    features = bundle["selected_features"]
    missing = sorted(set(features) - set(frame))
    if missing:
        raise ValueError("Missing selected predictors: " + ", ".join(missing))
    frame = frame[features].copy()
    for field in features:
        if field in bundle["numeric_features"]:
            frame[field] = pd.to_numeric(clean_text(frame[field]), errors="coerce").astype(float)
            if np.isinf(frame[field]).any():
                raise ValueError(f"Infinite numeric values in {field}")
        else:
            values = clean_text(frame[field])
            frame[field] = values.astype(object).where(values.notna(), np.nan)
    raw_probability = bundle["model"].predict_proba(frame)[:, 1]
    intercept, slope = bundle["platt_calibrator"]
    calibrated = expit(intercept + slope * logit(np.clip(raw_probability, 1e-6, 1-1e-6)))
    return pd.DataFrame({"source_row": np.arange(len(raw)), "raw_probability": raw_probability,
                         "calibrated_probability": calibrated})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Trusted final_model_bundle.joblib")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", help="Optional replacement input column mappings")
    parser.add_argument("--encoding", default="utf-8")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config else None
    bundle = joblib.load(args.model)
    predictions = predict_frame(bundle, pd.read_csv(args.data, encoding=args.encoding), config)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output, index=False)
    print(f"Saved {len(predictions)} predictions to {output}")


if __name__ == "__main__":
    main()
