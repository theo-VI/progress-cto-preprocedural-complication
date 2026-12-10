"""Generate entirely synthetic data to check installation and script execution."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def make_example(n=240, seed=17, repeated_participants=False):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({f"predictor_{i:02d}": rng.integers(0, 2, n).astype(float) for i in range(1, 21)})
    frame["predictor_01"] = rng.uniform(35, 85, n)
    frame["predictor_02"] = rng.integers(1, 5, n).astype(float)
    frame["predictor_03"] = rng.integers(1, 4, n).astype(float)
    frame["predictor_09"] = rng.uniform(5, 90, n)
    frame["predictor_11"] = rng.uniform(18, 40, n)
    frame["predictor_12"] = rng.integers(1, 5, n).astype(float)
    for field in ["predictor_14", "predictor_16"]:
        frame[field] = rng.integers(1, 4, n).astype(float)
    frame["exclusion_field"] = rng.integers(1, 4, n).astype(float)
    frame["comparator_lvef"] = rng.uniform(25, 70, n)
    frame["participant_id"] = [f"synthetic_{i//2 if repeated_participants else i:05d}" for i in range(n)]
    frame["center_id"] = rng.choice(["Center A", "Center B", "Center C"], n)
    frame["procedure_year"] = rng.integers(2015, 2026, n)
    frame["subgroup_field"] = rng.choice(["Group A", "Group B"], n)
    # Enriched event frequency is solely for fast software tests.
    risk = 1 / (1 + np.exp(-(-0.8 + 0.045*(frame.predictor_01-60) + 0.7*frame.predictor_13)))
    frame["outcome_mace"] = rng.binomial(1, risk)
    frame["outcome_perforation"] = rng.binomial(1, np.clip(risk*0.8, 0.05, 0.95))
    for i in range(1, 7):
        frame[f"component_{i:02d}"] = frame.outcome_mace if i == 1 else 0
    for field in [f"predictor_{i:02d}" for i in range(1, 21)] + ["comparator_lvef"]:
        frame.loc[rng.random(n) < 0.03, field] = np.nan
    # Exercise both cohort exclusions and retention of missing strategy/sex.
    frame.loc[0, "predictor_17"] = 3
    frame.loc[1, "exclusion_field"] = 4
    frame.loc[2, "exclusion_field"] = np.nan
    frame.loc[3, "predictor_17"] = np.nan
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/synthetic.csv")
    parser.add_argument("--rows", type=int, default=240)
    parser.add_argument("--repeated-participants", action="store_true")
    args = parser.parse_args()
    if args.rows < 100:
        parser.error("Use at least 100 synthetic rows")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    make_example(args.rows, repeated_participants=args.repeated_participants).to_csv(output, index=False)
    print(f"Saved entirely synthetic data to {output}")
