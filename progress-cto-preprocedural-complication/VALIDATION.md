# Software validation

Validated on 2026-10-07 with Python 3.14 and the versions in `requirements.txt`.
All end-to-end runs used generated synthetic data and the explicit reduced-budget
`--smoke-test` mode. These checks do not reproduce the source cohort's numerical
results or replace a full-budget research run.

Completed checks:

- Eight focused tests passed: mean-size rounding, rank/order tie handling, invalid
  ranking rejection, grouped cross-validation, participant-cluster bootstrap,
  comparator cutoffs, input mapping, and calibrated model serialization.
- MACE completed with probability-scale SHAP and all reporting steps.
- Perforation completed with OPEN-CLEAN, SHAP, and repeated participant records.
- Perforation completed with comparison disabled, with the comparator-only input,
  other endpoint, and MACE audit components absent from the input CSV.
- In each run, both original-procedure and fixed-set OOF probabilities were finite
  and bounded, and final predictor counts matched the calculated rounded mean.
- Repeating the MACE command reused all 27 completed checkpoints without changing
  their contents or modification times.
- Saved ExtraTrees, AdaBoost, and bagging model bundles produced matching calibrated
  predictions after loading in a fresh Python process. A separately trained tiny
  CatBoost bundle also passed that fresh-process check.
- Package source/configuration scans found no supplied study identifiers, original
  input field names, personal paths, notebook magics, or interactive display imports.

The final ridge coefficient reporting branch was retained from the supplied method;
the end-to-end synthetic runs did not select ridge as their winning learner.

Generated data, test outputs, logs, checkpoints, and fitted models are excluded from
the distributed package.
