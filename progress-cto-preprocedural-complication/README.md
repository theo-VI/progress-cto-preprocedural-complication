# Three-phase binary-outcome model replication

One Python workflow supports `mace` and `perforation`. All input fields use generic
placeholders. No participant data, saved study results, private paths, or existing
model checkpoints are included. A synthetic-data generator is provided for testing.

The optional comparator implemented in the supplied analyses is **OPEN-CLEAN**,
which predicts perforation. This package retains that implementation under its
correct name; it does not implement a different score called OPEN-SAFE.

## Install and test

Use Python 3.12 or newer in a separate environment. The supplied dependency pins
were tested with Python 3.14. They describe the replication package's environment,
not a recovered environment lockfile from the original analyses.

```sh
python -m venv .venv
# Activate: Windows PowerShell: .venv\Scripts\Activate.ps1
# Activate: macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_methods
python make_example_data.py --output data/synthetic.csv
python run_analysis.py --data data/synthetic.csv --outcome mace --smoke-test --threads 1
python run_analysis.py --data data/synthetic.csv --outcome perforation --comparison open-clean --smoke-test --threads 1
```

`--smoke-test` intentionally changes folds, tuning budgets, estimator sizes,
bootstrap counts, and SHAP sample sizes. It verifies software operation only.
Remove it for the full methods. Full runs involve many thousands of fits and can
take hours or longer, depending on data size and hardware.

## Configure a dataset

Copy `config.example.json` to `config.local.json`. Edit each value in `columns`
to the corresponding source CSV column. The keys are the script's placeholders;
leave those unchanged. Alternatively, rename your CSV headers to the placeholders
and use the example configuration directly.

```json
{
  "columns": {
    "predictor_01": "YOUR_AGE_COLUMN",
    "predictor_17": "YOUR_SEX_COLUMN",
    "outcome_mace": "YOUR_BINARY_ENDPOINT_COLUMN"
  },
  "value_maps": {
    "predictor_17": {"Female": "0", "Male": "1", "Unknown": "3"}
  }
}
```

This is only a mapping illustration. Retain the complete candidate pool and the
required cohort fields from the full example configuration. Mappings are explicit;
the script does not search for alternative fields. Values in `value_maps` are
matched after trimming whitespace; mapping keys are case sensitive strings.
Unmapped values are retained. Map numeric-looking categories consistently, e.g.
`"1"` and `"1.0"` if both occur in your data.

See `data_dictionary.csv` for the 20 predictor constructs, types, units, and
additional roles. Generic predictor numbers retain the original candidate order.
Scientific construct labels are retained so another researcher can identify the
required variables; study-specific variable names are replaced throughout.

Required inputs are all 20 candidate predictors, `exclusion_field`, and the chosen
binary outcome. Only the selected outcome is required. `comparator_lvef` is required
only when the comparison is enabled. Center, procedure year, race subgroup, and the
six MACE audit components are optional. A missing component prevents the component
audit but does not redefine the direct outcome.

Provide `participant_id` whenever a person has multiple rows. Repeated identifiers
remain together in every outer/inner split and in the participant bootstrap. Missing
identifiers are treated as distinct rows. If this field is absent or all identifiers
are unique, rows are assumed independent. Center identifiers should be anonymous.

The cohort rules retain the supplied coding: exclude sex code 3, initial strategy
code 4, and missing chosen outcome. Missing sex or strategy is retained. Strategy
is never a model predictor. Outcomes accept 0/1 or the explicit yes/no equivalents
implemented by the parser; outcome code 2 is not silently interpreted as no.
Numeric predictors must use valid numeric units and ordinal codes. Review the
conversion audit for nonnumeric values converted to missing. The comparator uses
severe calcification code 4, prior bypass code 1 for yes and 0/2 for no, age in years,
lesion length in millimeters, and ejection fraction in percent.

## Run a full analysis

```sh
# MACE
python run_analysis.py --data data/dataset.csv --config config.local.json --outcome mace --output results

# Perforation, without comparison (the default)
python run_analysis.py --data data/dataset.csv --config config.local.json --outcome perforation --comparison none --output results

# Perforation, with the supplied published-score comparison
python run_analysis.py --data data/dataset.csv --config config.local.json --outcome perforation --comparison open-clean --output results
```

Other options: `--threads 4`, `--encoding latin1`, `--skip-shap`, and `--no-resume`.
Figures are saved using a noninteractive backend; no notebook, browser, or GUI is
required. No packages are installed automatically by the analysis.

## Preserved and revised methods

| Stage | Implemented method |
|---|---|
| Phase 1 | All 20 candidates offered to CatBoost, AdaBoost, ridge logistic regression, ExtraTrees, and bagging trees. Five outer folds repeated five times; three inner folds; eight tuning trials per learner per outer iteration. Calibrate from inner OOF predictions and select the learner with the highest AUC of averaged calibrated repeated OOF probabilities. |
| Phase 2 | Retain the original selected-learner procedure: 12 preliminary trials, cross-fitted inner permutation ranking with three repeats, 50 deeper tuning trials, and candidate subset sizes 6, 8, 10, 12, 15, and 20. Choose the smallest eligible subset by the one-standard-error rule, calibrate from inner OOF predictions, evaluate on the untouched outer fold, and calculate held-out permutation importance with ten repeats. |
| Phase 3 selection | Use the mean number of selected predictors across all 25 Phase 2 outer-training analyses; round with `floor(mean + 0.5)`. Retain that many predictors in descending selection frequency, then ascending mean permutation rank. Remaining ties use a fixed field order preserving the supplied analysis's order without exposing its field names. The final count is computed, not hard-coded. |
| Phase 3 validation and deployment | Refit that fixed predictor set on each original outer-training fold, reusing only the matching Phase 2 parameters, with fresh inner OOF calibration. Fit a final model and calibrator on the complete cohort using the updated predictor set. |

The MACE and perforation presets preserve their respective seeds (20260828 and
20260825), hyperparameter spaces, and subset-search behavior. MACE enqueues each
candidate feature set once before continuing its categorical feature-set search;
perforation searches categorical subset sizes. These differences are intentional.
Numeric imputation, scaling for ridge, and categorical encoding are fitted inside
each training fold. CatBoost handles numerical missingness natively and receives
an explicit missing-category label. There is no MICE, SMOTE, or significance-based
univariable feature screening.

The supplied revision reused an earlier full-cohort hyperparameter result. To
make this package runnable from scratch, Phase 3 first recreates that parameter
search (18 preliminary trials and 75 deep trials with the original one-standard-error
rule). It stores the resulting parameters and audit tables, then uses them to fit
the **updated fixed predictor set**. The preliminary search's chosen predictor set
does not replace the mean-size final set. This reproduces the revision's default
parameter-reuse route without requiring private checkpoints. The optional retuning
route from the source revision is not included.

The supplied revisions used CatBoost because it was the retained learner in those
runs. To preserve the original Phase 1 and Phase 2 selection procedure on a new
dataset, this package continues with whichever learner Phase 1 selects; it does
not override a different winner with CatBoost. The revised mean-size rule and
calibration apply to that winner. CatBoost winners also receive a native `.cbm`
export; every winner receives an importable Python model bundle.

## Interpretation and comparison

The original Phase 2 predictions evaluate fold-specific selection procedures.
The revised fixed-set OOF predictions evaluate the chosen final predictor set.
Both are saved separately. The fixed set is derived using the same cohort, so its
OOF results remain conditional on same-cohort learner and feature-set selection;
they do not remove that selection optimism. Neither set of results is an external
validation, and apparent full-cohort training performance is not reported.

Confidence intervals use 2,000 bootstrap samples overall and 1,000 for subgroup
analyses (500 for center AUCs), resampling participants when identifiers repeat.
They condition on fixed OOF predictions and do not repeat tuning or selection.
SHAP explains the complete calibrated probability function, using an independent
background of up to 100 rows and outcome-specific event/non-event sample limits.
SHAP summaries use an event-enriched evaluation sample; they are descriptive and
not prevalence-weighted population importance. The wrapper verifies its predictions
and SHAP additivity. SHAP can be disabled with `--skip-shap`.

OPEN-CLEAN comparison is optional and only available for perforation. The primary
analysis uses the same complete cases for both models. It retains the supplied
point rules and risk mapping: scores 0–1 → 2.2%, 2 → 3.3%, 3 → 4.4%, 4 → 8.2%,
5 → 14.9%, and 6–7 → 30.9%. Discrimination comparisons use the point score;
probability metrics use the mapped published risks, which merge some score levels.
The sensitivity analysis uses corresponding outer-training medians/modes for
missing comparator inputs. There is no local recalibration of published risks.
The supplied endpoint caveat is retained: the score used core-lab angiographic
perforation, which may differ from a local dataset's endpoint definition.

Paired AUC differences receive bootstrap intervals. Ordinary paired DeLong p-values
are reported only when observations are treated as independent, and are suppressed
for repeated participants, including in center comparisons. Enabling the comparator
does not add its ejection-fraction variable to the 20-candidate model pool.

Additional outputs retain missingness/type and numeric-conversion audits, regression
sample-size benchmarks for the 20 candidate constructs and encoding sensitivity,
additional benchmarks for the selected predictor set,
ROC/PR/calibration/decision curves, permutation importance, age/sex/era subgroups,
center analyses, fairness metrics at the 2% threshold, and descriptive predictor
comparisons. Descriptive p-values play no part in selection.
When ridge logistic is selected, a coefficient/odds-ratio table retains the source
method's meaningful numeric increments, categorical reference contrasts, and Platt
slope adjustment. These are penalized predictive contrasts without conventional
post-selection coefficient intervals.

## Outputs and checkpoint resume

Outputs go to `results/<outcome>/<run-signature>/`. The signature includes input
file content, mappings, outcome, package versions, execution mode, threads, and
analysis source hashes. Different data or settings receive a different folder.

- `phase1_*.csv`: learner comparisons and tuning history.
- `phase2_*.csv`: original nested selections, rankings, and procedure performance.
- `fixed_set_*.csv`: refits and importance for the revised predictor set.
- `historical_selection_frequency.csv`, `historical_subset_sizes.csv`, and
  `selection_rule_summary.csv`: Phase 2 evidence used by the revised rule.
- `parameter_source_*.csv`: full-cohort parameter-search provenance.
- `final_features.csv`, `final_hyperparameters.csv`, `final_model_specification.json`.
- `final_performance_ci.csv`, `oof_predictions.csv`, comparator and subgroup tables.
- `results.xlsx`, figure PNGs, `run_manifest.json`, and `checkpoints/`.
- `final_model_bundle.joblib`, plus `final_model.cbm` when CatBoost is selected.

Run the same command again to resume. Phase 1 and Phase 2 checkpoints are written
after each completed outer-fold/model analysis; an interrupted in-progress tuning
search is rerun. The full-cohort parameter search is checkpointed after completion.
Fixed-set calibration fits, outer models, interval calculations, and SHAP are also
checkpointed. Writes are atomic. Do not run concurrent processes into the same run
folder. `--no-resume` deliberately recomputes that run. Code or environment changes
generate a new signature and do not reuse older checkpoints.

Keep local data, configurations containing private field mappings, participant-level
OOF outputs, checkpoints, and fitted models out of a public methods repository. The
included `.gitignore` covers the default local locations. This repository package
contains only code, documentation, generic configuration, and a data dictionary.
Load joblib bundles only from trusted sources because they use Python serialization.

## Use a trained model

```sh
python predict.py --model results/OUTCOME/RUN_ID/final_model_bundle.joblib --data data/new_cases.csv --output results/new_predictions.csv
```

The prediction script reloads the model in a fresh process, reproduces numeric and
categorical preparation, and applies the stored Platt intercept and slope. A new
CSV needs the selected predictors only. Supply `--config config.local.json` if
the new CSV uses different headers. Predictions are returned for every input row;
the development cohort exclusions are not reapplied automatically. A native
CatBoost file by itself yields raw probabilities; the bundle includes calibration.

`workflow.py` contains the sequential scientific analysis, `model_support.py` the
importable estimator and reusable utilities, and `run_analysis.py` the command-line
interface. `predict.py`, `make_example_data.py`, and `test_methods.py` support reuse
and verification.
