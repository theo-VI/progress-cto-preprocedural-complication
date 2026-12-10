"""Three-phase binary-outcome replication workflow.

Run through run_analysis.py. The sequential analysis keeps the original phase
logic together; reusable estimators and deployment helpers live in model_support.py.
No data, notebook outputs, or pre-existing study checkpoints are distributed.
"""
import hashlib, json, math, os, platform, re, sys, time, warnings
from pathlib import Path
from importlib.metadata import version
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu, norm
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, auc, average_precision_score,
    balanced_accuracy_score, brier_score_loss, confusion_matrix, f1_score,
    log_loss, matthews_corrcoef, precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from model_support import (NativeCatBoost, atomic_joblib_dump, file_sha256,
    select_mean_subset, prepare_input, smoke_parameters, make_splits,
    bootstrap_indices, open_clean_from_components)

def display(value):
    """Plain-terminal replacement for interactive display."""
    if isinstance(value, pd.DataFrame):
        print(value.head(25).to_string(index=False), flush=True)
    else:
        print(str(value), flush=True)


def run_analysis(args):

    # Configuration and outcome choice. Seeds and full budgets match the sources.
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    OUTCOME_NAME = args.outcome
    OUTCOME = "outcome_" + OUTCOME_NAME
    OUTCOME_LABEL = "MACE" if OUTCOME_NAME == "mace" else "perforation"
    EVENTS_LABEL = OUTCOME_LABEL + " events"
    SEED = 20260828 if OUTCOME_NAME == "mace" else 20260825
    SETTINGS = {"shap_events": 300 if OUTCOME_NAME == "mace" else 200,
                "shap_nonevents": 900 if OUTCOME_NAME == "mace" else 400,
                "table_columns": ("No event", "Event", "Missing no event", "Missing event")}
    if args.smoke_test:
        SETTINGS.update(shap_events=3, shap_nonevents=5)
    DATA_PATH = Path(args.data).resolve()
    if not DATA_PATH.is_file():
        raise FileNotFoundError(DATA_PATH)
    RUN_COMPARISON = args.comparison == "open-clean"
    if RUN_COMPARISON and OUTCOME_NAME != "perforation":
        raise ValueError("OPEN-CLEAN is defined only for perforation; use --comparison none for MACE.")
    OUTER_SPLITS, OUTER_REPEATS, INNER_SPLITS = (2, 1, 2) if args.smoke_test else (5, 5, 3)
    PHASE1_TRIALS = 1 if args.smoke_test else 8
    PHASE2_RANKING_TRIALS = 1 if args.smoke_test else 12
    PHASE2_DEEP_TRIALS = 2 if args.smoke_test else 50
    FINAL_RANKING_TRIALS = 1 if args.smoke_test else 18
    FINAL_DEEP_TRIALS = 2 if args.smoke_test else 75
    OUTER_TUNING_TRIALS, FINAL_TUNING_TRIALS = PHASE2_DEEP_TRIALS, FINAL_DEEP_TRIALS
    INNER_PERMUTATION_REPEATS, OUTER_PERMUTATION_REPEATS = (1, 1) if args.smoke_test else (3, 10)
    BOOTSTRAPS, SUBGROUP_BOOTSTRAPS = (10, 10) if args.smoke_test else (2000, 1000)
    SUBSET_SIZES = [6, 8, 10, 12, 15, 20]
    MODEL_THREADS = args.threads
    RESUME = not args.no_resume
    TUNING_MODE = "reuse_fold_parameters"
    PIPELINE_VERSION = "three-phase-mean-subset-1.0"
    SELECTION_RULE = "Top k by selection frequency; mean rank then prespecified field order breaks ties; k = floor(mean subset size + 0.5)"
    VALIDATION_SCOPE = ("Conditional internal validation after same-cohort learner and predictor-set selection; "
                        "selection optimism is not removed")
    MODEL_NAMES = ["CatBoost", "AdaBoost", "Ridge logistic", "ExtraTrees", "Bagging trees"]
    MODEL_COLORS = dict(zip(MODEL_NAMES, ["#156082", "#8064A2", "#70AD47", "#ED7D31", "#4472C4"]))
    FINAL_COLOR, OPEN_CLEAN_COLOR, PLOT_BLUE, FIGURE_WHITE = "#156082", "#EC2F2F", "#EAF4FB", "#FFFFFF"
    DCA_MAX, FAIRNESS_THRESHOLD = 0.15, 0.02
    PROBABILITY_CUTOFFS = np.array([0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15])
    ANTICIPATED_AUC_FOR_SAMPLE_SIZE, TARGET_SHRINKAGE = 0.68, 0.90
    PACKAGE_VERSIONS = {name: version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn", "catboost", "optuna", "joblib", "shap", "matplotlib", "seaborn", "openpyxl"]}
    DATA_SHA256 = file_sha256(DATA_PATH)
    signature_payload = {"version": PIPELINE_VERSION, "outcome": OUTCOME_NAME,
        "data_sha256": DATA_SHA256, "config": config, "seed": SEED,
        "smoke_test": args.smoke_test, "comparison": args.comparison, "shap": not args.skip_shap,
        "threads": MODEL_THREADS, "packages": PACKAGE_VERSIONS,
        "source_sha256": {p: file_sha256(Path(__file__).with_name(p)) for p in
                           ["workflow.py", "model_support.py", "run_analysis.py"]}}
    RUN_SIGNATURE = hashlib.sha256(json.dumps(signature_payload, sort_keys=True).encode()).hexdigest()[:20]
    OUTPUT_DIR = Path(args.output) / OUTCOME_NAME / RUN_SIGNATURE
    CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "run_manifest.json").write_text(json.dumps(signature_payload, indent=2), encoding="utf-8")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    np.random.seed(SEED)
    plt.rcParams.update({"figure.dpi": 115, "savefig.dpi": 120 if args.smoke_test else 300,
                         "font.size": 11, "axes.titlesize": 13})
    print(f"Outcome: {OUTCOME_LABEL}; outputs: {OUTPUT_DIR.resolve()}", flush=True)
    if args.smoke_test:
        print("SMOKE TEST: reduced budgets and estimator sizes; results are not research estimates.", flush=True)

    def cache_path(stage):
        return CHECKPOINT_DIR / f"{RUN_SIGNATURE}_{stage}.joblib"

    def save_cache(stage, payload):
        atomic_joblib_dump(payload, cache_path(stage))

    def load_cache(stage):
        path = cache_path(stage)
        return joblib.load(path) if RESUME and path.is_file() else None


    CANDIDATE_PREDICTORS = [
        "predictor_01", "predictor_02", "predictor_03", "predictor_04", "predictor_05",
        "predictor_06", "predictor_07", "predictor_08", "predictor_09",
        "predictor_10", "predictor_11", "predictor_12", "predictor_13", "predictor_14",
        "predictor_15", "predictor_16", "predictor_17", "predictor_18",
        "predictor_19", "predictor_20",
    ]
    FEATURE_LABELS = {
        "predictor_01": "Age", "predictor_02": "Calcification", "predictor_03": "Stump morphology",
        "predictor_04": "Side branch at proximal cap", "predictor_05": "Prior target-lesion attempt",
        "predictor_06": "Good distal landing zone", "predictor_07": "Proximal cap ambiguity",
        "predictor_08": "Diabetes mellitus", "predictor_09": "Occlusion length (mm)",
        "predictor_10": "Interventional collaterals", "predictor_11": "BMI", "predictor_12": "CAD presentation",
        "predictor_13": "Prior CABG", "predictor_14": "Distal opacification",
        "predictor_15": "Peripheral arterial disease", "predictor_16": "Proximal tortuosity",
        "predictor_17": "Sex", "predictor_18": "Prior heart failure",
        "predictor_19": "Distal cap at bifurcation", "predictor_20": "Anemia",
    }
    CONTINUOUS_FEATURES = ["predictor_01", "predictor_09", "predictor_11"]
    ORDINAL_FEATURES = ["predictor_02", "predictor_14", "predictor_16"]
    NOMINAL_FEATURES = ["predictor_03", "predictor_12", "predictor_17"]
    BINARY_FEATURES = [x for x in CANDIDATE_PREDICTORS if x not in CONTINUOUS_FEATURES + ORDINAL_FEATURES + NOMINAL_FEATURES]
    NUMERIC_FEATURES = CONTINUOUS_FEATURES + ORDINAL_FEATURES
    CATEGORICAL_FEATURES = NOMINAL_FEATURES + BINARY_FEATURES
    STRATEGY_FIELD = "exclusion_field"
    COMPARATOR_ONLY = ["comparator_lvef"] if RUN_COMPARISON else []
    CENTER_FIELD, PATIENT_FIELD, TIME_FIELD = "center_id", "participant_id", "procedure_year"
    assert len(CANDIDATE_PREDICTORS) == len(set(CANDIDATE_PREDICTORS)) == 20
    assert set(NUMERIC_FEATURES).isdisjoint(CATEGORICAL_FEATURES)
    assert set(NUMERIC_FEATURES + CATEGORICAL_FEATURES) == set(CANDIDATE_PREDICTORS)


    def model_type(feature):
        return ("continuous" if feature in CONTINUOUS_FEATURES else "ordinal" if feature in ORDINAL_FEATURES
                else "nominal" if feature in NOMINAL_FEATURES else "binary/categorical")

    # Preserve deterministic source tie ordering while anonymizing field names.
    FEATURE_TIE_ORDER = ['predictor_01', 'predictor_20', 'predictor_11', 'predictor_12', 'predictor_02', 'predictor_08', 'predictor_19', 'predictor_14', 'predictor_17', 'predictor_06', 'predictor_10', 'predictor_09', 'predictor_15', 'predictor_05', 'predictor_13', 'predictor_18', 'predictor_07', 'predictor_16', 'predictor_04', 'predictor_03']
    PREDICTORS = list(CANDIDATE_PREDICTORS)
    predictor_dictionary = pd.DataFrame({"clinical_predictor": [FEATURE_LABELS[x] for x in PREDICTORS],
        "field": PREDICTORS, "model_type": [model_type(x) for x in PREDICTORS]})


    # Input cohort and endpoint audit
    def clean_text(series):
        return (series.astype("string").str.strip()
                .replace({"": pd.NA, "nan": pd.NA, "NaN": pd.NA, "None": pd.NA, "NA": pd.NA}))

    def numeric_field(series):
        # Ordinary float64 prevents pd.NA from producing ambiguous NumPy Boolean values.
        return pd.to_numeric(clean_text(series), errors="coerce").astype(float)

    def parse_binary_outcome(series, name=OUTCOME):
        raw = clean_text(series).str.lower()
        numeric = pd.to_numeric(raw, errors="coerce")
        out = pd.Series(np.nan, index=series.index, dtype=float)
        out.loc[numeric.isin([0, 1])] = numeric.loc[numeric.isin([0, 1])]
        out.loc[raw.isin(["yes", "y", "true", "present", "checked"])] = 1.0
        out.loc[raw.isin(["no", "n", "false", "absent", "unchecked"])] = 0.0
        invalid = raw.notna() & out.isna()
        if invalid.any():
            raise ValueError(f"Unrecognized {name} values: {sorted(raw[invalid].unique().tolist())[:20]}")
        return out

    raw_data = prepare_input(pd.read_csv(DATA_PATH, low_memory=False, encoding=args.encoding), config)
    raw_data = raw_data.assign(__source_row__=np.arange(len(raw_data)))

    required = CANDIDATE_PREDICTORS + [OUTCOME, STRATEGY_FIELD] + COMPARATOR_ONLY
    missing_required = [column for column in required if column not in raw_data.columns]
    if missing_required:
        raise KeyError("Required exact dataset fields are missing: " + ", ".join(missing_required))

    outcome_all = parse_binary_outcome(raw_data[OUTCOME])

    outcome_conflicts = pd.DataFrame(columns=["source_row", "direct_mace", "component_mace"])
    if OUTCOME_NAME == "mace":
        # Audit the direct MACE field against the six component fields when available.
        # The audit never changes the endpoint used for modeling.
        mace_components = [
            "component_01", "component_02",
            "component_03", "component_04",
            "component_05", "component_06",
        ]
        if all(column in raw_data.columns for column in mace_components):
            component_frame = pd.DataFrame({column: parse_binary_outcome(raw_data[column], column) for column in mace_components})
            component_mace = pd.Series(np.nan, index=raw_data.index, dtype=float)
            component_mace.loc[component_frame.eq(1).any(axis=1)] = 1.0
            component_mace.loc[component_frame.notna().all(axis=1) & component_frame.eq(0).all(axis=1)] = 0.0
            comparable = outcome_all.notna() & component_mace.notna()
            conflict = comparable & outcome_all.ne(component_mace)
            outcome_conflicts = pd.DataFrame({
                "source_row": raw_data.loc[conflict, "__source_row__"],
                "direct_mace": outcome_all.loc[conflict],
                "component_mace": component_mace.loc[conflict],
            })
            outcome_audit = pd.DataFrame([
                {"definition": "Direct MACE outcome", "evaluated_n": int(outcome_all.notna().sum()), "event_or_conflict_n": int(outcome_all.eq(1).sum()), "rate": outcome_all.mean()},
                {"definition": "Six-component reconstruction", "evaluated_n": int(component_mace.notna().sum()), "event_or_conflict_n": int(component_mace.eq(1).sum()), "rate": component_mace.mean()},
                {"definition": "Direct/component conflicts", "evaluated_n": int(comparable.sum()), "event_or_conflict_n": int(conflict.sum()), "rate": conflict.loc[comparable].mean()},
            ])
        else:
            missing_components = [column for column in mace_components if column not in raw_data.columns]
            outcome_audit = pd.DataFrame([{
                "definition": "Direct MACE outcome", "evaluated_n": int(outcome_all.notna().sum()),
                "event_or_conflict_n": int(outcome_all.eq(1).sum()), "rate": outcome_all.mean(),
                "note": "Component audit unavailable; missing: " + " | ".join(missing_components),
            }])
    else:
        outcome_audit = pd.DataFrame([{
            "definition": f"Direct dataset {OUTCOME}", "evaluated_n": int(outcome_all.notna().sum()),
            "event_or_conflict_n": int(outcome_all.eq(1).sum()), "rate": outcome_all.mean(),
        }])

    gender_code = numeric_field(raw_data["predictor_17"])
    strategy_code = numeric_field(raw_data[STRATEGY_FIELD])
    exclude_gender = gender_code.eq(3).fillna(False).astype(bool)
    exclude_strategy = strategy_code.eq(4).fillna(False).astype(bool)
    exclude_outcome = outcome_all.isna()
    keep = ~exclude_gender & ~exclude_strategy & ~exclude_outcome

    after_gender = ~exclude_gender
    after_strategy = after_gender & ~exclude_strategy
    cohort_flow = pd.DataFrame([
        {"step": "Rows in dataset.csv", "excluded_at_step": 0, "retained": len(raw_data)},
        {"step": "Exclude predictor_17 code 3", "excluded_at_step": int(exclude_gender.sum()), "retained": int(after_gender.sum())},
        {"step": "Exclude explicit no-first-strategy code 4", "excluded_at_step": int((after_gender & exclude_strategy).sum()), "retained": int(after_strategy.sum())},
        {"step": f"Exclude missing {OUTCOME_LABEL} outcome", "excluded_at_step": int((after_strategy & exclude_outcome).sum()), "retained": int(keep.sum())},
    ])

    data = raw_data.loc[keep].copy().reset_index(drop=True)
    y = parse_binary_outcome(data[OUTCOME]).astype(int)
    source_rows = data["__source_row__"].to_numpy()

    # All 20 candidates are prepared exactly as in the original notebooks; the model uses only the selected k.
    X = pd.DataFrame(index=data.index)
    conversion_audit = []
    for feature in CANDIDATE_PREDICTORS:
        if feature in NUMERIC_FEATURES:
            original_nonmissing = clean_text(data[feature]).notna()
            X[feature] = numeric_field(data[feature])
            conversion_audit.append({"field": feature, "nonmissing_raw": int(original_nonmissing.sum()),
                                     "nonmissing_model": int(X[feature].notna().sum()),
                                     "values_lost_during_numeric_conversion": int((original_nonmissing & X[feature].isna()).sum())})
        else:
            cleaned = clean_text(data[feature])
            X[feature] = cleaned.astype(object).where(cleaned.notna(), np.nan)
            conversion_audit.append({"field": feature, "nonmissing_raw": int(X[feature].notna().sum()),
                                     "nonmissing_model": int(X[feature].notna().sum()), "values_lost_during_numeric_conversion": 0})

    patient_groups = None
    if PATIENT_FIELD in data.columns:
        participant_id = clean_text(data[PATIENT_FIELD])
        participant_id = participant_id.fillna(pd.Series([f"missing_patient_row_{i}" for i in data.index], index=data.index))
        if participant_id.duplicated(keep=False).any():
            patient_groups = participant_id.to_numpy()
            print(f"Grouped CV enabled: {participant_id.nunique():,} unique patient identifiers across {len(data):,} rows.")
        else:
            print("One row per patient identifier: ordinary stratified CV will be used.")
    else:
        print("participant_id is absent; the file is assumed to contain one independent row per patient.")

    events = int(y.sum())
    if events < OUTER_SPLITS * max(INNER_SPLITS, 5):
        raise ValueError(f"Only {events} {EVENTS_LABEL} remain; the requested nested validation would be too unstable.")

    display(outcome_audit.round(4))
    display(cohort_flow)
    display(pd.DataFrame(conversion_audit))
    if len(outcome_conflicts):
        display(f"**Outcome audit warning:** {len(outcome_conflicts):,} direct/component conflicts were found and exported. The direct `mace` field remains the endpoint.")
    print(f"Data: {DATA_PATH}")
    print(f"Analytic cohort: n={len(y):,}; {EVENTS_LABEL}={events:,}; prevalence={y.mean():.3%}")

    if np.isinf(X[NUMERIC_FEATURES].to_numpy(dtype=float)).any():
        raise ValueError("Numeric predictors contain infinity; correct the input dataset.")


    # Missingness and sample-size audit
    def style_ax(ax, title=None):
        ax.set_facecolor(PLOT_BLUE)
        ax.figure.set_facecolor(FIGURE_WHITE)
        ax.grid(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if title is not None:
            ax.set_title(title, loc="left", fontweight="bold")
        return ax

    def finish_figure(fig, filename):
        fig.patch.set_facecolor(FIGURE_WHITE)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / filename, bbox_inches="tight", facecolor=FIGURE_WHITE)
        plt.close("all")
        plt.close(fig)

    missingness_table = predictor_dictionary.copy()
    missingness_table["pandas_dtype"] = [str(X[x].dtype) for x in PREDICTORS]
    missingness_table["nonmissing_n"] = [int(X[x].notna().sum()) for x in PREDICTORS]
    missingness_table["missing_n"] = [int(X[x].isna().sum()) for x in PREDICTORS]
    missingness_table["missing_pct"] = [100 * X[x].isna().mean() for x in PREDICTORS]
    missingness_table["distinct_nonmissing"] = [int(X[x].dropna().nunique()) for x in PREDICTORS]
    missingness_table["example_values"] = [" | ".join(map(str, X[x].dropna().unique()[:5])) for x in PREDICTORS]
    missingness_table = missingness_table.sort_values("missing_pct", ascending=False).reset_index(drop=True)
    display(missingness_table.round(2))

    fig, ax = plt.subplots(figsize=(10, max(5, 0.5 * len(PREDICTORS) + 2)))
    plot_missing = missingness_table.sort_values("missing_pct")
    ax.barh(plot_missing["clinical_predictor"], plot_missing["missing_pct"], color="#73A9C2")
    ax.set(xlabel="Missing observations (%)", ylabel="")
    style_ax(ax, f"Missingness of the {len(PREDICTORS)} candidate predictors")
    finish_figure(fig, "00_predictor_missingness.png")

    fig, ax = plt.subplots(figsize=(10, max(5, 0.5 * len(PREDICTORS) + 2)))
    type_order = {"continuous": 0, "ordinal": 1, "binary/categorical": 2, "nominal": 3}
    type_colors = {"continuous": "#156082", "ordinal": "#70AD47", "binary/categorical": "#ED7D31", "nominal": "#8064A2"}
    plot_types = missingness_table.sort_values(["model_type", "distinct_nonmissing"], key=lambda s: s.map(type_order) if s.name == "model_type" else s)
    for kind, part in plot_types.groupby("model_type", sort=False):
        ax.scatter(part["distinct_nonmissing"], part["clinical_predictor"], s=60, color=type_colors[kind], label=kind)
    ax.set(xlabel="Distinct observed dataset values", ylabel="", xscale="log")
    style_ax(ax, "Predictor type and observed cardinality")
    ax.legend(frameon=False, loc="lower right")
    finish_figure(fig, "01_predictor_type_cardinality.png")
    def candidate_parameter_count(frame):
        rows = []
        for feature in PREDICTORS:
            if feature in NUMERIC_FEATURES:
                parameters = 1
                detail = "one prespecified linear/ordinal parameter benchmark"
            else:
                levels = int(frame[feature].dropna().nunique()) + int(frame[feature].isna().any())
                parameters = max(1, levels - 1)
                detail = f"{levels} modeled levels including missing if present"
            rows.append({"field": feature, "candidate_parameters": parameters, "counting_rule": detail})
        return pd.DataFrame(rows)

    def cstat_to_cox_snell(cstatistic, prevalence, simulation_n=250_000, seed=SEED):
        rng = np.random.default_rng(seed)
        n_event = max(2, int(round(simulation_n * prevalence)))
        n_nonevent = simulation_n - n_event
        separation = np.sqrt(2) * norm.ppf(cstatistic)
        lp = np.r_[rng.normal(0, 1, n_nonevent), rng.normal(separation, 1, n_event)]
        outcome = np.r_[np.zeros(n_nonevent, dtype=int), np.ones(n_event, dtype=int)]
        fit = LogisticRegression(C=1e8, solver="lbfgs", max_iter=2000).fit(lp.reshape(-1, 1), outcome)
        probability = np.clip(fit.predict_proba(lp.reshape(-1, 1))[:, 1], 1e-12, 1 - 1e-12)
        ll_model = np.sum(outcome * np.log(probability) + (1 - outcome) * np.log(1 - probability))
        p0 = outcome.mean()
        ll_null = np.sum(outcome * np.log(p0) + (1 - outcome) * np.log(1 - p0))
        return float(1 - np.exp((2 / simulation_n) * (ll_null - ll_model)))

    def riley_binary_requirements(parameters, prevalence, cox_snell_r2, shrinkage=0.90):
        if not 0 < cox_snell_r2 < shrinkage < 1:
            raise ValueError("Riley calculation requires 0 < Cox-Snell R2 < shrinkage < 1.")
        n1 = math.ceil(parameters / ((shrinkage - 1) * np.log(1 - cox_snell_r2 / shrinkage)))
        entropy = prevalence * np.log(prevalence) + (1 - prevalence) * np.log(1 - prevalence)
        max_r2 = 1 - np.exp(2 * entropy)
        if cox_snell_r2 >= max_r2:
            raise ValueError("Anticipated Cox-Snell R2 exceeds its prevalence-specific maximum.")
        shrinkage2 = cox_snell_r2 / (cox_snell_r2 + 0.05 * max_r2)
        n2 = math.ceil(parameters / ((shrinkage2 - 1) * np.log(1 - cox_snell_r2 / shrinkage2)))
        n3 = math.ceil((1.96 / 0.05) ** 2 * prevalence * (1 - prevalence))
        final_n = max(n1, n2, n3)
        return pd.DataFrame([
            {"criterion": "1. Shrinkage ≥0.90", "required_n": n1, "required_events": math.ceil(n1 * prevalence)},
            {"criterion": "2. Apparent-adjusted Nagelkerke R² difference ≤0.05", "required_n": n2, "required_events": math.ceil(n2 * prevalence)},
            {"criterion": "3. Overall-risk margin of error ±0.05", "required_n": n3, "required_events": math.ceil(n3 * prevalence)},
            {"criterion": "Final requirement (maximum)", "required_n": final_n, "required_events": math.ceil(final_n * prevalence)},
        ])

    parameter_count_table = candidate_parameter_count(X)
    candidate_predictor_constructs = len(PREDICTORS)
    encoding_level_parameters = int(parameter_count_table["candidate_parameters"].sum())
    anticipated_r2 = cstat_to_cox_snell(ANTICIPATED_AUC_FOR_SAMPLE_SIZE, y.mean())

    sample_size_table = riley_binary_requirements(candidate_predictor_constructs, y.mean(), anticipated_r2, TARGET_SHRINKAGE)
    sample_size_table.insert(0, "analysis", "Primary: fixed predictor constructs")
    encoding_sample_size_table = riley_binary_requirements(encoding_level_parameters, y.mean(), anticipated_r2, TARGET_SHRINKAGE)
    encoding_sample_size_table.insert(0, "analysis", "Sensitivity: encoding-level regression degrees of freedom")

    required_n = int(sample_size_table.iloc[-1]["required_n"])
    required_events = int(sample_size_table.iloc[-1]["required_events"])
    encoding_required_n = int(encoding_sample_size_table.iloc[-1]["required_n"])
    encoding_required_events = int(encoding_sample_size_table.iloc[-1]["required_events"])

    supported_parameters = 0
    for q in range(1, 501):
        if int(riley_binary_requirements(q, y.mean(), anticipated_r2, TARGET_SHRINKAGE).iloc[-1]["required_n"]) <= len(y):
            supported_parameters = q
        else:
            break

    sample_size_summary = pd.DataFrame([
        {"quantity": "Observed participants", "value": len(y)},
        {"quantity": f"Observed {EVENTS_LABEL}", "value": int(y.sum())},
        {"quantity": "Fixed predictor constructs (primary benchmark)", "value": candidate_predictor_constructs},
        {"quantity": "Encoding-level regression degrees of freedom (sensitivity)", "value": encoding_level_parameters},
        {"quantity": "Events per predictor construct, full cohort", "value": y.sum() / candidate_predictor_constructs},
        {"quantity": "Approximate events per predictor construct, 80% outer training", "value": 0.8 * y.sum() / candidate_predictor_constructs},
        {"quantity": "Anticipated AUC", "value": ANTICIPATED_AUC_FOR_SAMPLE_SIZE},
        {"quantity": "Approximate anticipated Cox-Snell R²", "value": anticipated_r2},
        {"quantity": "Primary Riley minimum n", "value": required_n},
        {"quantity": "Primary Riley minimum events", "value": required_events},
        {"quantity": "Encoding-sensitivity Riley minimum n", "value": encoding_required_n},
        {"quantity": "Encoding-sensitivity Riley minimum events", "value": encoding_required_events},
        {"quantity": "Maximum regression parameters supported at observed n", "value": supported_parameters},
    ])

    adequate = len(y) >= required_n and y.sum() >= required_events
    encoding_adequate = len(y) >= encoding_required_n and y.sum() >= encoding_required_events
    display(parameter_count_table)
    display(sample_size_table)
    display(encoding_sample_size_table)
    display(sample_size_summary.round(3))
    display(
        f"**Sample-size conclusion:** the cohort {'meets' if adequate else 'does not meet'} the primary Riley regression benchmark "
        f"based on {candidate_predictor_constructs} fixed predictor constructs under an anticipated AUC of "
        f"{ANTICIPATED_AUC_FOR_SAMPLE_SIZE:.2f}. The conservative encoding-level sensitivity benchmark "
        f"{'is' if encoding_adequate else 'is not'} also met. These regression calculations do not directly quantify "
        "the effective complexity of flexible machine-learning learners."
    )


    # Fold-contained preprocessing and five learner definitions
    def one_hot_encoder():
        try:
            return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        except TypeError:
            return OneHotEncoder(handle_unknown="ignore", sparse=True)

    def make_preprocessor(features, scale_numeric=False):
        numeric = [x for x in features if x in NUMERIC_FEATURES]
        categorical = [x for x in features if x in CATEGORICAL_FEATURES]
        numeric_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
        if scale_numeric:
            numeric_steps.append(("scale", StandardScaler(with_mean=False)))
        transformers = []
        if numeric:
            transformers.append(("numeric", Pipeline(numeric_steps), numeric))
        if categorical:
            transformers.append(("categorical", Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                ("onehot", one_hot_encoder()),
            ]), categorical))
        return ColumnTransformer(transformers, remainder="drop", sparse_threshold=1.0)


    def suggest_mace_parameters(model_name, trial, y_train):
        imbalance = max(1.0, (len(y_train) - np.sum(y_train)) / max(np.sum(y_train), 1))
        if model_name == "CatBoost":
            return {
                "iterations": trial.suggest_int("iterations", 300, 1000, step=100),
                "depth": trial.suggest_int("depth", 3, 7),
                "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.12, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.01, 50.0, log=True),
                "random_strength": trial.suggest_float("random_strength", 0.001, 10.0, log=True),
                "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 6.0),
                "border_count": trial.suggest_int("border_count", 32, 128, step=16),
                "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, max(1.0001, imbalance), log=True),
            }
        if model_name == "AdaBoost":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 100, 700, step=50),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 1.0, log=True),
                "max_depth": trial.suggest_int("max_depth", 1, 3),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 40),
                # AdaBoost already reweights errors sequentially. A balanced base-tree
                # weight can violate its required weak-learner error <0.5 in rare outcomes.
                "class_weight": None,
            }
        if model_name == "Ridge logistic":
            return {
                "C": trial.suggest_float("C", 1e-4, 100.0, log=True),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
            }
        if model_name == "ExtraTrees":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 400, 1000, step=100),
                "max_depth": trial.suggest_categorical("max_depth", [None, 4, 6, 8, 10, 14, 20]),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 50),
                "max_features": trial.suggest_float("max_features", 0.25, 1.0),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced", "balanced_subsample"]),
                "bootstrap": trial.suggest_categorical("bootstrap", [False, True]),
            }
        if model_name == "Bagging trees":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 200, 700, step=50),
                "max_depth": trial.suggest_categorical("max_depth", [None, 3, 5, 7, 10, 14]),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 40),
                "max_samples": trial.suggest_float("max_samples", 0.55, 1.0),
                "max_features": trial.suggest_float("max_features", 0.55, 1.0),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
            }
        raise KeyError(model_name)

    def suggest_perforation_parameters(model_name, trial, y_train):
        imbalance = max(1.0, (len(y_train) - np.sum(y_train)) / max(np.sum(y_train), 1))
        if model_name == "CatBoost":
            return {
                "iterations": trial.suggest_int("iterations", 300, 1100, step=100),
                "depth": trial.suggest_int("depth", 3, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
                "random_strength": trial.suggest_float("random_strength", 0.0, 2.0),
                "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 5.0),
                "auto_class_weights": trial.suggest_categorical("auto_class_weights", [None, "SqrtBalanced", "Balanced"]),
            }
        if model_name == "AdaBoost":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 100, 700, step=50),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 1.0, log=True),
                "max_depth": trial.suggest_int("max_depth", 1, 3),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 40),
                "class_weight": trial.suggest_categorical("class_weight", [None]),
            }
        if model_name == "Ridge logistic":
            return {
                "C": trial.suggest_float("C", 1e-4, 100.0, log=True),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
            }
        if model_name == "ExtraTrees":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 400, 1000, step=100),
                "max_depth": trial.suggest_categorical("max_depth", [None, 4, 6, 8, 10, 14, 20]),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 50),
                "max_features": trial.suggest_float("max_features", 0.25, 1.0),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced", "balanced_subsample"]),
                "bootstrap": trial.suggest_categorical("bootstrap", [False, True]),
            }
        if model_name == "Bagging trees":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 200, 700, step=50),
                "max_depth": trial.suggest_categorical("max_depth", [None, 3, 5, 7, 10, 14]),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 40),
                "max_samples": trial.suggest_float("max_samples", 0.55, 1.0),
                "max_features": trial.suggest_float("max_features", 0.55, 1.0),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
            }
        raise KeyError(model_name)

    def suggest_parameters(model_name, trial, y_train):
        if args.smoke_test:
            return smoke_parameters(model_name, trial)
        suggest = suggest_mace_parameters if OUTCOME_NAME == "mace" else suggest_perforation_parameters
        return suggest(model_name, trial, y_train)

    def make_model(model_name, features, params, seed):
        features = list(features)
        if model_name == "CatBoost":
            return NativeCatBoost(features, [x for x in features if x in CATEGORICAL_FEATURES], params, seed, MODEL_THREADS)

        scale = model_name == "Ridge logistic"
        preprocessor = make_preprocessor(features, scale_numeric=scale)
        if model_name == "AdaBoost":
            tree = __import__("sklearn.tree", fromlist=["DecisionTreeClassifier"]).DecisionTreeClassifier(
                max_depth=params["max_depth"], min_samples_leaf=params["min_samples_leaf"],
                class_weight=params.get("class_weight"), random_state=seed)
            kwargs = {"n_estimators": params["n_estimators"], "learning_rate": params["learning_rate"], "random_state": seed}
            try:
                estimator = AdaBoostClassifier(estimator=tree, **kwargs)
            except TypeError:
                estimator = AdaBoostClassifier(base_estimator=tree, **kwargs)
        elif model_name == "Ridge logistic":
            estimator = LogisticRegression(penalty="l2", solver="liblinear", max_iter=4000,
                                           C=params["C"], class_weight=params.get("class_weight"), random_state=seed)
        elif model_name == "ExtraTrees":
            estimator = ExtraTreesClassifier(random_state=seed, n_jobs=MODEL_THREADS, **params)
        elif model_name == "Bagging trees":
            tree = __import__("sklearn.tree", fromlist=["DecisionTreeClassifier"]).DecisionTreeClassifier(
                max_depth=params["max_depth"], min_samples_leaf=params["min_samples_leaf"],
                class_weight=params.get("class_weight"), random_state=seed)
            kwargs = {"n_estimators": params["n_estimators"], "max_samples": params["max_samples"],
                      "max_features": params["max_features"], "bootstrap": True,
                      "random_state": seed, "n_jobs": MODEL_THREADS}
            try:
                estimator = BaggingClassifier(estimator=tree, **kwargs)
            except TypeError:
                estimator = BaggingClassifier(base_estimator=tree, **kwargs)
        else:
            raise KeyError(model_name)
        return Pipeline([("preprocess", preprocessor), ("model", estimator)])


    # Cross-validation, tuning, calibration, metrics and clustered inference

    def clipped_probability(probability):
        return np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)

    def fit_platt_coefficients(y_true, raw_probability):
        z = logit(clipped_probability(raw_probability)).reshape(-1, 1)
        fit = LogisticRegression(C=1e6, solver="lbfgs", max_iter=3000).fit(z, np.asarray(y_true))
        return float(fit.intercept_[0]), float(fit.coef_[0, 0])

    def apply_platt(raw_probability, coefficients):
        intercept, slope = coefficients
        return expit(intercept + slope * logit(clipped_probability(raw_probability)))

    def safe_auc(y_true, score):
        return roc_auc_score(y_true, score) if len(np.unique(y_true)) == 2 else np.nan

    def safe_ap(y_true, score):
        return average_precision_score(y_true, score) if np.sum(y_true) > 0 else np.nan

    def cv_oof_predictions(model_name, frame, outcome, features, params, splits, seed):
        prediction = np.full(len(outcome), np.nan)
        fold_rows = []
        for fold, (train_index, valid_index) in enumerate(splits, 1):
            model = make_model(model_name, features, params, seed + fold)
            model.fit(frame.iloc[train_index][features], outcome.iloc[train_index])
            probability = model.predict_proba(frame.iloc[valid_index][features])[:, 1]
            prediction[valid_index] = probability
            fold_rows.append({"inner_fold": fold, "auc": safe_auc(outcome.iloc[valid_index], probability),
                              "average_precision": safe_ap(outcome.iloc[valid_index], probability)})
        if np.isnan(prediction).any():
            raise RuntimeError("Inner OOF predictions are incomplete.")
        return prediction, pd.DataFrame(fold_rows)

    def tune_model(model_name, frame, outcome, features, splits, n_trials, seed,
                   ordered_features=None, subset_sizes=None, candidate_feature_sets=None):
        features = list(features)
        sampler = optuna.samplers.TPESampler(seed=seed, multivariate=True)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        if candidate_feature_sets is not None:
            # Guarantee that every prespecified feature-set candidate is evaluated
            # at least once before TPE allocates the remaining trials.
            for feature_set_name in candidate_feature_sets:
                study.enqueue_trial({"feature_set": feature_set_name})

        def objective(trial):
            feature_set_name = "all_candidates"
            if candidate_feature_sets is not None:
                feature_set_name = trial.suggest_categorical("feature_set", list(candidate_feature_sets))
                trial_features = list(candidate_feature_sets[feature_set_name])
            elif ordered_features is not None:
                valid_sizes = [x for x in subset_sizes if x <= len(ordered_features)]
                if len(ordered_features) not in valid_sizes:
                    valid_sizes.append(len(ordered_features))
                subset_size = trial.suggest_categorical("subset_size", sorted(set(valid_sizes)))
                trial_features = list(ordered_features[:subset_size])
                feature_set_name = f"permutation_top_{subset_size}"
            else:
                trial_features = features

            params = suggest_parameters(model_name, trial, outcome)
            fold_auc = []
            for fold, (train_index, valid_index) in enumerate(splits, 1):
                try:
                    model = make_model(model_name, trial_features, params, seed + 1000 * trial.number + fold)
                    model.fit(frame.iloc[train_index][trial_features], outcome.iloc[train_index])
                    probability = model.predict_proba(frame.iloc[valid_index][trial_features])[:, 1]
                    fold_auc.append(safe_auc(outcome.iloc[valid_index], probability))
                except Exception as error:
                    trial.set_user_attr("error", f"{type(error).__name__}: {error}")
                    return -1.0
            trial.set_user_attr("fold_auc", [float(x) for x in fold_auc])
            trial.set_user_attr("features", list(trial_features))
            trial.set_user_attr("feature_count", len(trial_features))
            trial.set_user_attr("feature_set_name", feature_set_name)
            return float(np.nanmean(fold_auc))

        study.optimize(objective, n_trials=n_trials, n_jobs=1, show_progress_bar=False, gc_after_trial=True)
        successful = [trial for trial in study.trials if trial.value is not None and not trial.user_attrs.get("error")]
        if not successful:
            errors = [trial.user_attrs.get("error", "unknown error") for trial in study.trials]
            raise RuntimeError(f"All {n_trials} tuning trials failed for {model_name}. Last error: {errors[-1]}")
        return study

    def trial_model_parameters(trial):
        return {key: value for key, value in trial.params.items() if key not in ["subset_size", "feature_set"]}

    def choose_one_se_trial(study):
        completed = [
            trial for trial in study.trials
            if trial.value is not None and np.isfinite(trial.value) and not trial.user_attrs.get("error")
        ]
        if not completed:
            raise RuntimeError("No tuning trial completed successfully.")
        best = max(completed, key=lambda trial: trial.value)
        best_fold_auc = np.asarray(best.user_attrs.get("fold_auc", [best.value]), dtype=float)
        standard_error = np.nanstd(best_fold_auc, ddof=1) / np.sqrt(len(best_fold_auc)) if len(best_fold_auc) > 1 else 0.0
        eligible = [trial for trial in completed if trial.value >= best.value - standard_error]
        chosen = sorted(
            eligible,
            key=lambda trial: (trial.user_attrs.get("feature_count", len(trial.user_attrs.get("features", PREDICTORS))), -trial.value, trial.number),
        )[0]
        return chosen, best, standard_error

    def study_table(study):
        rows = []
        for trial in study.trials:
            row = {"trial": trial.number, "mean_inner_auc": trial.value, "state": str(trial.state)}
            row.update(trial.params)
            row["fold_auc"] = json.dumps(trial.user_attrs.get("fold_auc", []))
            row["feature_count"] = trial.user_attrs.get("feature_count", np.nan)
            row["feature_set_name"] = trial.user_attrs.get("feature_set_name", "")
            row["error"] = trial.user_attrs.get("error", "")
            rows.append(row)
        return pd.DataFrame(rows)

    def calibration_statistics(y_true, probability):
        y_array = np.asarray(y_true, dtype=int)
        p = clipped_probability(probability)
        z = logit(p)
        try:
            citl = brentq(lambda intercept: np.mean(expit(z + intercept)) - np.mean(y_array), -30, 30)
        except ValueError:
            citl = np.nan
        fit = LogisticRegression(C=1e6, solver="lbfgs", max_iter=3000).fit(z.reshape(-1, 1), y_array)
        return float(citl), float(fit.coef_[0, 0])

    def calibration_points(y_true, probability, bins=10):
        frame = pd.DataFrame({"y": np.asarray(y_true), "p": clipped_probability(probability)})
        try:
            frame["bin"] = pd.qcut(frame["p"], q=bins, duplicates="drop")
        except ValueError:
            frame["bin"] = pd.cut(frame["p"], bins=bins, duplicates="drop")
        return frame.groupby("bin", observed=True).agg(
            predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size"), events=("y", "sum")
        ).reset_index(drop=True)

    def probability_metric_dict(y_true, probability):
        y_array = np.asarray(y_true, dtype=int)
        p = clipped_probability(probability)
        precision, recall, _ = precision_recall_curve(y_array, p)
        intercept, slope = calibration_statistics(y_array, p)
        brier = brier_score_loss(y_array, p)
        null_brier = np.mean((y_array - np.mean(y_array)) ** 2)
        return {
            "ROC AUC": roc_auc_score(y_array, p),
            "Average precision": average_precision_score(y_array, p),
            "PR AUC (trapezoidal)": auc(recall, precision),
            "Brier score": brier,
            "Scaled Brier score": 1 - brier / null_brier if null_brier > 0 else np.nan,
            "Log loss": log_loss(y_array, p, labels=[0, 1]),
            "Calibration intercept": intercept,
            "Calibration slope": slope,
            "Observed:expected ratio": np.sum(y_array) / np.sum(p),
        }

    def classification_metric_dict(y_true, probability, threshold):
        y_array = np.asarray(y_true, dtype=int)
        predicted = (np.asarray(probability) >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_array, predicted, labels=[0, 1]).ravel()
        sensitivity = tp / (tp + fn) if tp + fn else np.nan
        specificity = tn / (tn + fp) if tn + fp else np.nan
        ppv = tp / (tp + fp) if tp + fp else np.nan
        npv = tn / (tn + fn) if tn + fn else np.nan
        return {
            "Accuracy": accuracy_score(y_array, predicted),
            "Balanced accuracy": balanced_accuracy_score(y_array, predicted),
            "Sensitivity": sensitivity, "Specificity": specificity, "PPV": ppv, "NPV": npv,
            "F1 score": f1_score(y_array, predicted, zero_division=0),
            "Matthews correlation coefficient": matthews_corrcoef(y_array, predicted),
            "Positive likelihood ratio": sensitivity / (1 - specificity) if np.isfinite(sensitivity) and specificity < 1 else np.inf,
            "Negative likelihood ratio": (1 - sensitivity) / specificity if np.isfinite(sensitivity) and specificity > 0 else np.inf,
            "Predicted-positive proportion": np.mean(predicted),
            "True positives": tp, "False positives": fp, "True negatives": tn, "False negatives": fn,
        }

    def net_benefit(y_true, probability, threshold):
        y_array = np.asarray(y_true, dtype=int)
        predicted = np.asarray(probability) >= threshold
        return np.sum(predicted & (y_array == 1)) / len(y_array) - np.sum(predicted & (y_array == 0)) / len(y_array) * threshold / (1 - threshold)


    def bootstrap_probability_metrics(y_true, probability, replicates=BOOTSTRAPS, seed=SEED, patient_ids=None):
        estimates = probability_metric_dict(y_true, probability)
        sampled = {name: [] for name in estimates}
        y_array, p = np.asarray(y_true), np.asarray(probability)
        for index in bootstrap_indices(y_array, replicates, seed, patient_ids):
            values = probability_metric_dict(y_array[index], p[index])
            for name, value in values.items():
                if np.isfinite(value):
                    sampled[name].append(value)
        return pd.DataFrame([{
            "metric": name, "estimate": value,
            "ci_low": np.percentile(sampled[name], 2.5), "ci_high": np.percentile(sampled[name], 97.5),
            "bootstrap_replicates": len(sampled[name]),
        } for name, value in estimates.items()])

    def bootstrap_threshold_metrics(y_true, probability, thresholds=PROBABILITY_CUTOFFS, replicates=BOOTSTRAPS, seed=SEED + 1, patient_ids=None):
        y_array, p = np.asarray(y_true), np.asarray(probability)
        estimates = {float(t): classification_metric_dict(y_array, p, float(t)) for t in thresholds}
        sampled = {(float(t), metric): [] for t in thresholds for metric in estimates[float(t)] if metric not in ["True positives", "False positives", "True negatives", "False negatives"]}
        for index in bootstrap_indices(y_array, replicates, seed, patient_ids):
            for threshold in thresholds:
                values = classification_metric_dict(y_array[index], p[index], float(threshold))
                for metric in sampled:
                    if metric[0] == float(threshold):
                        value = values[metric[1]]
                        if np.isfinite(value):
                            sampled[metric].append(value)
        rows = []
        for threshold in thresholds:
            values = estimates[float(threshold)]
            for metric, estimate in values.items():
                samples = sampled.get((float(threshold), metric), [])
                rows.append({"threshold": float(threshold), "metric": metric, "estimate": estimate,
                             "ci_low": np.percentile(samples, 2.5) if samples else np.nan,
                             "ci_high": np.percentile(samples, 97.5) if samples else np.nan})
        return pd.DataFrame(rows)

    def format_ci(estimate, low, high, digits=3):
        return f"{estimate:.{digits}f} ({low:.{digits}f}–{high:.{digits}f})" if np.isfinite(low) and np.isfinite(high) else f"{estimate:.{digits}f}"


    # PHASE 1: unchanged five-learner screening
    outer_splits_by_repeat = []
    fold_assignment = np.zeros((OUTER_REPEATS, len(y)), dtype=int)
    for repeat in range(OUTER_REPEATS):
        splits = make_splits(y, patient_groups, OUTER_SPLITS, SEED + 100 * repeat)
        outer_splits_by_repeat.append(splits)
        for fold, (_, test_index) in enumerate(splits, 1):
            fold_assignment[repeat, test_index] = fold

    phase1_raw = {name: np.full((OUTER_REPEATS, len(y)), np.nan) for name in MODEL_NAMES}
    phase1_calibrated = {name: np.full((OUTER_REPEATS, len(y)), np.nan) for name in MODEL_NAMES}
    phase1_fold_rows, phase1_trial_tables = [], []
    phase1_start = time.time()

    for repeat, outer_splits in enumerate(outer_splits_by_repeat, 1):
        for fold, (outer_train, outer_test) in enumerate(outer_splits, 1):
            X_train, y_train = X.iloc[outer_train], y.iloc[outer_train]
            inner_groups = patient_groups[outer_train] if patient_groups is not None else None
            inner_splits = make_splits(y_train.reset_index(drop=True), inner_groups, INNER_SPLITS, SEED + 10_000 * repeat + 100 * fold)
            X_train_local, y_train_local = X_train.reset_index(drop=True), y_train.reset_index(drop=True)

            for model_index, model_name in enumerate(MODEL_NAMES):
                safe_name = re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")
                cache = CHECKPOINT_DIR / f"{RUN_SIGNATURE}_phase1_r{repeat}_f{fold}_{safe_name}.joblib"
                if RESUME and cache.exists():
                    result = joblib.load(cache)
                    if not np.array_equal(np.asarray(result["test_index"]), outer_test):
                        raise RuntimeError(f"Checkpoint index mismatch: {cache}")
                else:
                    tune_seed = SEED + 100_000 * repeat + 1_000 * fold + 10 * model_index
                    study = tune_model(model_name, X_train_local, y_train_local, PREDICTORS, inner_splits, PHASE1_TRIALS, tune_seed)
                    best_trial = study.best_trial
                    best_params = trial_model_parameters(best_trial)
                    inner_raw, inner_metrics = cv_oof_predictions(model_name, X_train_local, y_train_local, PREDICTORS, best_params, inner_splits, tune_seed + 500)
                    calibrator = fit_platt_coefficients(y_train_local, inner_raw)
                    fitted = make_model(model_name, PREDICTORS, best_params, tune_seed + 900)
                    fitted.fit(X_train_local[PREDICTORS], y_train_local)
                    outer_raw = fitted.predict_proba(X.iloc[outer_test][PREDICTORS])[:, 1]
                    outer_calibrated = apply_platt(outer_raw, calibrator)
                    result = {
                        "test_index": outer_test, "raw_probability": outer_raw,
                        "calibrated_probability": outer_calibrated, "best_params": best_params,
                        "best_inner_auc": best_trial.value, "calibrator": calibrator,
                        "trial_table": study_table(study), "inner_metrics": inner_metrics,
                    }
                    atomic_joblib_dump(result, cache)

                phase1_raw[model_name][repeat - 1, outer_test] = result["raw_probability"]
                phase1_calibrated[model_name][repeat - 1, outer_test] = result["calibrated_probability"]
                phase1_fold_rows.append({
                    "repeat": repeat, "outer_fold": fold, "model": model_name,
                    "outer_n": len(outer_test), "outer_events": int(y.iloc[outer_test].sum()),
                    "inner_best_auc": result["best_inner_auc"],
                    "outer_auc": safe_auc(y.iloc[outer_test], result["calibrated_probability"]),
                    "outer_average_precision": safe_ap(y.iloc[outer_test], result["calibrated_probability"]),
                    "best_params": json.dumps(result["best_params"], sort_keys=True),
                })
                trials = result["trial_table"].copy()
                trials.insert(0, "model", model_name); trials.insert(0, "outer_fold", fold); trials.insert(0, "repeat", repeat)
                phase1_trial_tables.append(trials)
                print(f"Phase 1 | repeat {repeat}/{OUTER_REPEATS} | fold {fold}/{OUTER_SPLITS} | {model_name} complete")

    for model_name in MODEL_NAMES:
        if np.isnan(phase1_calibrated[model_name]).any():
            raise RuntimeError(f"Incomplete Phase 1 OOF predictions for {model_name}.")

    phase1_fold_metrics = pd.DataFrame(phase1_fold_rows)
    phase1_trial_history = pd.concat(phase1_trial_tables, ignore_index=True)
    phase1_average_probability = {name: phase1_calibrated[name].mean(axis=0) for name in MODEL_NAMES}
    phase1_metrics = []
    for model_name in MODEL_NAMES:
        probability = phase1_average_probability[model_name]
        intercept, slope = calibration_statistics(y, probability)
        phase1_metrics.append({
            "model": model_name, "roc_auc": roc_auc_score(y, probability),
            "average_precision": average_precision_score(y, probability),
            "brier_score": brier_score_loss(y, probability),
            "calibration_intercept": intercept, "calibration_slope": slope,
            "mean_outer_fold_auc": phase1_fold_metrics.loc[phase1_fold_metrics.model.eq(model_name), "outer_auc"].mean(),
            "sd_outer_fold_auc": phase1_fold_metrics.loc[phase1_fold_metrics.model.eq(model_name), "outer_auc"].std(ddof=1),
        })
    phase1_metrics = pd.DataFrame(phase1_metrics).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    SELECTED_LEARNER = phase1_metrics.iloc[0]["model"]

    display(phase1_metrics.round(4))
    display(f"**Learner selected for Phase 2: {SELECTED_LEARNER}** (highest Phase 1 aggregated repeated OOF AUC).")
    print(f"Phase 1 elapsed: {(time.time() - phase1_start) / 3600:.2f} hours")


    fig, ax = plt.subplots(figsize=(9, 7))
    for model_name in MODEL_NAMES:
        probability = phase1_average_probability[model_name]
        fpr, tpr, _ = roc_curve(y, probability)
        ax.plot(fpr, tpr, lw=2.1, color=MODEL_COLORS[model_name], label=f"{model_name} (AUC {roc_auc_score(y, probability):.3f})")
    ax.plot([0, 1], [0, 1], color="#555555", ls="--", lw=1.2, label="Chance")
    ax.set(xlabel="1 − specificity", ylabel="Sensitivity", xlim=(0, 1), ylim=(0, 1))
    style_ax(ax, "Phase 1: repeated OOF discrimination")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    finish_figure(fig, "02_phase1_discrimination.png")

    fig, ax = plt.subplots(figsize=(9, 7))
    for model_name in MODEL_NAMES:
        probability = phase1_average_probability[model_name]
        precision, recall, _ = precision_recall_curve(y, probability)
        ax.plot(recall, precision, lw=2.1, color=MODEL_COLORS[model_name], label=f"{model_name} (AP {average_precision_score(y, probability):.3f})")
    ax.axhline(y.mean(), color="#555555", ls="--", lw=1.2, label=f"Prevalence ({y.mean():.3%})")
    ax.set(xlabel="Recall (sensitivity)", ylabel="Precision (PPV)", xlim=(0, 1), ylim=(0, 1))
    style_ax(ax, "Phase 1: repeated OOF precision–recall")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    finish_figure(fig, "03_phase1_precision_recall.png")

    fig, ax = plt.subplots(figsize=(9, 7))
    calibration_max = min(0.35, max(0.05, max(np.quantile(x, 0.99) for x in phase1_average_probability.values()) * 1.15))
    for model_name in MODEL_NAMES:
        points = calibration_points(y, phase1_average_probability[model_name])
        ax.plot(points.predicted, points.observed, marker="o", ms=4, lw=2, color=MODEL_COLORS[model_name], label=model_name)
    ax.plot([0, calibration_max], [0, calibration_max], color="#555555", ls="--", lw=1.2, label="Ideal")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed event proportion", xlim=(0, calibration_max), ylim=(0, calibration_max))
    style_ax(ax, "Phase 1: repeated OOF calibration")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    finish_figure(fig, "04_phase1_calibration.png")

    dca_thresholds = np.linspace(0.005, DCA_MAX, 60)
    fig, ax = plt.subplots(figsize=(9, 7))
    for model_name in MODEL_NAMES:
        probability = phase1_average_probability[model_name]
        ax.plot(dca_thresholds, [net_benefit(y, probability, t) for t in dca_thresholds],
                lw=2, color=MODEL_COLORS[model_name], label=model_name)
    treat_all = y.mean() - (1 - y.mean()) * dca_thresholds / (1 - dca_thresholds)
    ax.plot(dca_thresholds, treat_all, color="#666666", ls="--", lw=1.5, label="Treat all")
    ax.axhline(0, color="#222222", lw=1.2, label="Treat none")
    ax.set(xlabel="Threshold probability", ylabel="Net benefit", xlim=(0, DCA_MAX))
    style_ax(ax, "Phase 1: repeated OOF decision curves")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    finish_figure(fig, "05_phase1_decision_curve.png")


    def cross_fitted_permutation_ranking(model_name, frame, outcome, features, params, splits, seed, repeats=INNER_PERMUTATION_REPEATS):
        rows = []
        scorer = lambda estimator, X_valid, y_valid: safe_auc(y_valid, estimator.predict_proba(X_valid)[:, 1])
        for fold, (train_index, valid_index) in enumerate(splits, 1):
            model = make_model(model_name, features, params, seed + fold)
            model.fit(frame.iloc[train_index][features], outcome.iloc[train_index])
            result = permutation_importance(
                model, frame.iloc[valid_index][features], outcome.iloc[valid_index],
                scoring=scorer, n_repeats=repeats, random_state=seed + 100 + fold, n_jobs=1,
            )
            for feature, mean_value, sd_value in zip(features, result.importances_mean, result.importances_std):
                rows.append({"inner_fold": fold, "feature": feature, "auc_drop": mean_value, "auc_drop_sd": sd_value})
        detail = pd.DataFrame(rows)
        ranking = detail.groupby("feature", as_index=False).agg(
            mean_auc_drop=("auc_drop", "mean"), sd_auc_drop=("auc_drop", "std"), evaluated_inner_folds=("inner_fold", "nunique")
        ).sort_values(["mean_auc_drop", "feature"], ascending=[False, True],
            key=lambda s: s.map(FEATURE_TIE_ORDER.index) if s.name == "feature" else s).reset_index(drop=True)
        ranking["rank"] = np.arange(1, len(ranking) + 1)
        return ranking, detail

    def outer_validation_importance(model, frame, outcome, features, baseline_probability, seed, repeats=OUTER_PERMUTATION_REPEATS):
        rng = np.random.default_rng(seed)
        baseline_auc = safe_auc(outcome, baseline_probability)
        rows = []
        for feature in features:
            for iteration in range(1, repeats + 1):
                permuted = frame[features].copy()
                permuted[feature] = rng.permutation(permuted[feature].to_numpy())
                probability = model.predict_proba(permuted)[:, 1]
                rows.append({"feature": feature, "permutation_repeat": iteration,
                             "baseline_auc": baseline_auc, "permuted_auc": safe_auc(outcome, probability),
                             "auc_drop": baseline_auc - safe_auc(outcome, probability)})
        return pd.DataFrame(rows)

    def build_candidate_feature_sets(ordered_features):
        ordered_features = list(ordered_features)
        return {
            f"permutation_top_{size}": ordered_features[:size]
            for size in SUBSET_SIZES
            if size <= len(ordered_features)
        }


    # PHASE 2: original nested ranking, subset selection and validation
    original_phase2 = {}
    if OUTCOME_NAME == "mace":
        phase2_raw = np.full((OUTER_REPEATS, len(y)), np.nan)
        phase2_calibrated = np.full((OUTER_REPEATS, len(y)), np.nan)
        phase2_fold_rows, phase2_selection_rows, phase2_ranking_rows = [], [], []
        phase2_outer_importance_rows, phase2_trial_tables = [], []
        phase2_start = time.time()

        for repeat, outer_splits in enumerate(outer_splits_by_repeat, 1):
            for fold, (outer_train, outer_test) in enumerate(outer_splits, 1):
                cache = CHECKPOINT_DIR / f"{RUN_SIGNATURE}_phase2_{re.sub(r'[^a-z0-9]+', '_', SELECTED_LEARNER.lower()).strip('_')}_r{repeat}_f{fold}.joblib"
                if RESUME and cache.exists():
                    result = joblib.load(cache)
                    if not np.array_equal(np.asarray(result["test_index"]), outer_test):
                        raise RuntimeError(f"Checkpoint index mismatch: {cache}")
                else:
                    X_train = X.iloc[outer_train].reset_index(drop=True)
                    y_train = y.iloc[outer_train].reset_index(drop=True)
                    inner_groups = patient_groups[outer_train] if patient_groups is not None else None
                    inner_splits = make_splits(y_train, inner_groups, INNER_SPLITS, SEED + 200_000 * repeat + 2_000 * fold)
                    base_seed = SEED + 300_000 * repeat + 3_000 * fold

                    preliminary_study = tune_model(
                        SELECTED_LEARNER, X_train, y_train, PREDICTORS, inner_splits,
                        PHASE2_RANKING_TRIALS, base_seed,
                    )
                    preliminary_params = trial_model_parameters(preliminary_study.best_trial)
                    ranking, ranking_detail = cross_fitted_permutation_ranking(
                        SELECTED_LEARNER, X_train, y_train, PREDICTORS, preliminary_params,
                        inner_splits, base_seed + 20_000,
                    )
                    ordered_features = ranking.sort_values("rank")["feature"].tolist()
                    candidate_feature_sets = build_candidate_feature_sets(ordered_features)

                    deep_study = tune_model(
                        SELECTED_LEARNER, X_train, y_train, PREDICTORS, inner_splits,
                        PHASE2_DEEP_TRIALS, base_seed + 40_000,
                        candidate_feature_sets=candidate_feature_sets,
                    )
                    chosen_trial, best_trial, one_se = choose_one_se_trial(deep_study)
                    selected_features = list(chosen_trial.user_attrs["features"])
                    selected_feature_set = chosen_trial.user_attrs.get("feature_set_name", "")
                    selected_params = trial_model_parameters(chosen_trial)

                    inner_raw, inner_metrics = cv_oof_predictions(
                        SELECTED_LEARNER, X_train, y_train, selected_features,
                        selected_params, inner_splits, base_seed + 60_000,
                    )
                    calibrator = fit_platt_coefficients(y_train, inner_raw)
                    fitted = make_model(SELECTED_LEARNER, selected_features, selected_params, base_seed + 80_000)
                    fitted.fit(X_train[selected_features], y_train)
                    outer_raw_probability = fitted.predict_proba(X.iloc[outer_test][selected_features])[:, 1]
                    outer_calibrated_probability = apply_platt(outer_raw_probability, calibrator)
                    outer_importance = outer_validation_importance(
                        fitted, X.iloc[outer_test], y.iloc[outer_test], selected_features,
                        outer_raw_probability, base_seed + 90_000,
                    )

                    result = {
                        "test_index": outer_test, "raw_probability": outer_raw_probability,
                        "calibrated_probability": outer_calibrated_probability,
                        "selected_features": selected_features, "selected_feature_set": selected_feature_set,
                        "selected_params": selected_params,
                        "calibrator": calibrator, "ranking": ranking, "ranking_detail": ranking_detail,
                        "outer_importance": outer_importance, "preliminary_trials": study_table(preliminary_study),
                        "deep_trials": study_table(deep_study), "chosen_trial": chosen_trial.number,
                        "chosen_inner_auc": chosen_trial.value, "best_inner_auc": best_trial.value,
                        "one_se": one_se, "inner_metrics": inner_metrics,
                    }
                    atomic_joblib_dump(result, cache)

                original_phase2[(repeat, fold)] = result
                phase2_raw[repeat - 1, outer_test] = result["raw_probability"]
                phase2_calibrated[repeat - 1, outer_test] = result["calibrated_probability"]
                outer_id = f"R{repeat}-F{fold}"
                phase2_fold_rows.append({
                    "repeat": repeat, "outer_fold": fold, "outer_id": outer_id,
                    "learner": SELECTED_LEARNER, "outer_n": len(outer_test),
                    "outer_events": int(y.iloc[outer_test].sum()), "selected_count": len(result["selected_features"]),
                    "selected_feature_set": result.get("selected_feature_set", ""),
                    "chosen_inner_auc": result["chosen_inner_auc"], "best_inner_auc": result["best_inner_auc"],
                    "one_se": result["one_se"], "outer_auc": safe_auc(y.iloc[outer_test], result["calibrated_probability"]),
                    "outer_average_precision": safe_ap(y.iloc[outer_test], result["calibrated_probability"]),
                    "calibration_intercept": result["calibrator"][0], "calibration_slope": result["calibrator"][1],
                    "selected_params": json.dumps(result["selected_params"], sort_keys=True),
                })
                ranking = result["ranking"].copy()
                ranking.insert(0, "outer_id", outer_id); ranking.insert(0, "outer_fold", fold); ranking.insert(0, "repeat", repeat)
                phase2_ranking_rows.append(ranking)
                selected_set = set(result["selected_features"])
                for feature in PREDICTORS:
                    rank_row = result["ranking"].loc[result["ranking"].feature.eq(feature)].iloc[0]
                    phase2_selection_rows.append({
                        "repeat": repeat, "outer_fold": fold, "outer_id": outer_id, "feature": feature,
                        "selected": int(feature in selected_set), "rank": int(rank_row["rank"]),
                        "inner_mean_auc_drop": rank_row["mean_auc_drop"],
                    })
                importance = result["outer_importance"].copy()
                importance.insert(0, "outer_id", outer_id); importance.insert(0, "outer_fold", fold); importance.insert(0, "repeat", repeat)
                phase2_outer_importance_rows.append(importance)
                for stage in ["preliminary", "deep"]:
                    trials = result[f"{stage}_trials"].copy()
                    trials.insert(0, "stage", stage); trials.insert(0, "outer_fold", fold); trials.insert(0, "repeat", repeat)
                    phase2_trial_tables.append(trials)
                print(f"Phase 2 | repeat {repeat}/{OUTER_REPEATS} | fold {fold}/{OUTER_SPLITS} | {len(result['selected_features'])} predictors")

        if np.isnan(phase2_calibrated).any():
            raise RuntimeError("Incomplete Phase 2 repeated OOF predictions.")

        phase2_fold_metrics = pd.DataFrame(phase2_fold_rows)
        phase2_selection_detail = pd.DataFrame(phase2_selection_rows)
        phase2_rankings = pd.concat(phase2_ranking_rows, ignore_index=True)
        phase2_outer_importance = pd.concat(phase2_outer_importance_rows, ignore_index=True)
        phase2_trial_history = pd.concat(phase2_trial_tables, ignore_index=True)
        final_oof_probability = phase2_calibrated.mean(axis=0)
        final_oof_raw_probability = phase2_raw.mean(axis=0)

        selection_frequency = phase2_selection_detail.groupby("feature", as_index=False).agg(
            selected_outer_iterations=("selected", "sum"), selection_frequency=("selected", "mean"),
            mean_rank=("rank", "mean"), mean_inner_auc_drop=("inner_mean_auc_drop", "mean"),
        ).sort_values(["selection_frequency", "mean_inner_auc_drop"], ascending=[False, False])
        selection_frequency["clinical_predictor"] = selection_frequency.feature.map(FEATURE_LABELS)

        display(phase2_fold_metrics.round(4))
        display(selection_frequency.round(4))
        print(f"Phase 2 elapsed: {(time.time() - phase2_start) / 3600:.2f} hours")
    else:
        phase2_raw = np.full((OUTER_REPEATS, len(y)), np.nan)
        phase2_calibrated = np.full((OUTER_REPEATS, len(y)), np.nan)
        phase2_fold_rows, phase2_selection_rows, phase2_ranking_rows = [], [], []
        phase2_outer_importance_rows, phase2_trial_tables = [], []
        phase2_start = time.time()

        for repeat, outer_splits in enumerate(outer_splits_by_repeat, 1):
            for fold, (outer_train, outer_test) in enumerate(outer_splits, 1):
                cache = CHECKPOINT_DIR / f"{RUN_SIGNATURE}_phase2_{re.sub(r'[^a-z0-9]+', '_', SELECTED_LEARNER.lower()).strip('_')}_r{repeat}_f{fold}.joblib"
                if RESUME and cache.exists():
                    result = joblib.load(cache)
                    if not np.array_equal(np.asarray(result["test_index"]), outer_test):
                        raise RuntimeError(f"Checkpoint index mismatch: {cache}")
                else:
                    X_train = X.iloc[outer_train].reset_index(drop=True)
                    y_train = y.iloc[outer_train].reset_index(drop=True)
                    inner_groups = patient_groups[outer_train] if patient_groups is not None else None
                    inner_splits = make_splits(y_train, inner_groups, INNER_SPLITS, SEED + 200_000 * repeat + 2_000 * fold)
                    base_seed = SEED + 300_000 * repeat + 3_000 * fold

                    preliminary_study = tune_model(
                        SELECTED_LEARNER, X_train, y_train, PREDICTORS, inner_splits,
                        PHASE2_RANKING_TRIALS, base_seed,
                    )
                    preliminary_params = trial_model_parameters(preliminary_study.best_trial)
                    ranking, ranking_detail = cross_fitted_permutation_ranking(
                        SELECTED_LEARNER, X_train, y_train, PREDICTORS, preliminary_params,
                        inner_splits, base_seed + 20_000,
                    )
                    ordered_features = ranking.sort_values("rank")["feature"].tolist()

                    deep_study = tune_model(
                        SELECTED_LEARNER, X_train, y_train, PREDICTORS, inner_splits,
                        PHASE2_DEEP_TRIALS, base_seed + 40_000,
                        ordered_features=ordered_features, subset_sizes=SUBSET_SIZES,
                    )
                    chosen_trial, best_trial, one_se = choose_one_se_trial(deep_study)
                    selected_count = int(chosen_trial.params.get("subset_size", len(PREDICTORS)))
                    selected_features = ordered_features[:selected_count]
                    selected_params = trial_model_parameters(chosen_trial)

                    inner_raw, inner_metrics = cv_oof_predictions(
                        SELECTED_LEARNER, X_train, y_train, selected_features,
                        selected_params, inner_splits, base_seed + 60_000,
                    )
                    calibrator = fit_platt_coefficients(y_train, inner_raw)
                    fitted = make_model(SELECTED_LEARNER, selected_features, selected_params, base_seed + 80_000)
                    fitted.fit(X_train[selected_features], y_train)
                    outer_raw_probability = fitted.predict_proba(X.iloc[outer_test][selected_features])[:, 1]
                    outer_calibrated_probability = apply_platt(outer_raw_probability, calibrator)
                    outer_importance = outer_validation_importance(
                        fitted, X.iloc[outer_test], y.iloc[outer_test], selected_features,
                        outer_raw_probability, base_seed + 90_000,
                    )

                    result = {
                        "test_index": outer_test, "raw_probability": outer_raw_probability,
                        "calibrated_probability": outer_calibrated_probability,
                        "selected_features": selected_features, "selected_params": selected_params,
                        "calibrator": calibrator, "ranking": ranking, "ranking_detail": ranking_detail,
                        "outer_importance": outer_importance, "preliminary_trials": study_table(preliminary_study),
                        "deep_trials": study_table(deep_study), "chosen_trial": chosen_trial.number,
                        "chosen_inner_auc": chosen_trial.value, "best_inner_auc": best_trial.value,
                        "one_se": one_se, "inner_metrics": inner_metrics,
                    }
                    atomic_joblib_dump(result, cache)

                original_phase2[(repeat, fold)] = result
                phase2_raw[repeat - 1, outer_test] = result["raw_probability"]
                phase2_calibrated[repeat - 1, outer_test] = result["calibrated_probability"]
                outer_id = f"R{repeat}-F{fold}"
                phase2_fold_rows.append({
                    "repeat": repeat, "outer_fold": fold, "outer_id": outer_id,
                    "learner": SELECTED_LEARNER, "outer_n": len(outer_test),
                    "outer_events": int(y.iloc[outer_test].sum()), "selected_count": len(result["selected_features"]),
                    "chosen_inner_auc": result["chosen_inner_auc"], "best_inner_auc": result["best_inner_auc"],
                    "one_se": result["one_se"], "outer_auc": safe_auc(y.iloc[outer_test], result["calibrated_probability"]),
                    "outer_average_precision": safe_ap(y.iloc[outer_test], result["calibrated_probability"]),
                    "calibration_intercept": result["calibrator"][0], "calibration_slope": result["calibrator"][1],
                    "selected_params": json.dumps(result["selected_params"], sort_keys=True),
                })
                ranking = result["ranking"].copy()
                ranking.insert(0, "outer_id", outer_id); ranking.insert(0, "outer_fold", fold); ranking.insert(0, "repeat", repeat)
                phase2_ranking_rows.append(ranking)
                selected_set = set(result["selected_features"])
                for feature in PREDICTORS:
                    rank_row = result["ranking"].loc[result["ranking"].feature.eq(feature)].iloc[0]
                    phase2_selection_rows.append({
                        "repeat": repeat, "outer_fold": fold, "outer_id": outer_id, "feature": feature,
                        "selected": int(feature in selected_set), "rank": int(rank_row["rank"]),
                        "inner_mean_auc_drop": rank_row["mean_auc_drop"],
                    })
                importance = result["outer_importance"].copy()
                importance.insert(0, "outer_id", outer_id); importance.insert(0, "outer_fold", fold); importance.insert(0, "repeat", repeat)
                phase2_outer_importance_rows.append(importance)
                for stage in ["preliminary", "deep"]:
                    trials = result[f"{stage}_trials"].copy()
                    trials.insert(0, "stage", stage); trials.insert(0, "outer_fold", fold); trials.insert(0, "repeat", repeat)
                    phase2_trial_tables.append(trials)
                print(f"Phase 2 | repeat {repeat}/{OUTER_REPEATS} | fold {fold}/{OUTER_SPLITS} | {len(result['selected_features'])} predictors")

        if np.isnan(phase2_calibrated).any():
            raise RuntimeError("Incomplete Phase 2 repeated OOF predictions.")

        phase2_fold_metrics = pd.DataFrame(phase2_fold_rows)
        phase2_selection_detail = pd.DataFrame(phase2_selection_rows)
        phase2_rankings = pd.concat(phase2_ranking_rows, ignore_index=True)
        phase2_outer_importance = pd.concat(phase2_outer_importance_rows, ignore_index=True)
        phase2_trial_history = pd.concat(phase2_trial_tables, ignore_index=True)
        final_oof_probability = phase2_calibrated.mean(axis=0)
        final_oof_raw_probability = phase2_raw.mean(axis=0)

        selection_frequency = phase2_selection_detail.groupby("feature", as_index=False).agg(
            selected_outer_iterations=("selected", "sum"), selection_frequency=("selected", "mean"),
            mean_rank=("rank", "mean"), mean_inner_auc_drop=("inner_mean_auc_drop", "mean"),
        ).sort_values(["selection_frequency", "mean_inner_auc_drop"], ascending=[False, False])
        selection_frequency["clinical_predictor"] = selection_frequency.feature.map(FEATURE_LABELS)

        display(phase2_fold_metrics.round(4))
        display(selection_frequency.round(4))
        print(f"Phase 2 elapsed: {(time.time() - phase2_start) / 3600:.2f} hours")


    fig, ax = plt.subplots(figsize=(10, 11))
    plot_selection = selection_frequency.sort_values("selection_frequency")
    colors = np.where(plot_selection.selection_frequency >= 0.70, FINAL_COLOR, "#9DB7C6")
    ax.barh(plot_selection.clinical_predictor, plot_selection.selection_frequency, color=colors)
    ax.axvline(0.70, color="#333333", ls="--", lw=1.2, label="70% descriptive stability threshold")
    ax.set(xlabel="Selection frequency across 25 outer iterations", ylabel="", xlim=(0, 1))
    style_ax(ax, f"Predictor stability for {SELECTED_LEARNER}")
    ax.legend(frameon=False, loc="lower right")
    finish_figure(fig, "06_phase2_predictor_selection_frequency.png")



    # Preserve the original Phase 2 procedure and its own OOF estimates.
    original_phase2_probability = final_oof_probability.copy()
    original_phase2_raw_probability = final_oof_raw_probability.copy()
    original_phase2_calibrated = phase2_calibrated.copy()
    original_phase2_fold_metrics = phase2_fold_metrics.copy()
    original_phase2_trial_history = phase2_trial_history.copy()
    original_phase2_outer_importance = phase2_outer_importance.copy()
    original_phase2_performance = pd.DataFrame([probability_metric_dict(y, original_phase2_probability)])
    for filename, table in {"phase1_metrics": phase1_metrics, "phase1_fold_metrics": phase1_fold_metrics,
        "phase1_trial_history": phase1_trial_history, "phase2_fold_metrics": phase2_fold_metrics,
        "phase2_trial_history": phase2_trial_history, "phase2_rankings": phase2_rankings,
        "phase2_selection_detail": phase2_selection_detail, "phase2_outer_importance": phase2_outer_importance,
        "phase2_procedure_performance": original_phase2_performance}.items():
        table.to_csv(OUTPUT_DIR / f"{filename}.csv", index=False)



    original_phase2_ci = load_cache("phase2_procedure_intervals")
    if original_phase2_ci is None:
        original_phase2_ci = bootstrap_probability_metrics(y, original_phase2_probability,
            BOOTSTRAPS, SEED + 1_700_000, patient_ids=patient_groups)
        save_cache("phase2_procedure_intervals", original_phase2_ci)
    original_phase2_ci["estimate_95_ci"] = [format_ci(r.estimate, r.ci_low, r.ci_high)
                                              for r in original_phase2_ci.itertuples()]
    original_phase2_ci.to_csv(OUTPUT_DIR / "phase2_procedure_performance_ci.csv", index=False)

    # PHASE 3A: parameter provenance for the revised fit.
    # This recreates the original full-cohort search because public users do not have
    # previous private checkpoints. Its chosen feature set is an audit result only.
    source_parameters = load_cache("source_full_cohort_parameters")
    if source_parameters is None:
        full_groups = patient_groups
        if OUTCOME_NAME == "mace":
            full_inner_splits = make_splits(y.reset_index(drop=True), full_groups, INNER_SPLITS, SEED + 900_000)
            preliminary_study = tune_model(
                SELECTED_LEARNER, X.reset_index(drop=True), y.reset_index(drop=True), PREDICTORS,
                full_inner_splits, FINAL_RANKING_TRIALS, SEED + 910_000,
            )
            preliminary_params = trial_model_parameters(preliminary_study.best_trial)
            full_ranking, full_ranking_detail = cross_fitted_permutation_ranking(
                SELECTED_LEARNER, X.reset_index(drop=True), y.reset_index(drop=True), PREDICTORS,
                preliminary_params, full_inner_splits, SEED + 920_000,
            )
            full_ordered = full_ranking.sort_values("rank").feature.tolist()
            full_candidate_feature_sets = build_candidate_feature_sets(full_ordered)
            deep_study = tune_model(
                SELECTED_LEARNER, X.reset_index(drop=True), y.reset_index(drop=True), PREDICTORS,
                full_inner_splits, FINAL_DEEP_TRIALS, SEED + 930_000,
                candidate_feature_sets=full_candidate_feature_sets,
            )
            chosen_trial, best_trial, one_se = choose_one_se_trial(deep_study)
            final_features = list(chosen_trial.user_attrs["features"])
            final_feature_set = chosen_trial.user_attrs.get("feature_set_name", "")
            final_params = trial_model_parameters(chosen_trial)
        else:
            full_inner_splits = make_splits(y.reset_index(drop=True), full_groups, INNER_SPLITS, SEED + 900_000)
            preliminary_study = tune_model(
                SELECTED_LEARNER, X.reset_index(drop=True), y.reset_index(drop=True), PREDICTORS,
                full_inner_splits, FINAL_RANKING_TRIALS, SEED + 910_000,
            )
            preliminary_params = trial_model_parameters(preliminary_study.best_trial)
            full_ranking, full_ranking_detail = cross_fitted_permutation_ranking(
                SELECTED_LEARNER, X.reset_index(drop=True), y.reset_index(drop=True), PREDICTORS,
                preliminary_params, full_inner_splits, SEED + 920_000,
            )
            full_ordered = full_ranking.sort_values("rank").feature.tolist()
            deep_study = tune_model(
                SELECTED_LEARNER, X.reset_index(drop=True), y.reset_index(drop=True), PREDICTORS,
                full_inner_splits, FINAL_DEEP_TRIALS, SEED + 930_000,
                ordered_features=full_ordered, subset_sizes=SUBSET_SIZES,
            )
            chosen_trial, best_trial, one_se = choose_one_se_trial(deep_study)
            selected_count = int(chosen_trial.params.get("subset_size", len(PREDICTORS)))
            final_features = full_ordered[:selected_count]
            final_params = trial_model_parameters(chosen_trial)

        source_parameters = {"selected_params": final_params,
            "selected_features": final_features, "preliminary_trials": study_table(preliminary_study),
            "deep_trials": study_table(deep_study)}
        save_cache("source_full_cohort_parameters", source_parameters)
    source_parameters["preliminary_trials"].to_csv(OUTPUT_DIR / "parameter_source_preliminary_trials.csv", index=False)
    source_parameters["deep_trials"].to_csv(OUTPUT_DIR / "parameter_source_deep_trials.csv", index=False)

    # PHASE 3B: updated mean-subset-size predictor selection.
    PREDICTORS, ranked_candidates, MEAN_SUBSET_SIZE = select_mean_subset(original_phase2, CANDIDATE_PREDICTORS, FEATURE_TIE_ORDER)
    FINAL_PREDICTOR_COUNT = len(PREDICTORS)
    FINAL_FEATURE_SET = f"top{FINAL_PREDICTOR_COUNT}_frequency_mean_subset"
    selection_frequency = ranked_candidates.copy()
    selection_frequency["clinical_predictor"] = selection_frequency.feature.map(FEATURE_LABELS)
    subset_sizes = original_phase2_fold_metrics[["repeat", "outer_fold", "outer_id", "selected_count"]].copy()
    boundary_tie = (len(PREDICTORS) < len(ranked_candidates) and
        ranked_candidates.selection_frequency.iloc[len(PREDICTORS)-1] == ranked_candidates.selection_frequency.iloc[len(PREDICTORS)])
    rule_summary = pd.DataFrame([{"quantity": "mean subset size", "value": MEAN_SUBSET_SIZE},
        {"quantity": "k (halves round up)", "value": len(PREDICTORS)},
        {"quantity": "tie at boundary", "value": bool(boundary_tie)}])
    print(f"Revised final set: {len(PREDICTORS)} predictors; mean original size: {MEAN_SUBSET_SIZE:.3f}", flush=True)
    X = X[PREDICTORS].copy()
    predictor_dictionary = pd.DataFrame({"clinical_predictor": [FEATURE_LABELS[x] for x in PREDICTORS],
        "field": PREDICTORS, "model_type": [model_type(x) for x in PREDICTORS]})
    selected_missingness_table = missingness_table.loc[missingness_table.field.isin(PREDICTORS)].copy()
    selected_parameter_count = candidate_parameter_count(X)
    selected_sample_size_table = riley_binary_requirements(len(PREDICTORS), y.mean(), anticipated_r2, TARGET_SHRINKAGE)
    selected_encoding_sample_size = riley_binary_requirements(int(selected_parameter_count.candidate_parameters.sum()),
        y.mean(), anticipated_r2, TARGET_SHRINKAGE)
    legacy_phase2, legacy_phase3 = original_phase2, source_parameters

    def choose_fixed_set_parameters(frame, outcome, splits, n_trials, seed, stage, legacy_result):
        # Same-training-fold parameter reuse. All model and calibration fits are fresh.
        return dict(legacy_result["selected_params"]), pd.DataFrame(columns=["trial", "mean_inner_auc"])
    def fixed_set_calibration_oof(frame, outcome, params, splits, seed, stage):
        prediction = np.full(len(outcome), np.nan)
        for fold, (train_index, valid_index) in enumerate(splits, 1):
            stored = load_cache(f"{stage}_fold{fold}")
            if stored is None:
                fitted = make_model(SELECTED_LEARNER, PREDICTORS, params, seed + fold)
                fitted.fit(frame.iloc[train_index][PREDICTORS], outcome.iloc[train_index])
                stored = {"valid_index": valid_index, "params": params,
                    "raw_probability": fitted.predict_proba(frame.iloc[valid_index][PREDICTORS])[:, 1]}
                save_cache(f"{stage}_fold{fold}", stored)
            np.testing.assert_array_equal(stored["valid_index"], valid_index)
            if stored["params"] != params:
                raise RuntimeError("Calibration checkpoint hyperparameters differ.")
            prediction[valid_index] = stored["raw_probability"]
        if not np.isfinite(prediction).all():
            raise RuntimeError("Incomplete calibration OOF predictions.")
        return prediction


    # PHASE 3C: fresh repeated OOF fits for the fixed predictor set
    phase2_raw = np.full((OUTER_REPEATS, len(y)), np.nan)
    phase2_calibrated = np.full((OUTER_REPEATS, len(y)), np.nan)
    phase2_fold_rows, phase2_trial_tables, phase2_outer_importance_rows = [], [], []
    for repeat, outer_splits in enumerate(outer_splits_by_repeat, 1):
        for fold, (outer_train, outer_test) in enumerate(outer_splits, 1):
            stage = f"meansize_r{repeat}_f{fold}"
            result = load_cache(stage)
            if result is None:
                X_train = X.iloc[outer_train][PREDICTORS].reset_index(drop=True)
                y_train = y.iloc[outer_train].reset_index(drop=True)
                groups_train = patient_groups[outer_train] if patient_groups is not None else None
                inner_splits = make_splits(y_train, groups_train, INNER_SPLITS, SEED + 200_000 * repeat + 2_000 * fold)
                base_seed = SEED + 300_000 * repeat + 3_000 * fold
                selected_params, trials = choose_fixed_set_parameters(X_train, y_train, inner_splits,
                    OUTER_TUNING_TRIALS, base_seed + 40_000, stage, legacy_phase2[(repeat, fold)])
                inner_raw = fixed_set_calibration_oof(X_train, y_train, selected_params, inner_splits,
                    base_seed + 60_000, stage + "_calibration")
                calibrator = fit_platt_coefficients(y_train, inner_raw)
                model_stage = stage + "_fitted_model"
                fitted_state = load_cache(model_stage)
                if fitted_state is None:
                    fitted = make_model(SELECTED_LEARNER, PREDICTORS, selected_params, base_seed + 80_000)
                    fitted.fit(X_train[PREDICTORS], y_train)
                    raw_probability = fitted.predict_proba(X.iloc[outer_test][PREDICTORS])[:, 1]
                    fitted_state = {"model": fitted, "test_index": outer_test, "params": selected_params,
                        "raw_probability": raw_probability, "calibrator": calibrator}
                    save_cache(model_stage, fitted_state)
                np.testing.assert_array_equal(fitted_state["test_index"], outer_test)
                if fitted_state["params"] != selected_params:
                    raise RuntimeError("Outer model checkpoint hyperparameters differ.")
                fitted = fitted_state["model"]
                raw_probability = fitted_state["raw_probability"]
                importance = outer_validation_importance(fitted, X.iloc[outer_test], y.iloc[outer_test],
                    PREDICTORS, raw_probability, base_seed + 90_000)
                result = {"test_index": outer_test, "selected_features": list(PREDICTORS),
                    "selected_feature_set": FINAL_FEATURE_SET,
                    "selected_params": selected_params, "calibrator": calibrator,
                    "raw_probability": raw_probability, "calibrated_probability": apply_platt(raw_probability, calibrator),
                    "trials": trials, "outer_importance": importance, "parameter_source": TUNING_MODE}
                save_cache(stage, result)
                status = "fitted and saved"
            else:
                status = "resumed"
            np.testing.assert_array_equal(result["test_index"], outer_test)
            if result["selected_features"] != PREDICTORS:
                raise RuntimeError("A validation checkpoint does not use exactly the selected predictors.")
            for key in ["raw_probability", "calibrated_probability"]:
                probability = np.asarray(result[key])
                if probability.shape != (len(outer_test),) or not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
                    raise RuntimeError("Invalid checkpoint probabilities.")
            phase2_raw[repeat - 1, outer_test] = result["raw_probability"]
            phase2_calibrated[repeat - 1, outer_test] = result["calibrated_probability"]
            outer_id = f"R{repeat}-F{fold}"
            trial_auc = pd.to_numeric(result["trials"]["mean_inner_auc"], errors="coerce") if len(result["trials"]) else pd.Series(dtype=float)
            phase2_fold_rows.append({"repeat": repeat, "outer_fold": fold, "outer_id": outer_id,
                "learner": SELECTED_LEARNER, "outer_n": len(outer_test), "outer_events": int(y.iloc[outer_test].sum()),
                "selected_count": len(PREDICTORS), "selected_feature_set": result["selected_feature_set"],
                "original_subset_size": len(legacy_phase2[(repeat, fold)]["selected_features"]),
                "parameter_source": result["parameter_source"],
                "best_inner_auc": float(trial_auc.max()) if trial_auc.notna().any() else np.nan,
                "outer_auc": safe_auc(y.iloc[outer_test], result["calibrated_probability"]),
                "outer_average_precision": safe_ap(y.iloc[outer_test], result["calibrated_probability"]),
                "calibration_intercept": result["calibrator"][0], "calibration_slope": result["calibrator"][1],
                "selected_params": json.dumps(result["selected_params"], sort_keys=True)})
            trials = result["trials"].copy()
            trials.insert(0, "outer_fold", fold)
            trials.insert(0, "repeat", repeat)
            phase2_trial_tables.append(trials)
            importance = result["outer_importance"].copy()
            importance.insert(0, "outer_id", outer_id)
            importance.insert(0, "outer_fold", fold)
            importance.insert(0, "repeat", repeat)
            phase2_outer_importance_rows.append(importance)
            print(f"{SELECTED_LEARNER} {len(PREDICTORS)} predictors | {outer_id} | {status}", flush=True)

    if not np.isfinite(phase2_calibrated).all() or not np.isfinite(phase2_raw).all():
        raise RuntimeError("Incomplete repeated OOF predictions.")
    phase2_fold_metrics = pd.DataFrame(phase2_fold_rows)
    phase2_trial_history = pd.concat(phase2_trial_tables, ignore_index=True)
    phase2_outer_importance = pd.concat(phase2_outer_importance_rows, ignore_index=True)
    final_oof_probability = phase2_calibrated.mean(axis=0)
    final_oof_raw_probability = phase2_raw.mean(axis=0)
    for name, frame in {"fixed_set_fold_metrics": phase2_fold_metrics, "fixed_set_trial_history": phase2_trial_history,
                        "fixed_set_outer_importance": phase2_outer_importance}.items():
        frame.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)
    display(phase2_fold_metrics.drop(columns=["selected_params"]).round(4))
    print(VALIDATION_SCOPE)


    # PHASE 3D: final deployable model and probability calibration
    phase3 = load_cache("meansize_full_cohort")
    if phase3 is None:
        full_frame, full_outcome = X[PREDICTORS].reset_index(drop=True), y.reset_index(drop=True)
        full_inner_splits = make_splits(full_outcome, patient_groups, INNER_SPLITS, SEED + 900_000)
        final_params, final_trials = choose_fixed_set_parameters(full_frame, full_outcome, full_inner_splits,
            FINAL_TUNING_TRIALS, SEED + 930_000, "meansize_full", legacy_phase3)
        full_inner_raw = fixed_set_calibration_oof(full_frame, full_outcome, final_params,
            full_inner_splits, SEED + 940_000, "meansize_full_calibration")
        final_calibrator = fit_platt_coefficients(full_outcome, full_inner_raw)
        deployable_model = make_model(SELECTED_LEARNER, PREDICTORS, final_params, SEED + 950_000)
        deployable_model.fit(full_frame, full_outcome)
        phase3 = {"selected_features": list(PREDICTORS), "selected_feature_set": FINAL_FEATURE_SET,
            "selected_params": final_params, "calibrator": final_calibrator, "model": deployable_model,
            "trials": final_trials, "inner_raw": full_inner_raw, "parameter_source": TUNING_MODE}
        save_cache("meansize_full_cohort", phase3)
    if phase3["selected_features"] != PREDICTORS:
        raise RuntimeError("The final checkpoint does not match the selected predictors.")
    FINAL_SELECTED_FEATURES = list(PREDICTORS)
    FINAL_HYPERPARAMETERS = phase3["selected_params"]
    FINAL_CALIBRATOR = phase3["calibrator"]
    FINAL_MODEL = phase3["model"]
    assert list(FINAL_SELECTED_FEATURES) == PREDICTORS
    final_feature_table = predictor_dictionary.copy()
    final_feature_table.insert(0, "final_order", np.arange(1, len(PREDICTORS) + 1))
    frequency_lookup = selection_frequency.set_index("feature").selection_frequency
    final_feature_table["historical_selection_frequency"] = [float(frequency_lookup[x]) for x in PREDICTORS]
    final_hyperparameter_table = pd.DataFrame([
        {"hyperparameter": "selection rule", "final_full_cohort_value": SELECTION_RULE},
        {"hyperparameter": "mean original subset size", "final_full_cohort_value": round(MEAN_SUBSET_SIZE, 3)},
        {"hyperparameter": "selected predictor count", "final_full_cohort_value": len(PREDICTORS)},
    ] + [{"hyperparameter": name, "final_full_cohort_value": value} for name, value in FINAL_HYPERPARAMETERS.items()
    ] + [{"hyperparameter": "Platt intercept", "final_full_cohort_value": FINAL_CALIBRATOR[0]},
         {"hyperparameter": "Platt slope", "final_full_cohort_value": FINAL_CALIBRATOR[1]}])
    model_bundle = {"learner": SELECTED_LEARNER, "model": FINAL_MODEL, "selected_features": FINAL_SELECTED_FEATURES,
        "selected_feature_set": FINAL_FEATURE_SET, "selection_rule": SELECTION_RULE, "hyperparameters": FINAL_HYPERPARAMETERS,
        "platt_calibrator": FINAL_CALIBRATOR, "feature_labels": FEATURE_LABELS,
        "categorical_features": [x for x in PREDICTORS if x in CATEGORICAL_FEATURES],
        "pipeline_version": PIPELINE_VERSION, "run_signature": RUN_SIGNATURE, "validation_scope": VALIDATION_SCOPE,
        "parameter_source": TUNING_MODE}
    model_bundle.update(numeric_features=NUMERIC_FEATURES, config=config, outcome=OUTCOME_NAME)
    atomic_joblib_dump(model_bundle, OUTPUT_DIR / "final_model_bundle.joblib")
    # Native CatBoost export avoids dependence on the module's wrapper class for deployment.
    if SELECTED_LEARNER == "CatBoost":
        FINAL_MODEL.model_.save_model(str(OUTPUT_DIR / "final_model.cbm"))
    phase3["trials"].to_csv(OUTPUT_DIR / "final_tuning_trials.csv", index=False)
    display(final_feature_table)
    display(final_hyperparameter_table)
    print(f"Performance below uses the new {len(PREDICTORS)}-predictor OOF probabilities.")


    performance_cache = load_cache("performance_intervals")
    if performance_cache is None:
        final_performance_ci = bootstrap_probability_metrics(y, final_oof_probability, BOOTSTRAPS, SEED + 1_000_000, patient_ids=patient_groups)
        threshold_performance_long = bootstrap_threshold_metrics(y, final_oof_probability, PROBABILITY_CUTOFFS, BOOTSTRAPS, SEED + 1_100_000, patient_ids=patient_groups)
        save_cache("performance_intervals", (final_performance_ci, threshold_performance_long))
    else:
        final_performance_ci, threshold_performance_long = performance_cache
    final_performance_ci["estimate_95_ci"] = [format_ci(row.estimate, row.ci_low, row.ci_high) for row in final_performance_ci.itertuples()]

    performance_display = final_performance_ci[["metric", "estimate_95_ci", "bootstrap_replicates"]].copy()

    performance_display = performance_display.merge(
        original_phase2_ci[["metric", "estimate_95_ci"]].rename(columns={"estimate_95_ci": "original_phase2_procedure_95_ci"}),
        on="metric", how="left")

    threshold_display = threshold_performance_long.copy()
    threshold_display["estimate_95_ci"] = [format_ci(row.estimate, row.ci_low, row.ci_high) for row in threshold_display.itertuples()]
    threshold_display = threshold_display.pivot(index="threshold", columns="metric", values="estimate_95_ci").reset_index()
    threshold_display["threshold"] = threshold_display["threshold"].map(lambda value: f"{100 * value:g}%")

    display(performance_display)
    display(threshold_display[["threshold", "Accuracy", "Balanced accuracy", "Sensitivity", "Specificity", "PPV", "NPV", "F1 score", "Matthews correlation coefficient"]])


    # OOF performance figures and probability-scale SHAP
    MODEL_TITLE = f"{len(PREDICTORS)}-predictor {SELECTED_LEARNER}"
    auc_row = final_performance_ci.loc[final_performance_ci.metric.eq("ROC AUC")].iloc[0]
    ap_row = final_performance_ci.loc[final_performance_ci.metric.eq("Average precision")].iloc[0]
    fpr, tpr, _ = roc_curve(y, final_oof_probability)
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.plot(fpr, tpr, color=FINAL_COLOR, lw=2.7,
            label=f"{SELECTED_LEARNER}: AUC {auc_row.estimate:.3f} ({auc_row.ci_low:.3f}–{auc_row.ci_high:.3f})")
    ax.plot([0, 1], [0, 1], color="#555555", ls="--", lw=1.2, label="Chance")
    ax.set(xlabel="1 − specificity", ylabel="Sensitivity", xlim=(0, 1), ylim=(0, 1))
    style_ax(ax, f"{MODEL_TITLE}: conditional OOF discrimination")
    ax.legend(frameon=False, loc="lower right")
    finish_figure(fig, "07_final_discrimination.png")

    precision, recall, _ = precision_recall_curve(y, final_oof_probability)
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.plot(recall, precision, color=FINAL_COLOR, lw=2.7,
            label=f"{SELECTED_LEARNER}: AP {ap_row.estimate:.3f} ({ap_row.ci_low:.3f}–{ap_row.ci_high:.3f})")
    ax.axhline(y.mean(), color="#555555", ls="--", lw=1.2, label=f"Prevalence ({y.mean():.3%})")
    ax.set(xlabel="Recall (sensitivity)", ylabel="Precision (PPV)", xlim=(0, 1), ylim=(0, 1))
    style_ax(ax, f"{MODEL_TITLE}: conditional OOF precision–recall")
    ax.legend(frameon=False, loc="upper right")
    finish_figure(fig, "08_final_precision_recall.png")

    def wilson_interval(events_count, total, z=1.96):
        if total == 0:
            return np.nan, np.nan
        proportion = events_count / total
        denominator = 1 + z ** 2 / total
        center = (proportion + z ** 2 / (2 * total)) / denominator
        half = z * np.sqrt(proportion * (1 - proportion) / total + z ** 2 / (4 * total ** 2)) / denominator
        return max(0, center - half), min(1, center + half)

    cal_points = calibration_points(y, final_oof_probability, bins=10)
    intervals = np.array([wilson_interval(row.events, row.n) for row in cal_points.itertuples()])
    calibration_max = min(0.35, max(0.05, np.quantile(final_oof_probability, 0.995) * 1.2, cal_points.observed.max() * 1.1))
    cal_intercept = final_performance_ci.loc[final_performance_ci.metric.eq("Calibration intercept")].iloc[0]
    cal_slope = final_performance_ci.loc[final_performance_ci.metric.eq("Calibration slope")].iloc[0]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.errorbar(cal_points.predicted, cal_points.observed,
                yerr=np.vstack([cal_points.observed - intervals[:, 0], intervals[:, 1] - cal_points.observed]),
                fmt="o-", color=FINAL_COLOR, lw=2.3, capsize=3, label="OOF quantile groups")
    ax.plot([0, calibration_max], [0, calibration_max], color="#555555", ls="--", lw=1.2, label="Ideal")
    ax.text(0.98, 0.04, f"Intercept {cal_intercept.estimate:.2f}\nSlope {cal_slope.estimate:.2f}",
            transform=ax.transAxes, ha="right", va="bottom")
    ax.set(xlabel="Mean predicted probability", ylabel=f"Observed {OUTCOME_LABEL} proportion",
           xlim=(0, calibration_max), ylim=(0, calibration_max))
    style_ax(ax, f"{MODEL_TITLE}: conditional OOF calibration")
    ax.legend(frameon=False, loc="upper left")
    finish_figure(fig, "09_final_calibration.png")

    dca_thresholds = np.linspace(0.005, DCA_MAX, 80)
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.plot(dca_thresholds, [net_benefit(y, final_oof_probability, t) for t in dca_thresholds],
            color=FINAL_COLOR, lw=2.7, label=SELECTED_LEARNER)
    ax.plot(dca_thresholds, y.mean() - (1 - y.mean()) * dca_thresholds / (1 - dca_thresholds),
            color="#666666", ls="--", lw=1.5, label="Treat all")
    ax.axhline(0, color="#222222", lw=1.2, label="Treat none")
    ax.set(xlabel="Threshold probability", ylabel="Net benefit", xlim=(0, DCA_MAX))
    style_ax(ax, f"{MODEL_TITLE}: conditional OOF decision curve")
    ax.legend(frameon=False)
    finish_figure(fig, "10_final_decision_curve.png")


    mean_abs_shap = pd.DataFrame(columns=["feature", "clinical_predictor", "mean_absolute_shap"])
    if not args.skip_shap:
        import shap
        # Model-agnostic SHAP of the complete, calibrated probability prediction.
        # Encode categories once for the whole cohort; restore numeric missingness before
        # prediction so CatBoost's missing-value handling stays active.
        def encode_shap_frame(frame, features):
            encoded = pd.DataFrame(index=frame.index)
            category_maps, numeric_missing_codes = {}, {}
            for feature in features:
                if feature in CATEGORICAL_FEATURES:
                    values = clean_text(frame[feature]).fillna("__MISSING__").astype(str)
                    categories = sorted(values.unique().tolist())
                    mapping = {value: index for index, value in enumerate(categories)}
                    encoded[feature] = values.map(mapping).astype(np.float64)
                    category_maps[feature] = {index: value for value, index in mapping.items()}
                else:
                    numeric = pd.to_numeric(frame[feature], errors="coerce").astype(float)
                    observed = numeric.dropna()
                    if not np.isfinite(observed.to_numpy()).all():
                        raise ValueError(f"Nonfinite numeric values in {feature}.")
                    missing_code = (float(observed.min()) - max(1.0, float(observed.max() - observed.min())) - 1.0
                                    if len(observed) else -1.0)
                    numeric_missing_codes[feature] = missing_code
                    encoded[feature] = numeric.fillna(missing_code).astype(np.float64)
            return encoded, category_maps, numeric_missing_codes

        shap_encoded, shap_category_maps, shap_numeric_missing_codes = encode_shap_frame(X, FINAL_SELECTED_FEATURES)

        def decode_shap_array(values):
            decoded = pd.DataFrame(np.asarray(values, dtype=np.float64), columns=FINAL_SELECTED_FEATURES)
            for feature in FINAL_SELECTED_FEATURES:
                if feature in CATEGORICAL_FEATURES:
                    codes = decoded[feature]
                    mapping = shap_category_maps[feature]
                    if not codes.isin(mapping).all():
                        raise ValueError(f"Unknown SHAP category code for {feature}.")
                    decoded[feature] = codes.map(mapping)
                else:
                    decoded[feature] = decoded[feature].mask(decoded[feature].eq(shap_numeric_missing_codes[feature]))
            return decoded

        def shap_predict(values):
            decoded = decode_shap_array(values)
            raw_probability = FINAL_MODEL.predict_proba(decoded[FINAL_SELECTED_FEATURES])[:, 1]
            return apply_platt(raw_probability, FINAL_CALIBRATOR)

        rng = np.random.default_rng(SEED + 1_200_000)
        event_indices = np.where(y.to_numpy() == 1)[0]
        nonevent_indices = np.where(y.to_numpy() == 0)[0]
        evaluation_indices = np.sort(np.r_[
            rng.choice(event_indices, min(SETTINGS["shap_events"], len(event_indices)), replace=False),
            rng.choice(nonevent_indices, min(SETTINGS["shap_nonevents"], len(nonevent_indices)), replace=False),
        ])
        background_indices = rng.choice(np.arange(len(y)), min(100, len(y)), replace=False)
        background = np.ascontiguousarray(shap_encoded.iloc[background_indices].to_numpy(dtype=np.float64))
        evaluation = shap_encoded.iloc[evaluation_indices]
        evaluation_array = np.ascontiguousarray(evaluation.to_numpy(dtype=np.float64))

        # Confirm that the SHAP wrapper explains the actual deployment predictions.
        direct_probability = apply_platt(
            FINAL_MODEL.predict_proba(X.iloc[evaluation_indices][FINAL_SELECTED_FEATURES])[:, 1], FINAL_CALIBRATOR
        )
        np.testing.assert_allclose(shap_predict(evaluation_array), direct_probability, rtol=1e-7, atol=1e-9)
        shap_saved = load_cache("probability_shap")
        if shap_saved is None:
            masker = shap.maskers.Independent(background)
            shap_explainer = shap.Explainer(shap_predict, masker, algorithm="permutation", seed=SEED)
            shap_values = shap_explainer(evaluation_array, max_evals=2 * len(FINAL_SELECTED_FEATURES) + 1)
            shap_saved = {"values": np.asarray(shap_values.values, dtype=float), "base_values": np.asarray(shap_values.base_values),
                          "evaluation_indices": evaluation_indices, "features": list(FINAL_SELECTED_FEATURES)}
            save_cache("probability_shap", shap_saved)
        np.testing.assert_array_equal(shap_saved["evaluation_indices"], evaluation_indices)
        assert shap_saved["features"] == FINAL_SELECTED_FEATURES
        shap_array = shap_saved["values"]
        np.testing.assert_allclose(
            np.asarray(shap_saved["base_values"]).reshape(-1) + shap_array.sum(axis=1),
            direct_probability, rtol=1e-6, atol=1e-8,
        )

        # Missing observations are gray; nominal category colors represent codes, not an ordering of risk.
        shap_display = evaluation.copy()
        for feature in FINAL_SELECTED_FEATURES:
            if feature in CATEGORICAL_FEATURES:
                missing_codes = [code for code, label in shap_category_maps[feature].items() if label == "__MISSING__"]
                shap_display.loc[shap_display[feature].isin(missing_codes), feature] = np.nan
            else:
                shap_display.loc[shap_display[feature].eq(shap_numeric_missing_codes[feature]), feature] = np.nan
        shap_display = shap_display.rename(columns=FEATURE_LABELS)
        shap.summary_plot(
            shap_array, shap_display, feature_names=shap_display.columns,
            max_display=min(15, len(FINAL_SELECTED_FEATURES)), show=False,
            plot_size=(11, 8), cmap=shap.plots.colors.red_blue,
        )
        fig = plt.gcf(); ax = plt.gca()
        style_ax(ax, "Final deployable model: SHAP summary")
        ax.set_xlabel(f"SHAP value (impact on predicted {OUTCOME_LABEL} probability)")
        fig.patch.set_facecolor(FIGURE_WHITE)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "11_final_shap_summary.png", bbox_inches="tight", facecolor=FIGURE_WHITE)
        plt.close("all"); plt.close(fig)

        mean_abs_shap = pd.DataFrame({
            "feature": FINAL_SELECTED_FEATURES,
            "clinical_predictor": [FEATURE_LABELS[x] for x in FINAL_SELECTED_FEATURES],
            "mean_absolute_shap": np.mean(np.abs(shap_array), axis=0),
        }).sort_values("mean_absolute_shap", ascending=False)
        display(mean_abs_shap)


    importance_by_outer = phase2_outer_importance.groupby(["outer_id", "feature"], as_index=False).agg(mean_auc_drop=("auc_drop", "mean"))
    matrix_features = [x for x in FINAL_SELECTED_FEATURES if x in importance_by_outer.feature.unique()]
    importance_matrix = importance_by_outer[importance_by_outer.feature.isin(matrix_features)].pivot(index="outer_id", columns="feature", values="mean_auc_drop")
    importance_matrix = importance_matrix.reindex(columns=matrix_features).rename(columns=FEATURE_LABELS)

    fig, ax = plt.subplots(figsize=(max(10, 0.7 * len(matrix_features)), 9))
    sns.heatmap(importance_matrix, cmap="Blues", linewidths=0, linecolor=None, cbar_kws={"label": "Held-out AUC decrease"}, ax=ax)
    ax.set(xlabel="", ylabel="Outer iteration")
    style_ax(ax, "Held-out permutation-importance matrix")
    ax.tick_params(axis="x", labelrotation=45)
    finish_figure(fig, "12_final_importance_matrix.png")

    permutation_summary = phase2_outer_importance.groupby(["outer_id", "feature"], as_index=False).agg(auc_drop=("auc_drop", "mean"))
    permutation_summary = permutation_summary[permutation_summary.feature.isin(FINAL_SELECTED_FEATURES)]
    permutation_summary = permutation_summary.groupby("feature", as_index=False).agg(
        mean_auc_drop=("auc_drop", "mean"), fold_p025=("auc_drop", lambda x: np.percentile(x, 2.5)),
        fold_p975=("auc_drop", lambda x: np.percentile(x, 97.5)), evaluated_outer_iterations=("auc_drop", "size"),
    ).sort_values("mean_auc_drop")
    permutation_summary["clinical_predictor"] = permutation_summary.feature.map(FEATURE_LABELS)

    fig, ax = plt.subplots(figsize=(10, max(5, 0.48 * len(permutation_summary))))
    xerr = np.maximum(0, np.vstack([permutation_summary.mean_auc_drop - permutation_summary.fold_p025,
                                   permutation_summary.fold_p975 - permutation_summary.mean_auc_drop]))
    ax.errorbar(permutation_summary.mean_auc_drop, permutation_summary.clinical_predictor,
                xerr=xerr, fmt="o", color=FINAL_COLOR, ecolor="#6D8FA3", capsize=3)
    ax.axvline(0, color="#444444", lw=1.1)
    ax.set(xlabel="Decrease in held-out ROC AUC after permutation", ylabel="")
    style_ax(ax, "Cross-fitted permutation importance")
    finish_figure(fig, "13_final_permutation_importance.png")
    display(permutation_summary.sort_values("mean_auc_drop", ascending=False).round(4))


    # Conditional ridge coefficients, when the screen selects ridge logistic.
    RIDGE_COEFFICIENT_COLUMNS = [
        "clinical_predictor", "field", "term_type", "comparison",
        "clinically_meaningful_increment", "reference_level",
        "ridge_log_odds_coefficient", "ridge_odds_ratio",
        "platt_adjusted_log_odds_coefficient", "platt_adjusted_odds_ratio",
        "ridge_C", "class_weight", "interpretation_note",
    ]
    ridge_coefficient_table = pd.DataFrame(columns=RIDGE_COEFFICIENT_COLUMNS)

    if SELECTED_LEARNER == "Ridge logistic":
        if not isinstance(FINAL_MODEL, Pipeline):
            raise TypeError("The selected ridge model is expected to be a scikit-learn Pipeline.")
        ridge_preprocessor = FINAL_MODEL.named_steps["preprocess"]
        ridge_estimator = FINAL_MODEL.named_steps["model"]
        transformed_coefficients = np.asarray(ridge_estimator.coef_, dtype=float).reshape(-1)
        platt_slope = float(FINAL_CALIBRATOR[1])
        ridge_c = float(FINAL_HYPERPARAMETERS.get("C", ridge_estimator.C))
        ridge_class_weight = FINAL_HYPERPARAMETERS.get("class_weight", ridge_estimator.class_weight)

        meaningful_increments = {
            "predictor_01": (10.0, "per 10 years"),
            "predictor_09": (10.0, "per 10 mm"),
            "predictor_11": (5.0, "per 5 kg/m²"),
            "predictor_02": (1.0, "per one dataset category"),
            "predictor_14": (1.0, "per one dataset category"),
            "predictor_16": (1.0, "per one dataset category"),
        }

        def finite_exp(value):
            return float(np.exp(np.clip(value, -50, 50)))

        def coefficient_row(feature, term_type, comparison, increment_label, reference, coefficient, note):
            adjusted_coefficient = platt_slope * float(coefficient)
            return {
                "clinical_predictor": FEATURE_LABELS.get(feature, feature),
                "field": feature,
                "term_type": term_type,
                "comparison": comparison,
                "clinically_meaningful_increment": increment_label,
                "reference_level": reference,
                "ridge_log_odds_coefficient": float(coefficient),
                "ridge_odds_ratio": finite_exp(coefficient),
                "platt_adjusted_log_odds_coefficient": adjusted_coefficient,
                "platt_adjusted_odds_ratio": finite_exp(adjusted_coefficient),
                "ridge_C": ridge_c,
                "class_weight": str(ridge_class_weight),
                "interpretation_note": note,
            }

        coefficient_rows = []
        coefficient_offset = 0
        ridge_numeric_features = [x for x in FINAL_SELECTED_FEATURES if x in NUMERIC_FEATURES]
        if ridge_numeric_features:
            numeric_pipeline = ridge_preprocessor.named_transformers_["numeric"]
            numeric_imputer = numeric_pipeline.named_steps["impute"]
            numeric_output_names = list(numeric_imputer.get_feature_names_out(ridge_numeric_features))
            numeric_scales = (np.asarray(numeric_pipeline.named_steps["scale"].scale_, dtype=float)
                              if "scale" in numeric_pipeline.named_steps
                              else np.ones(len(numeric_output_names), dtype=float))
            numeric_coefficients = transformed_coefficients[
                coefficient_offset:coefficient_offset + len(numeric_output_names)
            ]
            for output_name, scaled_coefficient, scale in zip(
                numeric_output_names, numeric_coefficients, numeric_scales
            ):
                raw_unit_coefficient = float(scaled_coefficient) / float(scale)
                if output_name.startswith("missingindicator_"):
                    feature = output_name.removeprefix("missingindicator_")
                    coefficient_rows.append(coefficient_row(
                        feature, "missingness indicator", "Missing vs observed", "binary contrast",
                        "Observed", raw_unit_coefficient,
                        "Effect of the fold-fitted numeric missingness indicator; not the effect of the measured value.",
                    ))
                else:
                    feature = output_name
                    increment, increment_label = meaningful_increments.get(feature, (1.0, "per one unit"))
                    coefficient_rows.append(coefficient_row(
                        feature,
                        "ordinal" if feature in ORDINAL_FEATURES else "continuous",
                        increment_label, increment_label, "Not applicable",
                        raw_unit_coefficient * increment,
                        "L2-shrunk coefficient rescaled from the standardized model input.",
                    ))
            coefficient_offset += len(numeric_output_names)

        ridge_categorical_features = [x for x in FINAL_SELECTED_FEATURES if x in CATEGORICAL_FEATURES]
        if ridge_categorical_features:
            categorical_pipeline = ridge_preprocessor.named_transformers_["categorical"]
            category_encoder = categorical_pipeline.named_steps["onehot"]

            def category_order(value):
                text_value = str(value)
                if text_value == "__MISSING__":
                    return (2, np.inf, text_value)
                try:
                    return (0, float(text_value), text_value)
                except ValueError:
                    return (1, 0.0, text_value)

            for feature, categories in zip(ridge_categorical_features, category_encoder.categories_):
                categories = [str(value) for value in categories]
                level_coefficients = transformed_coefficients[
                    coefficient_offset:coefficient_offset + len(categories)
                ]
                nonmissing_indices = [i for i, value in enumerate(categories) if value != "__MISSING__"]
                candidate_indices = nonmissing_indices if nonmissing_indices else list(range(len(categories)))
                reference_index = min(candidate_indices, key=lambda i: category_order(categories[i]))
                reference_level = categories[reference_index]
                reference_coefficient = float(level_coefficients[reference_index])
                for level_index, (level, level_coefficient) in enumerate(zip(categories, level_coefficients)):
                    if level_index == reference_index:
                        continue
                    contrast = float(level_coefficient) - reference_coefficient
                    coefficient_rows.append(coefficient_row(
                        feature, "categorical contrast", f"{level} vs {reference_level}",
                        "level contrast", reference_level, contrast,
                        "Difference between two L2-shrunk dummy coefficients; valid despite retaining all encoded levels.",
                    ))
                coefficient_offset += len(categories)

        if coefficient_offset != len(transformed_coefficients):
            raise RuntimeError(
                f"Mapped {coefficient_offset} ridge terms but found {len(transformed_coefficients)} coefficients."
            )

        ridge_coefficient_table = pd.DataFrame(coefficient_rows, columns=RIDGE_COEFFICIENT_COLUMNS)
        ridge_coefficient_table = ridge_coefficient_table.sort_values(
            ["clinical_predictor", "term_type", "comparison"]
        ).reset_index(drop=True)
        display(
            "**Ridge coefficient interpretation:** odds ratios are predictive model contrasts, not causal effects. "
            "The Platt-adjusted columns describe calibrated log odds. SHAP is separately computed on the calibrated probability scale."
        )
        display(ridge_coefficient_table.round(4))
    else:
        display(
            f"**Ridge coefficient table not applicable:** Phase 2 selected **{SELECTED_LEARNER}**. "
            "The exported table is intentionally empty."
        )

    # Optional published-score comparison
    comparison_mask = None
    if RUN_COMPARISON:
        def binary_field(series):
            raw = clean_text(series).str.lower()
            numeric = pd.to_numeric(raw, errors="coerce")
            out = pd.Series(np.nan, index=series.index, dtype=float)
            out.loc[numeric.eq(1)] = 1.0
            out.loc[numeric.isin([0, 2])] = 0.0
            out.loc[raw.isin(["yes", "y", "true", "present", "checked"])] = 1.0
            out.loc[raw.isin(["no", "n", "false", "absent", "unchecked"])] = 0.0
            return out

        def severe_calcification(series):
            raw = clean_text(series).str.lower()
            numeric = pd.to_numeric(raw, errors="coerce")
            out = pd.Series(np.nan, index=series.index, dtype=float)
            out.loc[numeric.notna()] = numeric.loc[numeric.notna()].eq(4).astype(float)
            textual = raw.notna() & numeric.isna()
            out.loc[textual] = raw.loc[textual].str.contains(r"severe|heavy", regex=True).astype(float)
            return out

        open_clean_components = pd.DataFrame({
            "age": numeric_field(data["predictor_01"]),
            "predictor_13": binary_field(data["predictor_13"]),
            "occlusion_length": numeric_field(data["predictor_09"]),
            "lvef": numeric_field(data["comparator_lvef"]),
            "severe_calcification": severe_calcification(data["predictor_02"]),
        }, index=data.index)


        open_clean_score, open_clean_published_risk, open_clean_complete = open_clean_from_components(open_clean_components)
        print(f"OPEN-CLEAN complete cases: {int(open_clean_complete.sum()):,}/{len(y):,}; perforations: {int(y[open_clean_complete].sum()):,}")

        # Full-cohort sensitivity analysis: imputation comes only from the corresponding outer-training set.
        open_clean_imputed_score_repeats = np.full((OUTER_REPEATS, len(y)), np.nan)
        open_clean_imputed_risk_repeats = np.full((OUTER_REPEATS, len(y)), np.nan)
        for repeat, splits in enumerate(outer_splits_by_repeat):
            for outer_train, outer_test in splits:
                train_components = open_clean_components.iloc[outer_train]
                test_components = open_clean_components.iloc[outer_test].copy()
                for column in ["age", "occlusion_length", "lvef"]:
                    test_components[column] = test_components[column].fillna(train_components[column].median())
                for column in ["predictor_13", "severe_calcification"]:
                    mode = train_components[column].mode(dropna=True)
                    test_components[column] = test_components[column].fillna(float(mode.iloc[0]) if len(mode) else 0.0)
                score, risk, complete = open_clean_from_components(test_components)
                if not complete.all():
                    raise RuntimeError("Outer-training imputation did not complete OPEN-CLEAN components.")
                open_clean_imputed_score_repeats[repeat, outer_test] = score.to_numpy()
                open_clean_imputed_risk_repeats[repeat, outer_test] = risk.to_numpy()
        open_clean_imputed_score = open_clean_imputed_score_repeats.mean(axis=0)
        open_clean_imputed_risk = open_clean_imputed_risk_repeats.mean(axis=0)

        def compute_midrank(values):
            order = np.argsort(values)
            sorted_values = values[order]
            n = len(values)
            midranks = np.zeros(n, dtype=float)
            i = 0
            while i < n:
                j = i
                while j < n and sorted_values[j] == sorted_values[i]:
                    j += 1
                midranks[i:j] = 0.5 * (i + j - 1) + 1
                i = j
            result = np.empty(n, dtype=float)
            result[order] = midranks
            return result

        def fast_delong(predictions_sorted_transposed, label_1_count):
            m = label_1_count
            n = predictions_sorted_transposed.shape[1] - m
            positive = predictions_sorted_transposed[:, :m]
            negative = predictions_sorted_transposed[:, m:]
            k = predictions_sorted_transposed.shape[0]
            tx = np.empty((k, m)); ty = np.empty((k, n)); tz = np.empty((k, m + n))
            for classifier in range(k):
                tx[classifier] = compute_midrank(positive[classifier])
                ty[classifier] = compute_midrank(negative[classifier])
                tz[classifier] = compute_midrank(predictions_sorted_transposed[classifier])
            aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / (2.0 * n)
            v01 = (tz[:, :m] - tx) / n
            v10 = 1.0 - (tz[:, m:] - ty) / m
            sx = np.atleast_2d(np.cov(v01))
            sy = np.atleast_2d(np.cov(v10))
            covariance = sx / m + sy / n
            return aucs, covariance

        def paired_delong(y_true, score_a, score_b):
            y_array = np.asarray(y_true, dtype=int)
            order = np.argsort(-y_array)
            predictions = np.vstack([np.asarray(score_a), np.asarray(score_b)])[:, order]
            aucs, covariance = fast_delong(predictions, int(y_array.sum()))
            contrast = np.array([-1.0, 1.0])
            difference = float(aucs[1] - aucs[0])
            variance = float(contrast @ covariance @ contrast)
            standard_error = np.sqrt(max(variance, 0))
            z_value = difference / standard_error if standard_error > 0 else np.nan
            p_value = float(2 * norm.sf(abs(z_value))) if np.isfinite(z_value) else np.nan
            if patient_groups is not None:
                z_value, p_value = np.nan, np.nan
            return {"auc_reference": aucs[0], "auc_final_model": aucs[1], "difference": difference,
                    "standard_error": standard_error, "z": z_value, "p_value": p_value}

        comparison_mask = open_clean_complete.to_numpy()
        comparison_y = y.to_numpy()[comparison_mask]
        comparison_final = final_oof_probability[comparison_mask]
        comparison_score = open_clean_score.to_numpy()[comparison_mask]
        comparison_risk = open_clean_published_risk.to_numpy()[comparison_mask]
        comparison_patients = patient_groups[comparison_mask] if patient_groups is not None else None
        if min(np.sum(comparison_y == 0), np.sum(comparison_y == 1)) < 2:
            raise ValueError("OPEN-CLEAN comparison needs at least two events and two non-events among complete cases.")
        delong_result = paired_delong(comparison_y, comparison_score, comparison_final)
        # Ordinary DeLong assumes independent observations; suppress its p-value
        # when repeated participant records require cluster-aware inference.
        if comparison_patients is not None:
            delong_result.update(z=np.nan, p_value=np.nan)
        difference_samples = [safe_auc(comparison_y[idx], comparison_final[idx]) - safe_auc(comparison_y[idx], comparison_score[idx])
            for idx in bootstrap_indices(comparison_y, SUBGROUP_BOOTSTRAPS, SEED + 1_350_000, comparison_patients)]


        comparison_performance = []
        for model_name, probability in [(SELECTED_LEARNER, comparison_final), ("OPEN-CLEAN as published", comparison_risk)]:
            ci = bootstrap_probability_metrics(comparison_y, probability, SUBGROUP_BOOTSTRAPS,
                                               SEED + 1_300_000 + len(comparison_performance), patient_ids=comparison_patients)
            ci.insert(0, "model", model_name)
            comparison_performance.append(ci)
        comparison_performance = pd.concat(comparison_performance, ignore_index=True)

        comparison_inference = pd.DataFrame([{
            "comparison_population_n": len(comparison_y), "events": int(comparison_y.sum()),
            "auc_open_clean": delong_result["auc_reference"], "auc_final_model": delong_result["auc_final_model"],
            "auc_difference_final_minus_open_clean": delong_result["difference"],
            "delong_z": delong_result["z"], "delong_p": delong_result["p_value"],
        }])
        comparison_inference["paired_bootstrap_auc_difference_low"] = np.percentile(difference_samples, 2.5)
        comparison_inference["paired_bootstrap_auc_difference_high"] = np.percentile(difference_samples, 97.5)
        comparison_inference["delong_note"] = "Suppressed for repeated participants" if comparison_patients is not None else "Row independence assumed"
        imputed_sensitivity_performance = pd.DataFrame([
            {"model": SELECTED_LEARNER, **probability_metric_dict(y, final_oof_probability)},
            {"model": "OPEN-CLEAN with outer-training imputation", **probability_metric_dict(y, open_clean_imputed_risk)},
        ])
        display(comparison_inference.round(5))
        display(comparison_performance.assign(estimate_95_ci=lambda d: [format_ci(r.estimate, r.ci_low, r.ci_high) for r in d.itertuples()])[["model", "metric", "estimate_95_ci"]])
        display(imputed_sensitivity_performance.round(4))
    else:
        print("Comparator disabled.")
    if RUN_COMPARISON:
        fig, ax = plt.subplots(figsize=(9, 7))
        for label, score, color, width in [(SELECTED_LEARNER, comparison_final, FINAL_COLOR, 2.7),
                                            ("OPEN-CLEAN", comparison_score, OPEN_CLEAN_COLOR, 2.3)]:
            fpr, tpr, _ = roc_curve(comparison_y, score)
            ax.plot(fpr, tpr, color=color, lw=width, label=f"{label} (AUC {roc_auc_score(comparison_y, score):.3f})")
        ax.plot([0, 1], [0, 1], color="#555555", ls="--", lw=1.2)
        inference_label = (f"Paired DeLong p={delong_result['p_value']:.4g}" if comparison_patients is None
                           else "Cluster bootstrap inference: see results table")
        ax.text(0.98, 0.05, inference_label, transform=ax.transAxes, ha="right")
        ax.set(xlabel="1 − specificity", ylabel="Sensitivity", xlim=(0, 1), ylim=(0, 1))
        style_ax(ax, "Final model versus OPEN-CLEAN: discrimination")
        ax.legend(frameon=False, loc="lower right")
        finish_figure(fig, "14_comparison_discrimination_delong.png")

        fig, ax = plt.subplots(figsize=(9, 7))
        for label, score, color, width in [(SELECTED_LEARNER, comparison_final, FINAL_COLOR, 2.7),
                                            ("OPEN-CLEAN", comparison_score, OPEN_CLEAN_COLOR, 2.3)]:
            precision, recall, _ = precision_recall_curve(comparison_y, score)
            ax.plot(recall, precision, color=color, lw=width, label=f"{label} (AP {average_precision_score(comparison_y, score):.3f})")
        ax.axhline(comparison_y.mean(), color="#555555", ls="--", lw=1.2, label=f"Prevalence ({comparison_y.mean():.3%})")
        ax.set(xlabel="Recall (sensitivity)", ylabel="Precision (PPV)", xlim=(0, 1), ylim=(0, 1))
        style_ax(ax, "Final model versus OPEN-CLEAN: precision–recall")
        ax.legend(frameon=False, loc="upper right")
        finish_figure(fig, "15_comparison_precision_recall.png")

        fig, ax = plt.subplots(figsize=(9, 7))
        comparison_cal_max = max(0.35, np.quantile(comparison_final, 0.995) * 1.1)
        for label, probability, color in [(SELECTED_LEARNER, comparison_final, FINAL_COLOR),
                                           ("OPEN-CLEAN published risks", comparison_risk, OPEN_CLEAN_COLOR)]:
            points = calibration_points(comparison_y, probability, bins=8)
            ax.plot(points.predicted, points.observed, "o-", color=color, lw=2.3, label=label)
        ax.plot([0, comparison_cal_max], [0, comparison_cal_max], color="#555555", ls="--", lw=1.2, label="Ideal")
        ax.set(xlabel="Mean predicted probability", ylabel="Observed perforation proportion",
               xlim=(0, comparison_cal_max), ylim=(0, comparison_cal_max))
        style_ax(ax, "Final model versus OPEN-CLEAN: calibration")
        ax.legend(frameon=False, loc="upper left")
        finish_figure(fig, "16_comparison_calibration.png")

        fig, ax = plt.subplots(figsize=(9, 7))
        for label, probability, color in [(SELECTED_LEARNER, comparison_final, FINAL_COLOR),
                                           ("OPEN-CLEAN published risks", comparison_risk, OPEN_CLEAN_COLOR)]:
            ax.plot(dca_thresholds, [net_benefit(comparison_y, probability, threshold) for threshold in dca_thresholds],
                    color=color, lw=2.5, label=label)
        ax.plot(dca_thresholds, comparison_y.mean() - (1 - comparison_y.mean()) * dca_thresholds / (1 - dca_thresholds),
                color="#666666", ls="--", lw=1.5, label="Treat all")
        ax.axhline(0, color="#222222", lw=1.2, label="Treat none")
        ax.set(xlabel="Threshold probability", ylabel="Net benefit", xlim=(0, DCA_MAX))
        style_ax(ax, "Final model versus OPEN-CLEAN: decision curves")
        ax.legend(frameon=False)
        finish_figure(fig, "17_comparison_decision_curve.png")


    # Subgroup, center, fairness and descriptive analyses
    age_for_subgroup = numeric_field(data["predictor_01"])
    age_values = age_for_subgroup.to_numpy(dtype=float, na_value=np.nan)
    subgroup_definitions = {
        "Age": pd.Series(np.where(np.isnan(age_values), "Missing age", np.where(age_values >= 65, "≥65 years", "<65 years")), index=data.index),
        "Sex": clean_text(data["predictor_17"]).map({"0": "Female", "0.0": "Female", "1": "Male", "1.0": "Male"}).fillna("Other/missing"),
    }
    time_cutoff = np.nan
    if TIME_FIELD in data.columns:
        procedure_year = numeric_field(data[TIME_FIELD])
        procedure_year_values = procedure_year.to_numpy(dtype=float, na_value=np.nan)
        if np.isfinite(procedure_year_values).any():
            time_cutoff = int(np.nanmedian(procedure_year_values))
            subgroup_definitions["Procedure era"] = pd.Series(
                np.where(np.isnan(procedure_year_values), "Missing year", np.where(procedure_year_values <= time_cutoff, f"≤{time_cutoff}", f">{time_cutoff}")),
                index=data.index,
            )

    subgroup_rows = []
    for domain, groups in subgroup_definitions.items():
        groups = groups.astype("string").fillna("Missing")
        for group in groups.unique():
            mask = groups.eq(group).fillna(False).to_numpy(dtype=bool)
            local_y, local_p = y.to_numpy()[mask], final_oof_probability[mask]
            row = {"domain": domain, "group": group, "n": int(mask.sum()), "events": int(local_y.sum()), "prevalence": np.mean(local_y)}
            if np.sum(local_y) >= 5 and np.sum(local_y == 0) >= 20:
                ci = bootstrap_probability_metrics(local_y, local_p, SUBGROUP_BOOTSTRAPS, SEED + 1_400_000 + len(subgroup_rows), patient_ids=patient_groups[mask] if patient_groups is not None else None)
                for metric in ["ROC AUC", "Average precision", "Brier score", "Calibration slope", "Observed:expected ratio"]:
                    metric_row = ci.loc[ci.metric.eq(metric)].iloc[0]
                    row[metric] = metric_row.estimate
                    row[f"{metric} 95% CI"] = format_ci(metric_row.estimate, metric_row.ci_low, metric_row.ci_high)
            subgroup_rows.append(row)
    subgroup_performance = pd.DataFrame(subgroup_rows)
    display(f"**Procedure-era cutoff:** {time_cutoff if np.isfinite(time_cutoff) else 'procedure_year unavailable'}")
    display(subgroup_performance)
    def bootstrap_scalar_ci(y_true, score, function, replicates=500, seed=SEED, patient_ids=None):
        values = []
        y_array, score_array = np.asarray(y_true), np.asarray(score)
        for index in bootstrap_indices(y_array, replicates, seed, patient_ids):
            value = function(y_array[index], score_array[index])
            if np.isfinite(value):
                values.append(value)
        return (np.percentile(values, 2.5), np.percentile(values, 97.5)) if values else (np.nan, np.nan)

    center_rows = []
    if CENTER_FIELD in data.columns:
        centers = clean_text(data[CENTER_FIELD]).fillna("Missing center")
        for center in sorted(centers.unique()):
            mask = centers.eq(center).to_numpy()
            local_y, local_p = y.to_numpy()[mask], final_oof_probability[mask]
            row = {
                "center": center, "n": int(mask.sum()), "events": int(local_y.sum()),
                "event_rate": np.mean(local_y), "mean_final_oof_probability": np.mean(local_p),
                "observed_expected_ratio": np.sum(local_y) / np.sum(local_p),
                "brier_score": brier_score_loss(local_y, local_p),
            }
            if np.sum(local_y) >= 5 and np.sum(local_y == 0) >= 20:
                row["roc_auc"] = roc_auc_score(local_y, local_p)
                row["roc_auc_low"], row["roc_auc_high"] = bootstrap_scalar_ci(
                    local_y, local_p, roc_auc_score, min(500, SUBGROUP_BOOTSTRAPS), SEED + 1_500_000 + len(center_rows), patient_ids=patient_groups[mask] if patient_groups is not None else None)
                row["average_precision"] = average_precision_score(local_y, local_p)
            else:
                row.update({"roc_auc": np.nan, "roc_auc_low": np.nan, "roc_auc_high": np.nan, "average_precision": np.nan})
            if comparison_mask is not None:
                local_open_complete = mask & comparison_mask
                row["open_clean_complete_n"] = int(local_open_complete.sum())
                center_y = y.to_numpy()[local_open_complete]
                if local_open_complete.sum() and center_y.sum() >= 5 and np.sum(center_y == 0) >= 20:
                    center_final = final_oof_probability[local_open_complete]
                    center_open_score = open_clean_score.to_numpy()[local_open_complete]
                    center_open_risk = open_clean_published_risk.to_numpy()[local_open_complete]
                    inference = paired_delong(center_y, center_open_score, center_final)
                    row.update({"open_clean_auc": roc_auc_score(center_y, center_open_score),
                                "open_clean_brier": brier_score_loss(center_y, center_open_risk),
                                "auc_difference_final_minus_open_clean": inference["difference"],
                                "delong_p": inference["p_value"]})
                else:
                    row.update({"open_clean_auc": np.nan, "open_clean_brier": np.nan,
                                "auc_difference_final_minus_open_clean": np.nan, "delong_p": np.nan})
            center_rows.append(row)
    center_comparison = pd.DataFrame(center_rows)
    if len(center_comparison):
        display(center_comparison.sort_values("n", ascending=False).round(4))
    else:
        print(f"Center analysis skipped because {CENTER_FIELD!r} is unavailable.")
        center_comparison = pd.DataFrame(columns=["center", "n", "events", "event_rate", "mean_final_oof_probability",
                                                  "observed_expected_ratio", "brier_score", "roc_auc", "roc_auc_low",
                                                  "roc_auc_high", "average_precision"])

    eligible_centers = center_comparison.dropna(subset=["roc_auc"]).sort_values("roc_auc")
    if len(eligible_centers):
        fig, ax = plt.subplots(figsize=(10, max(5, 0.4 * len(eligible_centers))))
        xerr = np.maximum(0, np.vstack([eligible_centers.roc_auc - eligible_centers.roc_auc_low,
                                        eligible_centers.roc_auc_high - eligible_centers.roc_auc]))
        ax.errorbar(eligible_centers.roc_auc, eligible_centers.center, xerr=xerr, fmt="o", color=FINAL_COLOR, capsize=3)
        ax.axvline(roc_auc_score(y, final_oof_probability), color=OPEN_CLEAN_COLOR, ls="--", lw=1.3, label="Overall OOF AUC")
        ax.set(xlabel="Center-specific OOF ROC AUC (95% bootstrap CI)", ylabel="", xlim=(0, 1))
        style_ax(ax, "Final-model discrimination by center")
        ax.legend(frameon=False)
        finish_figure(fig, "18_center_auc_forest.png")

    if len(center_comparison):
        fig, ax = plt.subplots(figsize=(9, 7))
        sizes = 30 + 270 * center_comparison.n / center_comparison.n.max()
        ax.scatter(center_comparison.mean_final_oof_probability, center_comparison.event_rate,
                   s=sizes, color=FINAL_COLOR, alpha=0.75, edgecolor="white")
        maximum = max(0.05, center_comparison[["mean_final_oof_probability", "event_rate"]].max().max() * 1.15)
        ax.plot([0, maximum], [0, maximum], color="#555555", ls="--", lw=1.2)
        ax.set(xlabel="Center mean OOF predicted probability", ylabel=f"Center observed {OUTCOME_LABEL} rate",
               xlim=(0, maximum), ylim=(0, maximum))
        style_ax(ax, f"Center-level observed versus predicted {OUTCOME_LABEL} risk")
        finish_figure(fig, "19_center_observed_vs_predicted.png")
    fairness_domains = dict(subgroup_definitions)
    if "subgroup_field" in data.columns:
        fairness_domains["Race"] = clean_text(data["subgroup_field"]).fillna("Missing")

    def fairness_group_metrics(y_true, probability, threshold):
        values = classification_metric_dict(y_true, probability, threshold)
        y_array, p = np.asarray(y_true), np.asarray(probability)
        return {
            "ROC AUC": safe_auc(y_array, p), "Average precision": safe_ap(y_array, p),
            "Brier score": brier_score_loss(y_array, p),
            "Calibration gap (mean predicted − observed)": np.mean(p) - np.mean(y_array),
            "Sensitivity": values["Sensitivity"], "False-positive rate": 1 - values["Specificity"],
            "PPV": values["PPV"], "Selection rate": values["Predicted-positive proportion"],
        }

    fairness_rows, fairness_gap_rows = [], []
    for domain, groups in fairness_domains.items():
        eligible_groups = []
        for group in groups.dropna().unique():
            mask = groups.eq(group).fillna(False).to_numpy(dtype=bool)
            local_y, local_p = y.to_numpy()[mask], final_oof_probability[mask]
            metrics = fairness_group_metrics(local_y, local_p, FAIRNESS_THRESHOLD)
            fairness_rows.append({"domain": domain, "group": group, "n": int(mask.sum()), "events": int(local_y.sum()),
                                  "prevalence": np.mean(local_y), **metrics})
            if mask.sum() >= 50 and local_y.sum() >= 5 and np.sum(local_y == 0) >= 20:
                eligible_groups.append(group)

        if len(eligible_groups) >= 2:
            eligible_mask = groups.isin(eligible_groups).fillna(False).to_numpy(dtype=bool)
            local_y = y.to_numpy()[eligible_mask]
            local_p = final_oof_probability[eligible_mask]
            local_group = groups.to_numpy()[eligible_mask]
            point_values = {}
            for group in eligible_groups:
                group_mask = local_group == group
                point_values[group] = fairness_group_metrics(local_y[group_mask], local_p[group_mask], FAIRNESS_THRESHOLD)
            metric_names = list(next(iter(point_values.values())).keys())
            gap_samples = {metric: [] for metric in metric_names}
            for index in bootstrap_indices(local_y, SUBGROUP_BOOTSTRAPS, SEED + 1_600_000 + len(fairness_gap_rows), patient_ids=patient_groups[eligible_mask] if patient_groups is not None else None):
                sampled_y, sampled_p, sampled_group = local_y[index], local_p[index], local_group[index]
                sampled_values = {}
                for group in eligible_groups:
                    group_mask = sampled_group == group
                    if group_mask.sum() and np.sum(sampled_y[group_mask]) and np.sum(sampled_y[group_mask] == 0):
                        sampled_values[group] = fairness_group_metrics(sampled_y[group_mask], sampled_p[group_mask], FAIRNESS_THRESHOLD)
                if len(sampled_values) == len(eligible_groups):
                    for metric in metric_names:
                        values = [sampled_values[group][metric] for group in eligible_groups]
                        if np.all(np.isfinite(values)):
                            gap_samples[metric].append(max(values) - min(values))
            for metric in metric_names:
                point = [point_values[group][metric] for group in eligible_groups]
                samples = gap_samples[metric]
                fairness_gap_rows.append({
                    "domain": domain, "metric": metric, "eligible_groups": " | ".join(map(str, eligible_groups)),
                    "max_minus_min_gap": max(point) - min(point),
                    "gap_ci_low": np.percentile(samples, 2.5) if samples else np.nan,
                    "gap_ci_high": np.percentile(samples, 97.5) if samples else np.nan,
                })

    fairness_metrics = pd.DataFrame(fairness_rows)
    fairness_gaps = pd.DataFrame(fairness_gap_rows)
    display(fairness_metrics.round(4))
    display(fairness_gaps.round(4))

    plot_fairness = fairness_metrics[(fairness_metrics.events >= 5) & ((fairness_metrics.n - fairness_metrics.events) >= 20)].copy()
    if len(plot_fairness):
        plot_fairness["label"] = plot_fairness.domain + ": " + plot_fairness.group.astype(str)
        fig, axes = plt.subplots(1, 2, figsize=(15, max(6, 0.34 * len(plot_fairness))))
        ordered = plot_fairness.sort_values("ROC AUC")
        axes[0].scatter(ordered["ROC AUC"], ordered.label, color=FINAL_COLOR, s=55)
        axes[0].axvline(roc_auc_score(y, final_oof_probability), color="#555555", ls="--", lw=1.2)
        axes[0].set(xlabel="Subgroup ROC AUC", ylabel="", xlim=(0, 1))
        style_ax(axes[0], "Discrimination")
        ordered_cal = plot_fairness.sort_values("Calibration gap (mean predicted − observed)")
        axes[1].scatter(ordered_cal["Calibration gap (mean predicted − observed)"], ordered_cal.label, color=FINAL_COLOR, s=55)
        axes[1].axvline(0, color="#444444", lw=1.1)
        axes[1].set(xlabel="Mean predicted risk − observed risk", ylabel="")
        style_ax(axes[1], "Calibration parity")
        finish_figure(fig, "20_final_model_fairness.png")
    NEGATIVE_COLUMN, POSITIVE_COLUMN, MISSING_NEGATIVE_COLUMN, MISSING_POSITIVE_COLUMN = SETTINGS["table_columns"]

    def continuous_smd(values, outcome):
        group0 = values[outcome == 0].dropna().astype(float)
        group1 = values[outcome == 1].dropna().astype(float)
        pooled = np.sqrt((group0.var(ddof=1) + group1.var(ddof=1)) / 2)
        return (group1.mean() - group0.mean()) / pooled if pooled > 0 else np.nan

    def cramers_v(table):
        chi2 = chi2_contingency(table, correction=False)[0]
        n = table.to_numpy().sum()
        return np.sqrt(chi2 / (n * max(1, min(table.shape) - 1))) if n else np.nan

    predictor_comparison_rows = []
    for feature in FINAL_SELECTED_FEATURES:
        label = FEATURE_LABELS[feature]
        if feature in CONTINUOUS_FEATURES:
            values = pd.to_numeric(X[feature], errors="coerce")
            group0, group1 = values[y.eq(0)].dropna(), values[y.eq(1)].dropna()
            p_value = mannwhitneyu(group0, group1, alternative="two-sided").pvalue if len(group0) and len(group1) else np.nan
            predictor_comparison_rows.append({
                "predictor": label, "field": feature, "level": "Median [IQR]",
                NEGATIVE_COLUMN: f"{group0.median():.2f} [{group0.quantile(.25):.2f}, {group0.quantile(.75):.2f}]",
                POSITIVE_COLUMN: f"{group1.median():.2f} [{group1.quantile(.25):.2f}, {group1.quantile(.75):.2f}]",
                MISSING_NEGATIVE_COLUMN: int(values[y.eq(0)].isna().sum()), MISSING_POSITIVE_COLUMN: int(values[y.eq(1)].isna().sum()),
                "effect_size": continuous_smd(values, y), "effect_size_type": "SMD", "descriptive_p": p_value,
            })
        else:
            values = clean_text(X[feature]).fillna("Missing")
            table = pd.crosstab(values, y)
            if 0 not in table.columns: table[0] = 0
            if 1 not in table.columns: table[1] = 0
            table = table[[0, 1]]
            if table.shape == (2, 2) and (table.to_numpy() < 5).any():
                p_value = fisher_exact(table.to_numpy())[1]
            else:
                p_value = chi2_contingency(table)[1]
            effect = cramers_v(table)
            total0, total1 = int((y == 0).sum()), int((y == 1).sum())
            for level_index, (level, counts) in enumerate(table.iterrows()):
                predictor_comparison_rows.append({
                    "predictor": label, "field": feature, "level": str(level),
                    NEGATIVE_COLUMN: f"{int(counts[0]):,} ({100 * counts[0] / total0:.1f}%)",
                    POSITIVE_COLUMN: f"{int(counts[1]):,} ({100 * counts[1] / total1:.1f}%)",
                    MISSING_NEGATIVE_COLUMN: int(table.loc["Missing", 0]) if "Missing" in table.index else 0,
                    MISSING_POSITIVE_COLUMN: int(table.loc["Missing", 1]) if "Missing" in table.index else 0,
                    "effect_size": effect if level_index == 0 else np.nan,
                    "effect_size_type": "Cramér V" if level_index == 0 else "",
                    "descriptive_p": p_value if level_index == 0 else np.nan,
                })

    final_predictor_comparison = pd.DataFrame(predictor_comparison_rows)
    display(final_predictor_comparison)


    # Save reproducible tables, figures, model specification and row-level OOF output
    oof_predictions = pd.DataFrame({"source_row": source_rows, f"observed_{OUTCOME_NAME}": y,
        "final_repeated_oof_raw_probability": final_oof_raw_probability,
        "final_repeated_oof_calibrated_probability": final_oof_probability})
    if RUN_COMPARISON:
        oof_predictions["open_clean_score_complete_case"] = open_clean_score.to_numpy()
        oof_predictions["open_clean_published_risk_complete_case"] = open_clean_published_risk.to_numpy()
        oof_predictions["open_clean_score_outer_imputed"] = open_clean_imputed_score
        oof_predictions["open_clean_risk_outer_imputed"] = open_clean_imputed_risk
    oof_predictions["original_phase2_procedure_probability"] = original_phase2_probability
    oof_predictions["original_phase2_procedure_raw_probability"] = original_phase2_raw_probability
    for repeat in range(OUTER_REPEATS):
        oof_predictions[f"original_phase2_probability_repeat_{repeat + 1}"] = original_phase2_calibrated[repeat]
        oof_predictions[f"final_oof_probability_repeat_{repeat + 1}"] = phase2_calibrated[repeat]
        oof_predictions[f"outer_fold_repeat_{repeat + 1}"] = fold_assignment[repeat]
    tables_to_save = {
        "numeric_conversion_audit": pd.DataFrame(conversion_audit),
        "selected_missingness": selected_missingness_table,
        "selected_parameter_count": selected_parameter_count,
        "selected_sample_size": selected_sample_size_table,
        "selected_encoding_sample_size": selected_encoding_sample_size,
        "ridge_coefficients": ridge_coefficient_table,
        "performance_comparison": performance_display,
        "cohort_flow": cohort_flow, "outcome_audit": outcome_audit, "outcome_conflicts": outcome_conflicts,
        "predictor_dictionary": predictor_dictionary, "missingness_and_type": missingness_table,
        "parameter_count": parameter_count_table, "sample_size_criteria": sample_size_table,
        "sample_size_encoding_sensitivity": encoding_sample_size_table, "sample_size_summary": sample_size_summary,
        "phase1_metrics": phase1_metrics, "historical_selection_frequency": ranked_candidates,
        "historical_subset_sizes": subset_sizes, "selection_rule_summary": rule_summary.astype({"value": str}),
        "fixed_set_fold_metrics": phase2_fold_metrics,
        "fixed_set_outer_importance": phase2_outer_importance, "fixed_set_trial_history": phase2_trial_history,
        "final_features": final_feature_table, "final_hyperparameters": final_hyperparameter_table.astype({"final_full_cohort_value": str}),
        "final_performance_ci": final_performance_ci, "threshold_performance": threshold_performance_long,
        "subgroup_performance": subgroup_performance, "center_comparison": center_comparison,
        "fairness_metrics": fairness_metrics, "fairness_gaps": fairness_gaps,
        "final_predictor_table": final_predictor_comparison, "mean_absolute_shap": mean_abs_shap,
        "permutation_importance": permutation_summary, "oof_predictions": oof_predictions,
    }
    excel_names = {"selected_sample_size": "Riley selected constructs",
        "selected_encoding_sample_size": "Riley selected encoding",
        "ridge_coefficients": "Ridge coefficients", "performance_comparison": "Procedure versus fixed set",
        "cohort_flow": "Cohort flow", "missingness_and_type": "Missingness", "sample_size_summary": "Sample size",
        "sample_size_criteria": "Riley candidate constructs", "sample_size_encoding_sensitivity": "Riley encoding sensitivity",
        "phase1_metrics": "Learner screen", "historical_selection_frequency": "Historical stability",
        "historical_subset_sizes": "Historical subset sizes", "selection_rule_summary": "Selection rule",
        "final_features": "Final predictors",
        "final_hyperparameters": "Hyperparameters", "final_performance_ci": "Conditional OOF performance",
        "threshold_performance": "Thresholds", "subgroup_performance": "Subgroups", "center_comparison": "Centers",
        "fairness_metrics": "Fairness", "fairness_gaps": "Fairness gaps", "final_predictor_table": "Predictor descriptions"}
    if RUN_COMPARISON:
        tables_to_save.update({"open_clean_comparison": comparison_performance, "open_clean_inference": comparison_inference,
                               "open_clean_imputed_sensitivity": imputed_sensitivity_performance})
        excel_names.update({"open_clean_inference": "OPEN CLEAN inference", "open_clean_comparison": "OPEN CLEAN comparison"})
    for filename, frame in tables_to_save.items():
        frame.to_csv(OUTPUT_DIR / f"{filename}.csv", index=False)
    with pd.ExcelWriter(OUTPUT_DIR / "results.xlsx", engine="openpyxl") as writer:
        for key, sheet in excel_names.items():
            tables_to_save[key].to_excel(writer, sheet_name=sheet[:31], index=False)
        pd.DataFrame([{"validation_scope": VALIDATION_SCOPE, "selection_rule": SELECTION_RULE,
            "confidence_interval_scope": "Bootstrap conditional on fixed OOF predictions; selection and tuning uncertainty are not reproduced"}]).to_excel(writer, sheet_name="Interpretation", index=False)
    model_specification = {
        "outcome": OUTCOME, "learner": SELECTED_LEARNER, "candidate_predictors": CANDIDATE_PREDICTORS,
        "final_selected_predictors": FINAL_SELECTED_FEATURES, "final_feature_set": FINAL_FEATURE_SET,
        "selection_rule": {"rule": SELECTION_RULE, "mean_original_subset_size": MEAN_SUBSET_SIZE,
                           "k": FINAL_PREDICTOR_COUNT, "tie_at_cutoff": bool(boundary_tie)},
        "parameter_source": TUNING_MODE,
        "final_hyperparameters": FINAL_HYPERPARAMETERS,
        "final_platt_calibrator": {"intercept": FINAL_CALIBRATOR[0], "slope": FINAL_CALIBRATOR[1]},
        "validation": {"scope": VALIDATION_SCOPE, "outer_folds": OUTER_SPLITS, "outer_repeats": OUTER_REPEATS,
            "inner_folds": INNER_SPLITS, "outer_tuning_trials": OUTER_TUNING_TRIALS, "final_tuning_trials": FINAL_TUNING_TRIALS},
        "missing_data": "CatBoost: native numeric NaN and missing category; other learners: training-fold median with indicators, missing category and one-hot encoding",
        "run_signature": RUN_SIGNATURE, "pipeline_version": PIPELINE_VERSION,
        "data_sha256": DATA_SHA256, 
         "packages": PACKAGE_VERSIONS,
    }
    if RUN_COMPARISON:
        model_specification["open_clean"] = {"comparison": "as-published point score and published median-risk mapping",
                                             "endpoint_caveat": "OPEN-CLEAN used core-lab angiographic perforation"}
    (OUTPUT_DIR / "final_model_specification.json").write_text(json.dumps(model_specification, indent=2, default=str), encoding="utf-8")
    print("Saved all outputs to:", OUTPUT_DIR.resolve())

    print(f"Completed. Results and model saved to {OUTPUT_DIR.resolve()}", flush=True)
    return OUTPUT_DIR
