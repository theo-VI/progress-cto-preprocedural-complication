"""Reusable preprocessing, estimator, checkpoint and selection utilities."""
import hashlib
import math
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold

def clean_text(series):
    return (series.astype("string").str.strip()
            .replace({"": pd.NA, "nan": pd.NA, "NaN": pd.NA, "None": pd.NA, "NA": pd.NA}))

class NativeCatBoost(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_names, categorical_features, model_params, seed, thread_count):
        self.feature_names = feature_names
        self.categorical_features = categorical_features
        self.model_params = model_params
        self.seed = seed
        self.thread_count = thread_count

    def _prepare(self, frame):
        out = frame.loc[:, self.feature_names].copy()
        for feature in self.categorical_features:
            if feature in out:
                out[feature] = clean_text(out[feature]).fillna("__MISSING__").astype(str)
        for feature in set(self.feature_names) - set(self.categorical_features):
            out[feature] = pd.to_numeric(out[feature], errors="coerce")
        return out

    def fit(self, X_fit, y_fit):
        prepared = self._prepare(X_fit)
        params = {key: value for key, value in self.model_params.items() if value is not None}
        self.model_ = CatBoostClassifier(
            loss_function="Logloss", eval_metric="AUC", verbose=False,
            allow_writing_files=False, random_seed=self.seed,
            thread_count=self.thread_count, **params,
        )
        self.model_.fit(prepared, y_fit, cat_features=[x for x in self.categorical_features if x in self.feature_names])
        self.n_features_in_ = len(self.feature_names)
        self.feature_names_in_ = np.asarray(self.feature_names, dtype=object)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X_predict):
        return self.model_.predict_proba(self._prepare(X_predict))

def atomic_joblib_dump(value, path):
    """Replace a completed checkpoint atomically after serialization succeeds."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    joblib.dump(value, temporary)
    os.replace(temporary, path)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_input(frame, config):
    """Map configured source columns to generic analysis fields; never guess aliases."""
    columns = config.get("columns", {})
    assigned = [source for source in columns.values() if source is not None]
    if len(assigned) != len(set(assigned)):
        raise ValueError("Each mapped source column must have a unique role.")
    result = pd.DataFrame(index=frame.index)
    for canonical, source in columns.items():
        if source is not None and source in frame.columns:
            result[canonical] = frame[source]
    for field, values in config.get("value_maps", {}).items():
        if field in result:
            raw = clean_text(result[field])
            result[field] = raw.map(lambda x: values.get(str(x), x), na_action="ignore")
    return result


def select_mean_subset(fold_results, candidates, tie_break_order=None):
    """Mean size with halves rounded up, then frequency / mean rank / field."""
    if not fold_results:
        raise ValueError("At least one completed outer-fold selection is required.")
    records, sizes = [], []
    for result in fold_results.values():
        chosen = result["selected_features"]
        if not chosen or len(set(chosen)) != len(chosen) or not set(chosen) <= set(candidates):
            raise ValueError("Invalid outer-fold selected feature set.")
        ranking = result["ranking"].set_index("feature")["rank"]
        if set(ranking.index) != set(candidates) or not ranking.index.is_unique or not np.isfinite(ranking).all():
            raise ValueError("Every candidate needs one finite rank in every outer fold.")
        sizes.append(len(chosen))
        records.extend({"feature": f, "selected": int(f in chosen), "rank": float(ranking[f])} for f in candidates)
    mean_size = float(np.mean(sizes))
    k = int(math.floor(mean_size + 0.5))
    table = pd.DataFrame(records).groupby("feature", as_index=False).agg(
        selected_outer_iterations=("selected", "sum"), selection_frequency=("selected", "mean"), mean_rank=("rank", "mean"))
    order = sorted(candidates) if tie_break_order is None else list(tie_break_order)
    if set(order) != set(candidates) or len(order) != len(candidates):
        raise ValueError("Tie order must include every candidate exactly once.")
    table["tie_order"] = table.feature.map(order.index)
    table = table.sort_values(["selection_frequency", "mean_rank", "tie_order"], ascending=[False, True, True]).drop(columns="tie_order").reset_index(drop=True)
    table.insert(0, "frequency_rank", np.arange(1, len(table)+1))
    table["selected_for_final_model"] = table.frequency_rank <= k
    return table.feature.iloc[:k].tolist(), table, mean_size


def smoke_parameters(name, trial):
    """Small fixed search spaces used only by the explicit smoke-test mode."""
    presets = {
        "CatBoost": {"iterations": 8, "depth": 2, "learning_rate": 0.1, "l2_leaf_reg": 3.0},
        "AdaBoost": {"n_estimators": 8, "learning_rate": 0.2, "max_depth": 1, "min_samples_leaf": 2, "class_weight": None},
        "Ridge logistic": {"C": 1.0, "class_weight": None},
        "ExtraTrees": {"n_estimators": 8, "max_depth": 3, "min_samples_leaf": 2, "max_features": 0.8, "class_weight": None, "bootstrap": False},
        "Bagging trees": {"n_estimators": 8, "max_depth": 3, "min_samples_leaf": 2, "max_samples": 0.8, "max_features": 0.8, "class_weight": None},
    }
    return {key: trial.suggest_categorical(key, [value]) for key,value in presets[name].items()}


def make_splits(y_values, groups_values, n_splits, seed):
    y_array = np.asarray(y_values)
    if min(np.sum(y_array == 0), np.sum(y_array == 1)) < n_splits:
        raise ValueError(f"Not enough events/non-events for {n_splits} stratified folds.")
    if groups_values is None:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(splitter.split(np.zeros(len(y_array)), y_array))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(splitter.split(np.zeros(len(y_array)), y_array, np.asarray(groups_values)))
    for train_index, test_index in splits:
        if len(np.unique(y_array[train_index])) < 2 or len(np.unique(y_array[test_index])) < 2:
            raise ValueError("Grouped stratification produced a one-class fold; inspect duplicate patient identifiers.")
    return splits


def bootstrap_indices(y_true, replicates, seed, patient_ids=None):
    "Resample independent patients; retain every row of each sampled patient."
    rng = np.random.default_rng(seed)
    y_array = np.asarray(y_true)
    if len(np.unique(y_array)) < 2:
        raise ValueError("Bootstrap discrimination needs both outcome classes.")
    clusters = None
    if patient_ids is not None:
        patient_ids = np.asarray(patient_ids)
        if len(patient_ids) != len(y_array):
            raise ValueError("Patient IDs must align with the evaluated rows.")
        codes, labels = pd.factorize(patient_ids, sort=False)
        if (codes < 0).any():
            raise ValueError("Bootstrap patient IDs cannot be missing.")
        order = np.argsort(codes, kind="stable")
        clusters = np.split(order, np.cumsum(np.bincount(codes))[:-1])
    produced, attempts = 0, 0
    while produced < replicates:
        attempts += 1
        if attempts > max(1000, 100 * replicates):
            raise RuntimeError("Too few two-class patient bootstrap samples.")
        if clusters is None:
            index = rng.integers(0, len(y_array), len(y_array))
        else:
            drawn = rng.integers(0, len(clusters), len(clusters))
            index = np.concatenate([clusters[i] for i in drawn])
        if len(np.unique(y_array[index])) == 2:
            produced += 1
            yield index


def open_clean_from_components(components):
    complete = components.notna().all(axis=1)
    score = pd.Series(np.nan, index=components.index, dtype=float)
    c = components.loc[complete]
    points = c.predictor_13.astype(float)
    points += np.where(c.occlusion_length >= 60, 2, np.where(c.occlusion_length >= 20, 1, 0))
    points += (c.lvef < 50).astype(float)
    points += np.where(c.age >= 70, 2, np.where(c.age >= 50, 1, 0))
    points += c.severe_calcification.astype(float)
    score.loc[complete] = points
    risk_map = {0: 0.022, 1: 0.022, 2: 0.033, 3: 0.044, 4: 0.082, 5: 0.149, 6: 0.309, 7: 0.309}
    risk = score.map(risk_map).astype(float)
    return score, risk, complete

