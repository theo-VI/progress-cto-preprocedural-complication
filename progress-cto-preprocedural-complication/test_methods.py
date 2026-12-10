"""Focused checks for selection, participant isolation, score cutoffs and deployment."""
import io
import unittest
import joblib
import numpy as np
import pandas as pd
from model_support import (NativeCatBoost, bootstrap_indices,
    make_splits, open_clean_from_components, prepare_input, select_mean_subset)
from predict import predict_frame


class MethodsTests(unittest.TestCase):
    def test_mean_size_rounds_half_up_and_resolves_frequency_ties_by_rank(self):
        candidates = ["a", "b", "c", "d"]
        ranking = pd.DataFrame({"feature": candidates, "rank": [1, 3, 2, 4]})
        results = {1: {"selected_features": ["a", "b"], "ranking": ranking},
                   2: {"selected_features": ["a", "c", "d"], "ranking": ranking}}
        chosen, table, mean = select_mean_subset(results, candidates)
        self.assertEqual(mean, 2.5)
        self.assertEqual(chosen, ["a", "c", "b"])
        self.assertEqual(int(table.selected_for_final_model.sum()), 3)

    def test_final_tie_order_can_preserve_anonymized_source_order(self):
        candidates = ["a", "b", "c"]
        rank = pd.DataFrame({"feature": candidates, "rank": [1, 2, 2]})
        results = {1: {"selected_features": ["a", "b"], "ranking": rank},
                   2: {"selected_features": ["a", "c"], "ranking": rank}}
        chosen, _, _ = select_mean_subset(results, candidates, ["a", "c", "b"])
        self.assertEqual(chosen, ["a", "c"])

    def test_selection_rejects_incomplete_ranking(self):
        with self.assertRaises(ValueError):
            select_mean_subset({1: {"selected_features": ["a"],
                "ranking": pd.DataFrame({"feature": ["a"], "rank": [1]})}}, ["a", "b"])

    def test_grouped_cv_never_splits_a_participant(self):
        groups = np.repeat(np.arange(60), 2)
        outcome = np.repeat(np.arange(60) % 2, 2)
        splits = make_splits(outcome, groups, 3, 17)
        coverage = np.zeros(len(outcome), dtype=int)
        for train, test in splits:
            self.assertFalse(set(groups[train]) & set(groups[test]))
            coverage[test] += 1
            self.assertEqual(len(np.unique(outcome[test])), 2)
        np.testing.assert_array_equal(coverage, np.ones(len(outcome)))

    def test_bootstrap_keeps_all_rows_of_each_drawn_participant(self):
        outcome = np.array([0, 0, 1, 1, 0, 1])
        groups = np.array(["a", "a", "b", "b", "c", "c"])
        for indices in bootstrap_indices(outcome, 20, 4, groups):
            counts = np.bincount(indices, minlength=6)
            self.assertEqual(counts[0], counts[1])
            self.assertEqual(counts[2], counts[3])
            self.assertEqual(counts[4], counts[5])

    def test_open_clean_boundaries_and_missingness(self):
        components = pd.DataFrame({"age": [49, 50, 70, 70, np.nan],
            "predictor_13": [0, 0, 0, 1, 1], "occlusion_length": [19.9, 20, 60, 60, 60],
            "lvef": [50, 50, 50, 49.9, 50], "severe_calcification": [0, 0, 0, 1, 0]})
        score, risk, complete = open_clean_from_components(components)
        np.testing.assert_allclose(score[:4], [0, 2, 4, 7])
        np.testing.assert_allclose(risk[:4], [0.022, 0.033, 0.082, 0.309])
        self.assertFalse(complete.iloc[-1])
        self.assertTrue(np.isnan(risk.iloc[-1]))

    def test_explicit_column_and_value_mapping(self):
        raw = pd.DataFrame({"measurement": [51, 68], "sex_text": ["F", "M"]})
        cfg = {"columns": {"predictor_01": "measurement", "predictor_17": "sex_text"},
               "value_maps": {"predictor_17": {"F": "0", "M": "1"}}}
        result = prepare_input(raw, cfg)
        self.assertEqual(list(result), ["predictor_01", "predictor_17"])
        self.assertEqual(result.predictor_17.tolist(), ["0", "1"])
        with self.assertRaises(ValueError):
            prepare_input(raw, {"columns": {"a": "measurement", "b": "measurement"}})

    def test_catboost_bundle_preserves_preprocessing_and_calibration(self):
        frame = pd.DataFrame({"predictor_01": [40., 50., np.nan, 70., 60., 30., 80., 45.],
                              "predictor_02": ["A", "B", "A", None, "B", "A", "B", "A"]})
        y = pd.Series([0, 0, 1, 1, 0, 0, 1, 1])
        model = NativeCatBoost(list(frame), ["predictor_02"],
                               {"iterations": 4, "depth": 2}, 17, 1).fit(frame, y)
        bundle = {"model": model, "selected_features": list(frame),
                  "numeric_features": ["predictor_01"], "platt_calibrator": (-0.2, 0.8),
                  "config": {"columns": {c: c for c in frame}}}
        expected = predict_frame(bundle, frame)
        buffer = io.BytesIO()
        joblib.dump(bundle, buffer)
        buffer.seek(0)
        actual = predict_frame(joblib.load(buffer), frame)
        np.testing.assert_allclose(actual.calibrated_probability, expected.calibrated_probability)
        self.assertTrue(actual.calibrated_probability.between(0, 1).all())
        self.assertFalse(np.allclose(actual.calibrated_probability, actual.raw_probability))


if __name__ == "__main__":
    unittest.main(verbosity=2)
