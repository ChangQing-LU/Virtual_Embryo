"""Tiny, synthetic selector correctness tests; no source data or scoring."""

import json
import unittest

import numpy as np

from lcmt_selector import select


def fixture():
    n = 200
    U = {"labels": np.full(n, 7, dtype=int),
         "ids": np.array([f"cell-{i}" for i in range(n)]),
         "wf": np.linspace(2, 1, n)}
    counts = [14, 6, 4, 12, 4]
    baseline = np.concatenate([np.arange(40*b, 40*b+c) for b, c in enumerate(counts)])
    return U, baseline, np.arange(n, dtype=float), np.ones(n, dtype=bool)


class SelectorTests(unittest.TestCase):
    def assert_contract(self, U, baseline, scores, eligible, fraction, rows, trace):
        self.assertEqual(len(rows), len(baseline))
        self.assertEqual(len(np.unique(U["ids"][rows])), len(baseline))
        np.testing.assert_array_equal(U["labels"][rows], U["labels"][baseline])
        changed = rows != baseline
        self.assertTrue(eligible[baseline[changed]].all())
        self.assertTrue(eligible[rows[changed]].all())
        self.assertTrue(np.all(scores[rows[changed]] > scores[baseline[changed]]))
        self.assertFalse(np.isin(rows[changed], baseline).any())
        self.assertEqual(trace["n_swaps"], int(changed.sum()))
        for state in np.unique(U["labels"][baseline]):
            state_slots = U["labels"][baseline] == state
            self.assertLessEqual(int(changed[state_slots].sum()),
                                 int(np.floor(fraction * state_slots.sum())))
        json.dumps(trace, allow_nan=False)

    def test_production_total_exact_quotas_both_budgets(self):
        # 6000 scalar source scores, no expression matrices.
        labels = np.repeat([11, 29], [3400, 2600])
        U = {"labels": labels, "ids": np.arange(6000), "wf": np.ones(6000)}
        baseline = np.r_[np.arange(1700), np.arange(3400, 4700)]
        scores = np.r_[np.arange(3400), np.arange(2600)].astype(float)
        eligible = np.ones(6000, dtype=bool)
        for method in ("M1", "M2"):
            for fraction in (.05, .10):
                with self.subTest(method=method, fraction=fraction):
                    rows, trace = select(U, baseline, scores, eligible, fraction, method)
                    self.assertEqual(len(rows), 3000)
                    self.assertGreater(trace["n_swaps"], 0)
                    self.assert_contract(U, baseline, scores, eligible, fraction, rows, trace)

    def test_fractional_per_state_budget_is_floored(self):
        labels = np.repeat([2, 4], [38, 42])
        U = {"labels": labels, "ids": np.arange(80), "wf": np.ones(80)}
        baseline = np.r_[np.arange(19), np.arange(38, 59)]
        scores = np.arange(80, dtype=float)
        eligible = np.ones(80, dtype=bool)
        for method in ("M1", "M2"):
            rows, trace = select(U, baseline, scores, eligible, .05, method)
            self.assertEqual([s["budget"] for s in trace["states"]], [0, 1])
            np.testing.assert_array_equal(rows[:19], baseline[:19])
            self.assert_contract(U, baseline, scores, eligible, .05, rows, trace)

    def test_ineligible_baseline_and_candidates_never_change(self):
        U, baseline, scores, eligible = fixture()
        eligible[baseline[:12]] = False
        eligible[180:] = False  # Highest-score unselected candidates are forbidden.
        for method in ("M1", "M2"):
            rows, trace = select(U, baseline, scores, eligible, .10, method)
            np.testing.assert_array_equal(rows[:12], baseline[:12])
            self.assertGreater(trace["n_swaps"], 0)
            self.assert_contract(U, baseline, scores, eligible, .10, rows, trace)

    def test_identity_when_no_gain_no_eligibility_or_no_budget(self):
        U, baseline, scores, eligible = fixture()
        decreasing = np.zeros(200)
        decreasing[baseline] = 1000
        cases = [(np.zeros(200), eligible, .10),
                 (np.full(200, -4.0), eligible, .10),
                 (scores, np.zeros(200, dtype=bool), .10),
                 (scores, eligible, 0.0), (decreasing, eligible, .10)]
        only_baseline = np.zeros(200, dtype=bool)
        only_baseline[baseline] = True
        cases.append((scores, only_baseline, .10))
        for method in ("M1", "M2"):
            for s, e, f in cases:
                rows, trace = select(U, baseline, s, e, f, method)
                np.testing.assert_array_equal(rows, baseline)
                self.assertEqual(trace["n_swaps"], 0)

    def test_m1_uses_lowest_scores_and_wf_ties_without_equal_gain_swaps(self):
        U = {"labels": np.zeros(30, dtype=int), "ids": np.arange(30),
             "wf": np.arange(30, dtype=float)}
        baseline = np.arange(20)
        scores = np.r_[np.zeros(20), np.ones(10)]
        rows, trace = select(U, baseline, scores, np.ones(30, dtype=bool), .10, "REWEIGHT")
        np.testing.assert_array_equal(rows[:2], [29, 28])
        np.testing.assert_array_equal(rows[2:], baseline[2:])
        self.assertEqual([s["old_row"] for s in trace["swaps"]], [0, 1])
        scores[:] = 0
        rows, _ = select(U, baseline, scores, np.ones(30, dtype=bool), .10, "M1")
        np.testing.assert_array_equal(rows, baseline)

    def test_methods_are_real_different_policies(self):
        U, baseline, scores, eligible = fixture()
        a, ta = select(U, baseline, scores, eligible, .10, "M1")
        b, tb = select(U, baseline, scores, eligible, .10, "STRATIFIED")
        self.assertEqual(ta["n_swaps"], 4)
        self.assertEqual(tb["n_swaps"], 4)
        self.assertFalse(np.array_equal(a, b))
        self.assertGreater(scores[a].sum(), scores[b].sum())
        self.assertGreater(scores[b].sum(), scores[baseline].sum())
        state = tb["states"][0]
        self.assertLess(state["occupancy_loss_after"], state["occupancy_loss_before"])
        self.assertGreaterEqual(sum(state["selected_bin_counts"][:3]),
                                sum(state["baseline_bin_counts"][:3]))
        self.assertTrue(np.all(np.asarray(state["selected_bin_counts"][:3]) >=
                               np.asarray(state["lower_mid_bin_coverage_floor"])))
        self.assertTrue(all(x["new_bin"] == x["old_bin"] + 1 for x in tb["swaps"]))
        expected = 40 * np.array([.18, .20, .20, .20, .22])
        np.testing.assert_allclose(state["target_bin_counts"], expected)
        self.assertFalse(tb["empirically_calibrated"])
        self.assertFalse(tb["direction_evidence"])

    def test_m2_preserves_each_original_lower_mid_bin_coverage(self):
        U, _, scores, eligible = fixture()
        baseline = np.r_[0, np.arange(40, 55), np.arange(80, 100), np.arange(120, 124)]
        rows, trace = select(U, baseline, scores, eligible, .10, "M2")
        self.assertIn(0, rows)  # Sole representative of the original lowest bin.
        report = trace["states"][0]
        self.assertGreaterEqual(sum(report["selected_bin_counts"][:3]), 36)
        self.assert_contract(U, baseline, scores, eligible, .10, rows, trace)

    def test_controls_follow_supplied_scores_without_direction_claims(self):
        U, baseline, scores, eligible = fixture()
        rng = np.random.default_rng(41)
        controls = [scores, -scores, rng.permutation(scores), U["wf"]]
        for method in ("M1", "M2"):
            results = []
            for control in controls:
                rows, trace = select(U, baseline, control, eligible, .10, method)
                self.assert_contract(U, baseline, control, eligible, .10, rows, trace)
                self.assertFalse(trace["direction_evidence"])
                results.append(rows)
            self.assertFalse(np.array_equal(results[0], results[1]))

    def test_deterministic_no_input_mutation_or_global_rng_use(self):
        U, baseline, scores, eligible = fixture()
        copies = {k: v.copy() for k, v in U.items()}
        baseline_copy, score_copy, eligible_copy = baseline.copy(), scores.copy(), eligible.copy()
        rng_before = np.random.get_state()
        for method in ("M1", "M2"):
            rows, trace = select(U, baseline, scores, eligible, .10, method)
            rows2, trace2 = select(U, baseline, scores, eligible, .10, method)
            np.testing.assert_array_equal(rows, rows2)
            self.assertEqual(trace, trace2)
            rows3, _ = select(U, baseline, scores, eligible, .10, method, seed=999)
            np.testing.assert_array_equal(rows, rows3)
        for k in U:
            np.testing.assert_array_equal(U[k], copies[k])
        np.testing.assert_array_equal(baseline, baseline_copy)
        np.testing.assert_array_equal(scores, score_copy)
        np.testing.assert_array_equal(eligible, eligible_copy)
        rng_after = np.random.get_state()
        for before, after in zip(rng_before, rng_after):
            np.testing.assert_equal(before, after)

    def test_m2_wf_ties_and_repeated_quantile_edges(self):
        U, baseline, scores, eligible = fixture()
        scores = np.floor(scores / 40)
        U["wf"] = np.arange(200, dtype=float)
        rows, trace = select(U, baseline, scores, eligible, .10, "M2")
        self.assertGreater(trace["n_swaps"], 0)
        for exchange in trace["swaps"]:
            b = exchange["new_bin"]
            same_bin = np.flatnonzero((scores == b) & ~np.isin(np.arange(200), baseline))
            higher = same_bin[same_bin > exchange["new_row"]]
            self.assertTrue(np.isin(higher, rows).all())
        scores[:170] = 0  # Duplicate quantile edges, with equal-score groups intact.
        rows, trace = select(U, baseline, scores, eligible, .10, "M2")
        self.assert_contract(U, baseline, scores, eligible, .10, rows, trace)

    def test_invalid_inputs_rejected(self):
        U, baseline, scores, eligible = fixture()
        for fraction in (-.01, .11, np.nan):
            with self.assertRaises(ValueError):
                select(U, baseline, scores, eligible, fraction, "M1")
        for method in ("random", "unknown"):
            with self.assertRaises(ValueError):
                select(U, baseline, scores, eligible, .10, method)
        for bad_rows in (np.r_[baseline[:-1], baseline[0]], np.array([-1]),
                         np.array([200]), baseline.astype(float)):
            with self.assertRaises(ValueError):
                select(U, bad_rows, scores, eligible, .10, "M1")
        bad_scores = scores.copy()
        bad_scores[0] = np.nan
        with self.assertRaises(ValueError):
            select(U, baseline, bad_scores, eligible, .10, "M1")
        with self.assertRaises(ValueError):
            select(U, baseline, scores, eligible.astype(int), .10, "M1")
        bad_U = dict(U, ids=np.zeros(200, dtype=int))
        with self.assertRaises(ValueError):
            select(bad_U, baseline, scores, eligible, .10, "M1")


if __name__ == "__main__":
    unittest.main()
