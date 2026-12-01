"""Tiny mathematical correctness controls; no real inputs or target evaluation.

Run with the existing nicheflow interpreter, -B, and numerical threads = 1.
These tests do not constitute biological or predictive validation.
"""

import copy
import unittest

import numpy as np
from scipy import sparse, stats

from maturity_model import fit_maturity, score_maturity, MAX_GENES


def _cp10k(log_expression):
    mass = np.exp(log_expression)
    return sparse.csr_matrix(np.log1p(10000 * mass / mass.sum(axis=1, keepdims=True)).astype(np.float32))


def _signal(seed=7, n=100, effect=1.2, states=("native A",)):
    rng = np.random.default_rng(seed)
    genes = ["Gene" + str(i) for i in range(40)]
    parts, labels = [], []
    for age in (0, 1):
        arrays, names = [], []
        for k, label in enumerate(states):
            a = rng.normal(0, 0.25, (n, len(genes)))
            # Opposed modules preserve composition and support cell ordering.
            maturity = age * effect + rng.normal(0, 0.20, n)
            a[:, :5] += maturity[:, None]
            a[:, 5:10] -= maturity[:, None]
            a[:, 12:16] += k * 2
            arrays.append(_cp10k(a))
            names.extend([label] * n)
        parts.append(sparse.vstack(arrays, format="csr"))
        labels.append(np.array(names))
    return parts[0], labels[0], parts[1], labels[1], genes, {s: "parent" for s in states}


def _auc(past, origin):
    return stats.mannwhitneyu(origin, past).statistic / (len(past) * len(origin))


class MaturityMathTests(unittest.TestCase):
    def test_stage_signal_and_model_contract(self):
        args = _signal(states=("native A", "native B"))
        model = fit_maturity(*args)
        for name in ("native A", "native B"):
            state = model["states"][name]
            self.assertTrue(state["eligible"], state)
            self.assertGreater(state["dev_auc"], 0.95)
            self.assertLess(state["dev_wrong_stage_auc"], 0.05)
            self.assertLessEqual(state["dev_q"], 0.05)
        parent = model["parents"]["parent"]
        self.assertEqual(set(parent["allowed_states"]), {"native A", "native B"})
        k = len(parent["gene_indices"])
        q = len(parent["nuisance_indices"])
        self.assertLessEqual(k, MAX_GENES)
        self.assertEqual(parent["nuisance_beta"].shape, (q, k))
        self.assertEqual(parent["weights"].shape, (k,))
        self.assertEqual(parent["gene_indices"].dtype, np.int32)
        self.assertFalse(model["metadata"]["biological_replication"])
        self.assertNotIn("log_cp10k_mass", parent["metadata"]["active_nuisances"])
        a, ea, da = score_maturity(model, args[0], args[1])
        b, eb, db = score_maturity(model, args[2], args[3])
        self.assertTrue(ea.all() and eb.all())
        self.assertEqual(a.dtype, np.float32)
        self.assertEqual(ea.dtype, bool)
        self.assertGreater(_auc(a[:100], b[:100]), 0.95)
        self.assertTrue(np.isfinite(b).all())
        self.assertLessEqual(float(np.abs(b).max()), 1.0)
        self.assertIn("nuisance_correlations", db["states"]["native A"])

    def test_nuisance_only_cycle_shift_is_not_maturity(self):
        # Stage affects ONLY a cell-cycle axis. The exact mean module is a
        # nuisance; within-stage covariance identifies and removes its loading.
        rng = np.random.default_rng(12)
        n, p = 140, 28
        genes = ["Mcm5", "Pcna", "Tyms", "Fen1"] + ["g" + str(i) for i in range(p - 4)]
        xp, xo = [], []
        for age in (0, 1):
            cycle = rng.normal(age * 0.65, 0.4, n)
            # log expression is exactly affine in cycle; zero-sum linear mass
            # correction gene enforces CP10K, not an arbitrary raw-depth shift.
            a = rng.normal(2.0, 0.035, (n, p))
            a[:, :4] = 2.0 + cycle[:, None]
            a[:, 4:12] += cycle[:, None] * 0.5
            mass = np.expm1(a)
            mass[:, -1] = 10000 - mass[:, :-1].sum(axis=1)
            self.assertGreater(mass[:, -1].min(), 0)
            (xp if age == 0 else xo).append(sparse.csr_matrix(np.log1p(mass).astype(np.float32)))
        labels = np.repeat("state", n)
        model = fit_maturity(xp[0], labels, xo[0], labels, genes, {"state": "parent"})
        state = model["states"]["state"]
        self.assertFalse(state["eligible"], state)
        self.assertLess(state["dev_auc"], 0.65)
        self.assertIn("s_phase_mean", model["parents"]["parent"]["metadata"]["active_nuisances"])
        scores, eligible, _ = score_maturity(model, xo[0], labels)
        self.assertTrue(np.all(scores == 0) and not eligible.any())

    def test_mixture_change_cannot_create_stage_signal(self):
        rng = np.random.default_rng(14)
        p = 24
        # A large parent-level centroid shift is caused entirely by state
        # proportions. Every cell in a fine state has the SAME expression.
        a = np.zeros((1, p))
        a[:, :6] = 3
        b = np.zeros((1, p))
        b[:, 6:12] = 3
        a, b = _cp10k(a), _cp10k(b)
        xp = sparse.vstack([a] * 120 + [b] * 40, format="csr")
        xo = sparse.vstack([a] * 40 + [b] * 120, format="csr")
        lp = np.array(["A"] * 120 + ["B"] * 40)
        lo = np.array(["A"] * 40 + ["B"] * 120)
        self.assertGreater(np.linalg.norm(np.asarray(xp.mean(axis=0) - xo.mean(axis=0))), 1)
        model = fit_maturity(xp, lp, xo, lo, ["g" + str(i) for i in range(p)], {"A": "P", "B": "P"})
        scores, eligible, _ = score_maturity(model, xo, lo)
        self.assertFalse(eligible.any())
        self.assertTrue(np.all(scores == 0))

    def test_reversed_supervision_learns_reversed_order(self):
        xp, lp, xo, lo, genes, mapping = _signal(seed=18)
        forward = fit_maturity(xp, lp, xo, lo, genes, mapping)
        reverse = fit_maturity(xo, lo, xp, lp, genes, mapping)
        self.assertTrue(forward["states"]["native A"]["eligible"])
        self.assertTrue(reverse["states"]["native A"]["eligible"])
        fa, _, _ = score_maturity(forward, xp, lp)
        fb, _, _ = score_maturity(forward, xo, lo)
        ra, _, _ = score_maturity(reverse, xp, lp)
        rb, _, _ = score_maturity(reverse, xo, lo)
        self.assertGreater(_auc(fa, fb), 0.95)
        self.assertLess(_auc(ra, rb), 0.05)
        # Reversal detects algebraic direction; it cannot establish which file
        # represents biological maturation without trustworthy age metadata.

    def test_shuffled_stage_reruns_pipeline_and_falls_back(self):
        args = _signal(seed=22)
        model = fit_maturity(*args, shuffle_stage=True)
        self.assertTrue(model["metadata"]["shuffle_stage"])
        self.assertFalse(model["states"]["native A"]["eligible"], model["states"])
        self.assertLess(model["states"]["native A"]["dev_auc"], 0.70)
        repeat = fit_maturity(*args, shuffle_stage=True)
        np.testing.assert_array_equal(model["parents"]["parent"]["weights"],
                                      repeat["parents"]["parent"]["weights"])

    def test_unknown_unmatched_and_empty_past_fall_back_exactly(self):
        args = _signal()
        model = fit_maturity(*args)
        labels = np.repeat("NATIVE A", 100)  # no alias or case matching
        score, eligible, diag = score_maturity(model, args[2], labels)
        self.assertFalse(eligible.any())
        self.assertTrue(np.all(score == 0))
        self.assertEqual(diag["states"]["NATIVE A"]["reason"], "unknown_exact_state")
        model = fit_maturity(args[0][:0], [], args[2], args[3], args[4], args[5])
        score, eligible, diag = score_maturity(model, args[2], args[3])
        self.assertFalse(eligible.any())
        self.assertTrue(np.all(score == 0))
        self.assertEqual(model["parents"], {})
        self.assertEqual(model["states"]["native A"]["reason"], "no_exact_fine_state_match_across_stages")

    def test_training_only_feature_selection_and_fixed_head(self):
        args = _signal(seed=5)
        model = fit_maturity(*args)
        before = copy.deepcopy(model)
        score_maturity(model, args[2], args[3])
        for key in ("weights", "nuisance_beta", "gene_indices"):
            np.testing.assert_array_equal(model["parents"]["parent"][key],
                                          before["parents"]["parent"][key])
        # Reconstruct the public split. A feature expressed only in held cells
        # has zero TRAIN counts and MUST NOT enter selected genes.
        from maturity_model import _rng
        xp, lp, xo, lo, genes, mapping = args
        xp, xo = xp.toarray(), xo.toarray()
        for age, a in enumerate((xp, xo)):
            dev = _rng(1301, "split", "native A", age).permutation(len(a))[:35]
            a[:, -1] = 0
            a[dev, -1] = 4
        changed = fit_maturity(xp, lp, xo, lo, genes, mapping)
        self.assertNotIn(len(genes) - 1, changed["parents"]["parent"]["gene_indices"])

    def test_bad_inputs_rejected_without_silent_alignment(self):
        args = _signal(n=40)
        with self.assertRaises(ValueError):
            fit_maturity(args[0], args[1], args[2][:, :-1], args[3], args[4], args[5])
        with self.assertRaises(ValueError):
            fit_maturity(args[0], args[1], args[2], args[3], args[4], {"native A": 1})
        bad = args[0].copy()
        bad.data[0] = np.nan
        with self.assertRaises(ValueError):
            fit_maturity(bad, *args[1:])


if __name__ == "__main__":
    unittest.main(verbosity=2)
