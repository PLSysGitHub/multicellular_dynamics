"""Unit tests on small synthetic data."""

import ast
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from energy_distance import (BLOCK_WEIGHTS, Cloud, combine_density_clouds, complexity_front, distances,
                             energy_scores, feature_weights, load_source,
                             paired_comparison, prepare_clouds, save_cloud,
                             vector_from_sweep_statistics)


def provenance(role, cell="MCF10A"):
    p = {"role": role, "explicit_realizations": True, "joint_across_features": True,
         "synthetic_test_data": True,
         "preprocessing": {"cell_type": cell, "percentile": 99, "v0": 70.0,
                           "dt_hours": 1 / 6, "density_bins": ["low", "high"],
                           "statistic_definition": "synthetic_test_only"}}
    p.update({"resampling_unit": "movie"} if role == "experiment"
             else {"simulation_ensemble": "fixed_model_repeats"})
    return p


def names():
    return [f"{b}|{d}|r={r}" for b in ("velocity", "pair") for d in ("low", "high") for r in (12, 36, 228)] + [
        f"{b}|{d}" for b in ("sliding", "flock", "cluster") for d in ("low", "high")]


def fixture_cloud(role="experiment", n=128):
    rng = np.random.default_rng(421)
    v = rng.normal(size=(n, len(names())))
    v += rng.normal(size=(n, 1))
    return Cloud(v, names(), list(map(str, range(n))), provenance(role))


def make_demo(directory):
    """Create disposable explicit synthetic ensembles for the full CLI example."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    cohorts = []
    rng = np.random.default_rng(128)
    for cell, multiplier in (("MCF10A", 1), ("HT1080", 1.3), ("MDA-MB-231", 0.7)):
        exp = fixture_cloud()
        exp.provenance = provenance("experiment", cell)
        save_cloud(directory / f"exp_{cell}.npz", exp)
        model_specs = []
        common = rng.normal(size=exp.values.shape) + rng.normal(size=(128, 1))
        for nb, bias in ((1, 3), (2, 1.5), (3, 0.4), (4, 0.15), (6, 0.8)):
            model = Cloud(common + bias * multiplier, names(), exp.replicate_ids,
                          provenance("simulation", cell))
            filename = f"model_{cell}_nb{nb}.npz"
            save_cloud(directory / filename, model)
            model_specs.append({"identifier": f"synthetic_{cell}_nb{nb}", "n_basis_functions": nb,
                                "statistics": {"path": filename, "expected_replicates": 128}})
        cohorts.append({"cell_type": cell, "experiment": {"path": f"exp_{cell}.npz"}, "models": model_specs})
    path = directory / "manifest.json"
    path.write_text(json.dumps({"cohorts": cohorts}, indent=2) + "\n")
    return path


class EnergyTests(unittest.TestCase):
    def test_exact_self_distance(self):
        x = fixture_cloud().values
        _, de = energy_scores(x, x, np.ones(x.shape[1]))
        self.assertAlmostEqual(de, 0, places=12)

    def test_point_cloud_definition(self):
        x, y = np.array([[0.0]]), np.array([[2.0]])
        score, de = energy_scores(x, y, [1.0])
        self.assertEqual(de, 4)
        self.assertEqual(score[0], 2)

    def test_paired_factor_two_identity(self):
        rng = np.random.default_rng(7)
        x, a, b = [rng.normal(size=(30, 3)) for _ in range(3)]
        sa, da = energy_scores(x, a, np.ones(3))
        sb, db = energy_scores(x, b, np.ones(3))
        _, delta = paired_comparison(sa, sb)
        self.assertAlmostEqual(delta.mean(), da - db, places=12)

    def test_block_density_weights(self):
        ns = names()
        w = feature_weights(ns, ["low", "high"])
        for block, total in BLOCK_WEIGHTS.items():
            for density in ("low", "high"):
                mask = [n.startswith(f"{block}|{density}") for n in ns]
                self.assertAlmostEqual(w[mask].sum(), total / 4 / 2)

    def test_duplicating_radial_bins_does_not_increase_weight(self):
        x, y = np.arange(4).reshape(2, 2), np.arange(4, 8).reshape(2, 2)
        original = distances(x, y, [0.5, 0.5])
        duplicated = distances(x[:, [0, 0, 1]], y[:, [0, 0, 1]], [0.25, 0.25, 0.5])
        np.testing.assert_allclose(original, duplicated)

    def test_range_is_applied_to_both_correlations(self):
        exp, sim = fixture_cloud(), fixture_cloud("simulation")
        x, ys, w, audit = prepare_clouds(exp, [sim], max_distance=200)
        self.assertEqual(x.shape[1], len(names()) - 4)
        self.assertFalse(any("r=228" in n for n in audit["feature_names"]))
        self.assertEqual(len(w), ys[0].shape[1])

    def test_out_of_range_nan_is_not_used(self):
        exp, sim = fixture_cloud(), fixture_cloud("simulation")
        exp.values[:, exp.names.index("pair|low|r=228")] = np.nan
        prepare_clouds(exp, [sim], max_distance=200)

    def test_in_range_nan_fails(self):
        exp, sim = fixture_cloud(), fixture_cloud("simulation")
        sim.values[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            prepare_clouds(exp, [sim])

    def test_no_model_specific_feature_intersection(self):
        sim = fixture_cloud("simulation")
        sim.names[0] = "velocity|low|r=13"
        with self.assertRaisesRegex(ValueError, "bins differ"):
            prepare_clouds(fixture_cloud(), [sim])

    def test_reordered_columns_are_aligned(self):
        exp, sim = fixture_cloud(), fixture_cloud("simulation")
        sim.values, sim.names = sim.values[:, ::-1], sim.names[::-1]
        x, ys, _, _ = prepare_clouds(exp, [sim])
        np.testing.assert_allclose(x, ys[0])

    def test_metadata_mismatch_fails(self):
        sim = fixture_cloud("simulation")
        sim.provenance["preprocessing"]["percentile"] = 95
        with self.assertRaisesRegex(ValueError, "metadata differ"):
            prepare_clouds(fixture_cloud(), [sim])

    def test_marginal_draws_rejected(self):
        exp = fixture_cloud()
        exp.provenance["explicit_realizations"] = False
        with self.assertRaisesRegex(ValueError, "explicit"):
            prepare_clouds(exp, [])

    def test_zero_variance_explicit_policy(self):
        exp, sim = fixture_cloud(), fixture_cloud("simulation")
        exp.values[:, 0] = 0
        with self.assertRaisesRegex(ValueError, "Zero experimental"):
            prepare_clouds(exp, [sim])
        _, _, _, audit = prepare_clouds(exp, [sim], zero_variance="drop")
        self.assertEqual(audit["dropped_constant_features"], [exp.names[0]])

    def test_front_excludes_dominated_complexity_winners(self):
        rows = [{"identifier": str(nb), "n_basis_functions": nb, "energy_distance": d}
                for nb, d in ((1, 4), (5, 1), (6, 2), (7, 0.8))]
        self.assertEqual([r["n_basis_functions"] for r in complexity_front(rows)], [1, 5, 7])

    def test_acceptance_is_actual_five_percent_fraction(self):
        candidate, best = np.ones(128), np.zeros(128)
        candidate[:6] = -1
        self.assertFalse(paired_comparison(candidate, best)[0]["accepted"])
        candidate[6] = -1
        self.assertTrue(paired_comparison(candidate, best)[0]["accepted"])

    def test_npz_round_trip_and_count_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            save_cloud(Path(tmp) / "cloud.npz", fixture_cloud())
            loaded = load_source({"path": "cloud.npz"}, tmp)
            np.testing.assert_equal(loaded.values, fixture_cloud().values)
            with self.assertRaisesRegex(ValueError, "Expected"):
                load_source({"path": "cloud.npz", "expected_replicates": 16}, tmp)

    def test_vector_from_sweep_statistics_single_density(self):
        payload = [None, [[6, 18], [0.1, 0.2], [999, 999]],
                   [[7.5, 22.5], [1, 2], [999, 999]], None,
                   [0.5, None, None, None, 999], [[0.3, 0, 0.2, 0, 0.5], 999], None]
        v, ns = vector_from_sweep_statistics(payload, ["low"])
        np.testing.assert_allclose(v, [0.1, 0.2, 1, 2, 0.5, 0.3, 0.2])
        self.assertEqual(len(ns), 7)

    def test_statistic_files_preserved_by_sweeps(self):
        import dill
        import os
        root = Path(__file__).resolve().parents[1] / "Inference"
        for filename in ("frontend_sweep_average.py", "frontend_sweep_density.py", "frontend_sweep_average_minimal.py"):
            tree = ast.parse((root / filename).read_text())
            func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "load_statistics")
            # Do not import frontends: importing starts the sweep.
            namespace = {"np": np, "pickle": dill, "os": os}
            exec(compile(ast.Module(body=[func], type_ignores=[]), filename, "exec"), namespace)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "stat_0.pickle"
                payload = [[[], [1]], [[], [1], [], [], [1]], [[], [1], [], [1]], [[], [1]],
                           [[1]], [[1]], [[], [1], [], [1]]]
                path.write_bytes(dill.dumps(payload))
                namespace["load_statistics"](str(Path(tmp) / "stat"), 1)
                self.assertTrue(path.exists(), filename)
                namespace["load_statistics"](str(Path(tmp) / "stat"), 1, False)
                self.assertFalse(path.exists(), filename)

    def test_simulated_movies_match_experimental_durations(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Inference"))
        from helper_functions import experimental_movie_lengths, match_movie_durations
        exp = np.full((3, 10, 2, 2), np.nan)
        exp[0, :10, 0] = 1.0
        exp[1, :4, 1] = 2.0
        exp[2, :7, 0] = 3.0
        exp[2, 7:, 0] = 0.0  # zero padding counts as untracked
        lengths = experimental_movie_lengths(exp)
        self.assertEqual(lengths, [10, 4, 7])
        sim = np.ones((3, 10, 2, 2))
        matched = match_movie_durations(sim, lengths)
        self.assertEqual(sim.sum(), 120)  # input unchanged
        self.assertEqual([int(np.isfinite(m[:, 0, 0]).sum()) for m in matched], [10, 4, 7])
        with self.assertRaises(ValueError):
            match_movie_durations(sim[:2], lengths)

    def test_sweeps_use_paper_settings(self):
        root = Path(__file__).resolve().parents[1] / "Inference"
        for filename in ("frontend_sweep_average.py", "frontend_sweep_density.py", "frontend_sweep_average_minimal.py"):
            text = (root / filename).read_text()
            self.assertIn("boundary_basis(1, 21,", text, filename)
            self.assertIn("match_movie_durations(Data_array_sim_oversampled, movie_lengths)", text, filename)
            ht = text[text.index('cell_type == "HT1080"', text.index("if cell_division")):]
            self.assertIn("rate = 0.015", ht[:ht.index("else:", ht.index("if cell_division"))], filename)

    def test_joint_movie_draws_are_seeded(self):
        from bootstrap_experiments import make_movie_draws
        np.testing.assert_equal(make_movie_draws(range(10), 10, 128, 1), make_movie_draws(range(10), 10, 128, 1))

    def test_density_join_aligns_ids_not_row_order(self):
        original = fixture_cloud("simulation")
        parts = []
        for label in ("low", "high"):
            part = copy.deepcopy(original)
            mask = [f"|{label}" in n for n in part.names]
            part.names = [n for n, keep in zip(part.names, mask) if keep]
            part.values = part.values[:, mask]
            part.provenance["preprocessing"]["density_bins"] = [label]
            if label == "high":
                part.values = part.values[::-1]
                part.replicate_ids = part.replicate_ids[::-1]
            parts.append(part)
        joined = combine_density_clouds(parts, original.provenance)
        index = [joined.names.index(n) for n in original.names]
        np.testing.assert_allclose(joined.values[:, index], original.values)
        parts[0].provenance["simulation_ensemble"] = "parameter_bootstrap"
        original.provenance["simulation_ensemble"] = "parameter_bootstrap"
        with self.assertRaisesRegex(ValueError, "Parameter-bootstrap IDs"):
            combine_density_clouds(parts, original.provenance)

    def test_movie_generator_uses_paper_estimators(self):
        from bootstrap_experiments import run
        import warnings
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rng = np.random.default_rng(51)
            data = np.full((5, 12, 3, 2), 10.0)
            for movie in range(5):
                data[movie, :, :, 0] = 30 + np.array([0, 30, 90])[None, :] + np.arange(12)[:, None] + rng.normal(size=(12, 3))
            np.save(tmp / "movies.npy", data)
            cfg = json.loads((Path(__file__).parent / "example_movie_bootstrap.json").read_text())
            cfg.update({"movies": "movies.npy", "N_cell_inf": 3, "d_N_inf": 0, "N_cells_stats": [3],
                        "d_N_stats": 0, "dT": 1, "statistic_definition": "synthetic estimator smoke test"})
            (tmp / "cfg.json").write_text(json.dumps(cfg))
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                run(tmp / "cfg.json", tmp / "exp.npz", 3, 12)
            cloud = load_source({"path": "exp.npz", "expected_replicates": 3}, tmp)
            self.assertEqual(len(cloud.values), 3)
            self.assertEqual(len(cloud.provenance["movie_draws"]), 3)
            self.assertEqual(cloud.provenance["preprocessing"]["density_bins"], ["cells_3"])

    def test_cli_workflow_and_selection_consistency(self):
        from run_selection import run
        with tempfile.TemporaryDirectory() as tmp:
            manifest = make_demo(Path(tmp) / "inputs")
            out = Path(tmp) / "results"
            selected = run(manifest, out)
            self.assertEqual(len(selected), 3)
            audit = json.loads((out / "audit.json").read_text())
            self.assertEqual(audit["cohorts"]["MCF10A"]["n_features"], 14)
            self.assertTrue((out / "paired_draws.csv").exists())


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "--demo":
        print(make_demo(sys.argv[2]))
    else:
        unittest.main()
